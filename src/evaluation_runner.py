"""Send candidate code and stdin to an offline Linux verification worker."""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess

from . import execute


# The worker receives only source bodies, sample stdin, and execution settings.
# Output comparison stays in the controller, alongside relevance judgments.
_WORKER = """
import json
from pathlib import Path
import sys
import tempfile

request = json.load(sys.stdin)
sys.stdin.close()
with tempfile.TemporaryDirectory() as folder:
    package = Path(folder) / "src"
    package.mkdir()
    (package / "__init__.py").touch()
    for name, source in request["modules"].items():
        (package / name).write_text(source, encoding="utf-8")
    sys.path.insert(0, folder)
    from src.execute import capture_batch, VerificationOutcome
    captured = capture_batch(request["codes"], request["stdin"], request["timeout"], request["workers"])
    print(json.dumps([{"status": row.value} if isinstance(row, VerificationOutcome)
                      else {"stdout": row} for row in captured], ensure_ascii=True))
"""


class OfflineVerifier:
    """Run one verification wave in an existing image identified by its local digest."""

    def __init__(self, image: str):
        if not re.fullmatch("sha256:[0-9a-f]{64}", image):
            raise ValueError("Use a local Linux image ID of the form sha256:<64 hex digits>")
        self.image = image
        self.command = [
            "docker", "run", "--rm", "--init", "--pull", "never", "-i", "--network", "none",
            "--read-only", "--user", "65534:65534", "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges", "--memory", "4g",
            "--pids-limit", "256", "--cpus", "12",
            "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=512m,mode=1777",
            "--tmpfs", "/app:ro,noexec,nosuid,nodev,size=1m",
            "--workdir", "/tmp", "-e", "HOME=/tmp", image,
            "python", "-B", "-X", "utf8", "-c", _WORKER,
        ]
        self.modules = {
            name: Path(__file__).with_name(name).read_text(encoding="utf-8")
            for name in ("execute.py", "config.py")
        }

    def __call__(self, codes, example, timeout, *, workers, allow_trailing_padding, detailed):
        stdin, expected = example
        request = {"codes": codes, "stdin": stdin, "timeout": timeout,
                   "workers": workers, "modules": self.modules}
        try:
            child = subprocess.run(self.command, input=json.dumps(request).encode("ascii"),
                                   capture_output=True, check=True)
            reply = json.loads(child.stdout)
            if not isinstance(reply, list) or len(reply) != len(codes):
                raise ValueError("Invalid capture response")
            captured = []
            for row in reply:
                if not isinstance(row, dict):
                    raise ValueError("Invalid candidate capture")
                if set(row) == {"stdout"} and (row["stdout"] is None or isinstance(row["stdout"], str)):
                    captured.append(row["stdout"])
                elif set(row) == {"status"} and row["status"] in ("TIMEOUT", "INFRASTRUCTURE_ERROR"):
                    captured.append(execute.VerificationOutcome(row["status"]))
                else:
                    raise ValueError("Invalid candidate capture")
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            raise execute.VerificationInfrastructureError("Offline verification worker failed") from exc
        results = execute.compare_outputs(captured, expected, allow_trailing_padding=allow_trailing_padding)
        return results if detailed else [result is execute.VerificationOutcome.PASS for result in results]
