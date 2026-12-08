"""Relay source and sample stdin to an offline Linux verification worker."""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from . import execute
from .bounded_io import CANDIDATE_OUTPUT_LIMITS, OutputLimitExceeded, OutputLimits, PipeCapture


WORKER_LIMITS = {
    "memory": "4g", "cpus": 12, "pids": 256, "tmpfs_mib": 512,
    "uid": 65534, "stdout_bytes": CANDIDATE_OUTPUT_LIMITS.stdout,
    "stderr_bytes": CANDIDATE_OUTPUT_LIMITS.stderr, "transport_stderr_bytes": 65536,
    "transport_timeout_seconds": 240,
}

# Candidate subprocesses receive fresh pipes. The worker closes the request pipe,
# prevents same-UID ptrace and descriptor inspection, and holds no expected answers.
_WORKER = """
import ctypes
import json
from pathlib import Path
import sys
import tempfile

if ctypes.CDLL(None, use_errno=True).prctl(4, 0, 0, 0, 0) != 0:
    raise SystemExit("Cannot protect worker process")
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
    sys.path.pop(0)
captured = capture_batch(request["codes"], request["stdin"], request["timeout"], request["workers"])
print(json.dumps([{"status": row.value} if isinstance(row, VerificationOutcome)
                  else {"stdout": row} for row in captured], ensure_ascii=True))
"""


class OfflineVerifier:
    """Run a verification wave in a locally provisioned, reviewed Linux image."""

    def __init__(self, image: str):
        if not re.fullmatch("sha256:[0-9a-f]{64}", image):
            raise ValueError("Use a local Linux image ID of the form sha256:<64 hex digits>")
        self.image = image
        self._image_checked = False
        self.command = [
            "docker", "create", "--init", "--pull", "never", "-i", "--network", "none",
            "--read-only", "--user", "65534:65534", "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges", "--memory", WORKER_LIMITS["memory"],
            "--memory-swap", WORKER_LIMITS["memory"], "--ipc", "none",
            "--pids-limit", str(WORKER_LIMITS["pids"]), "--cpus", str(WORKER_LIMITS["cpus"]),
            "--log-driver", "none", "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=512m,mode=1777",
            "--tmpfs", "/app:ro,noexec,nosuid,nodev,size=1m",
            "--workdir", "/tmp", "--entrypoint", "/usr/bin/env",
            image, "-i", "PATH=/usr/local/bin:/usr/bin:/bin", "HOME=/tmp", "LANG=C.UTF-8",
            "python", "-B", "-X", "utf8", "-c", _WORKER,
        ]
        self.modules = {
            name: Path(__file__).with_name(name).read_text(encoding="utf-8")
            for name in ("execute.py", "config.py", "bounded_io.py")
        }

    def _transport(self, request: dict, count: int) -> bytes:
        if not self._image_checked:
            inspected = subprocess.run(
                ["docker", "image", "inspect", "--format", "{{.Os}} {{json .Config.Volumes}}", self.image],
                capture_output=True, check=True, timeout=10,
            ).stdout.strip()
            if inspected not in (b"linux null", b"linux {}"):
                raise ValueError("Worker image must be Linux and declare no writable volumes")
            self._image_checked = True
        # JSON escaping can use six ASCII bytes for one output byte.
        limits = OutputLimits(count * (6 * CANDIDATE_OUTPUT_LIMITS.stdout + 32) + 128,
                              WORKER_LIMITS["transport_stderr_bytes"])
        with TemporaryDirectory(prefix="ctrlfind-worker-") as directory:
            cidfile = Path(directory) / "cid"
            command = [*self.command[:2], "--cidfile", str(cidfile), *self.command[2:]]
            try:
                subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               timeout=15, check=True)
                cid = self._container_id(cidfile)
                return self._start(cid, request, limits)
            finally:
                if cidfile.exists():
                    subprocess.run(["docker", "container", "rm", "-f", self._container_id(cidfile)],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   timeout=10, check=True)

    @staticmethod
    def _container_id(cidfile: Path) -> str:
        cid = cidfile.read_text(encoding="ascii").strip()
        if not re.fullmatch("[0-9a-f]{64}", cid):
            raise ValueError("Worker container ID is invalid")
        return cid

    @staticmethod
    def _start(cid: str, request: dict, limits: OutputLimits) -> bytes:
        with subprocess.Popen(["docker", "start", "-ai", cid], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0) as process:
            capture = PipeCapture(process, limits)
            try:
                stdout, _ = capture.read(json.dumps(request).encode("ascii"),
                                         WORKER_LIMITS["transport_timeout_seconds"])
                if process.returncode:
                    raise ValueError("Worker did not produce a complete response")
                return stdout
            finally:
                try:
                    if process.returncode is None:
                        process.kill()
                        process.wait(timeout=3)
                finally:
                    capture.close()

    def __call__(self, codes, example, timeout, *, workers, allow_trailing_padding, detailed):
        stdin, expected = example
        if type(workers) is not int or not 1 <= workers <= 12 or not 1 <= len(codes) <= 200:
            raise ValueError("Use 1–12 workers and 1–200 candidates per wave")
        if not 0 < timeout <= 1:
            raise ValueError("Offline verification requires a timeout of at most one second")
        request = {"codes": codes, "stdin": stdin, "timeout": timeout,
                   "workers": workers, "modules": self.modules}
        try:
            reply = json.loads(self._transport(request, len(codes)))
            if not isinstance(reply, list) or len(reply) != len(codes):
                raise ValueError("Invalid capture response")
            captured = []
            for row in reply:
                if not isinstance(row, dict):
                    raise ValueError("Invalid candidate capture")
                if set(row) == {"stdout"} and (row["stdout"] is None or isinstance(row["stdout"], str)):
                    if isinstance(row["stdout"], str) and len(row["stdout"].encode("utf-8")) > CANDIDATE_OUTPUT_LIMITS.stdout:
                        raise ValueError("Worker output exceeds the candidate allowance")
                    captured.append(row["stdout"])
                elif set(row) == {"status"} and row["status"] in ("TIMEOUT", "OUTPUT_LIMIT", "INFRASTRUCTURE_ERROR"):
                    captured.append(execute.VerificationOutcome(row["status"]))
                else:
                    raise ValueError("Invalid candidate capture")
        except (OSError, OutputLimitExceeded, subprocess.SubprocessError, ValueError) as exc:
            raise execute.VerificationInfrastructureError("Offline verification worker failed") from exc
        results = execute.compare_outputs(captured, expected, allow_trailing_padding=allow_trailing_padding)
        return results if detailed else [result is execute.VerificationOutcome.PASS for result in results]
