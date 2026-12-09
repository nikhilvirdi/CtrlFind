"""Relay source and sample stdin to an offline Linux verification worker."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import re
import subprocess
from threading import Lock
import time
from uuid import uuid4

from . import execute
from .bounded_io import CANDIDATE_OUTPUT_LIMITS, OutputLimitExceeded, OutputLimits, PipeCapture


WORKER_LIMITS = {
    "isolation": "one-container-per-candidate-v1",
    "allocation": "fixed-share-by-configured-workers",
    "memory_mib": 4096, "cpus": 12, "pids": 256, "tmpfs_mib": 512,
    "uid": 65534, "stdout_bytes": CANDIDATE_OUTPUT_LIMITS.stdout,
    "stderr_bytes": CANDIDATE_OUTPUT_LIMITS.stderr, "transport_stderr_bytes": 65536,
    "transport_timeout_seconds": 240,
}
CPU_PERIOD_US = 100_000
WAVE_LABEL = "io.ctrlfind.verification-wave"


def candidate_limits(workers: int) -> dict[str, int]:
    if type(workers) is not int or not 1 <= workers <= WORKER_LIMITS["cpus"]:
        raise ValueError("Use 1–12 offline verification workers")
    return {"memory_mib": WORKER_LIMITS["memory_mib"] // workers,
            "tmpfs_mib": WORKER_LIMITS["tmpfs_mib"] // workers,
            "pids": WORKER_LIMITS["pids"] // workers,
            "cpu_period_us": CPU_PERIOD_US,
            "cpu_quota_us": WORKER_LIMITS["cpus"] * CPU_PERIOD_US // workers}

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
row, = capture_batch([request["code"]], request["stdin"], request["timeout"], 1)
print(json.dumps({"status": row.value} if isinstance(row, VerificationOutcome)
                 else {"stdout": row}, ensure_ascii=True))
"""


class OfflineVerifier:
    """Run each candidate in a fresh container from a reviewed local Linux image."""

    def __init__(self, image: str):
        if not re.fullmatch("sha256:[0-9a-f]{64}", image):
            raise ValueError("Use a local Linux image ID of the form sha256:<64 hex digits>")
        self.image = image
        self._image_checked = False
        self._wave_lock = Lock()
        self.modules = {
            name: Path(__file__).with_name(name).read_text(encoding="utf-8")
            for name in ("execute.py", "config.py", "bounded_io.py")
        }

    def _check_image(self) -> None:
        if not self._image_checked:
            inspected = subprocess.run(
                ["docker", "image", "inspect", "--format", "{{.Os}} {{json .Config.Volumes}}", self.image],
                capture_output=True, check=True, timeout=10,
            ).stdout.strip()
            if inspected not in (b"linux null", b"linux {}"):
                raise ValueError("Worker image must be Linux and declare no writable volumes")
            self._image_checked = True

    def _command(self, wave: str, limits: dict[str, int]) -> list[str]:
        memory = f"{limits['memory_mib']}m"
        return [
            "docker", "run", "--rm", "--label", f"{WAVE_LABEL}={wave}", "--hostname", "ctrlfind-candidate",
            "--init", "--pull", "never", "-i", "--network", "none",
            "--read-only", "--user", "65534:65534", "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges", "--memory", memory, "--memory-swap", memory,
            "--ipc", "none", "--cgroupns", "private", "--pids-limit", str(limits["pids"]),
            "--cpu-period", str(limits["cpu_period_us"]), "--cpu-quota", str(limits["cpu_quota_us"]),
            "--log-driver", "none", "--tmpfs", f"/tmp:rw,noexec,nosuid,nodev,size={limits['tmpfs_mib']}m,mode=1777",
            "--tmpfs", "/app:ro,noexec,nosuid,nodev,size=1m", "--workdir", "/tmp",
            "--entrypoint", "/usr/bin/env", self.image, "-i",
            "PATH=/opt/worker-python/bin:/usr/local/bin:/usr/bin:/bin", "HOME=/tmp", "LANG=C.UTF-8",
            "python", "-B", "-X", "utf8", "-c", _WORKER,
        ]

    def _transport(self, wave: str, request: dict, limits: dict[str, int]) -> bytes:
        # JSON escaping can use six ASCII bytes for one output byte.
        transport_limits = OutputLimits(6 * CANDIDATE_OUTPUT_LIMITS.stdout + 160,
                                        WORKER_LIMITS["transport_stderr_bytes"])
        with subprocess.Popen(self._command(wave, limits), stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0) as process:
            capture = PipeCapture(process, transport_limits)
            try:
                stdout, _ = capture.read(json.dumps(request).encode("ascii"),
                                         WORKER_LIMITS["transport_timeout_seconds"])
                if process.returncode:
                    raise ValueError("Candidate container did not produce a complete response")
                return stdout
            finally:
                try:
                    if process.returncode is None:
                        process.kill()
                        process.wait(timeout=3)
                finally:
                    capture.close()

    @staticmethod
    def _containers(wave: str, timeout: float = 10) -> list[str]:
        listed = subprocess.check_output(["docker", "container", "ls", "--all", "--quiet", "--no-trunc",
                                          "--filter", f"label={WAVE_LABEL}={wave}"], timeout=timeout)
        containers = listed.decode("ascii").splitlines()
        if not all(re.fullmatch(r"[0-9a-f]{64}", cid) for cid in containers):
            raise ValueError("Invalid candidate container inventory")
        return containers

    def _cleanup_wave(self, wave: str) -> None:
        remaining = self._containers(wave)
        if not remaining:
            return
        # Daemon auto-removal may race this request. Verify the exact wave is absent.
        subprocess.run(["docker", "container", "rm", "-f", *remaining], capture_output=True, timeout=10)
        deadline = time.monotonic() + 10
        while self._containers(wave, timeout=max(0.01, deadline - time.monotonic())):
            if time.monotonic() >= deadline:
                raise ValueError("Candidate container removal could not be confirmed")
            time.sleep(0.05)

    def _capture_candidate(self, wave: str, code: str, stdin: str, timeout: float, limits: dict[str, int]):
        request = {"code": code, "stdin": stdin, "timeout": timeout, "modules": self.modules}
        row = json.loads(self._transport(wave, request, limits))
        if isinstance(row, dict):
            if set(row) == {"stdout"}:
                output = row["stdout"]
                if output is None or (isinstance(output, str)
                                      and len(output.encode("utf-8")) <= CANDIDATE_OUTPUT_LIMITS.stdout):
                    return output
            elif set(row) == {"status"} and row["status"] in ("TIMEOUT", "OUTPUT_LIMIT", "INFRASTRUCTURE_ERROR"):
                return execute.VerificationOutcome(row["status"])
        raise ValueError("Invalid candidate capture")

    def __call__(self, codes, example, timeout, *, workers, allow_trailing_padding, detailed):
        stdin, expected = example
        limits = candidate_limits(workers)
        if not 1 <= len(codes) <= 200:
            raise ValueError("Use 1–200 candidates per wave")
        if not 0 < timeout <= 1:
            raise ValueError("Offline verification requires a timeout of at most one second")
        try:
            with self._wave_lock:
                self._check_image()
                wave = uuid4().hex
                try:
                    captured = [None] * len(codes)
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        try:
                            jobs = {pool.submit(self._capture_candidate, wave, code, stdin, timeout, limits): i
                                    for i, code in enumerate(codes)}
                            for job in as_completed(jobs):
                                captured[jobs[job]] = job.result()
                        except BaseException:
                            pool.shutdown(wait=True, cancel_futures=True)
                            raise
                finally:
                    self._cleanup_wave(wave)
        except (OSError, OutputLimitExceeded, subprocess.SubprocessError, ValueError) as exc:
            raise execute.VerificationInfrastructureError("Offline verification worker failed") from exc
        results = execute.compare_outputs(captured, expected, allow_trailing_padding=allow_trailing_padding)
        return results if detailed else [result is execute.VerificationOutcome.PASS for result in results]
