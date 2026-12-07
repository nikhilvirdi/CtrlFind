import errno
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from src import execute


@unittest.skipUnless(sys.platform == "linux", "requires Linux process groups")
class LinuxCandidateTests(unittest.TestCase):
    def test_normal_exit_and_timeout_stop_ordinary_descendants(self):
        child = "import time; time.sleep(25)"
        for timeout in (False, True):
            with self.subTest(timeout=timeout), TemporaryDirectory() as cwd:
                redirect = "" if timeout else ", stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL"
                code = ("import subprocess, sys\nfrom pathlib import Path\n"
                        f"p = subprocess.Popen([sys.executable, '-c', {child!r}]{redirect})\n"
                        "Path('child.pid').write_text(str(p.pid))\n"
                        "print('ok', flush=True)\n")
                args = [sys.executable, "-c", code]
                start = time.monotonic()
                if timeout:
                    with self.assertRaises(subprocess.TimeoutExpired):
                        execute._run_candidate(args, input="x" * (1 << 20), timeout=1, cwd=cwd)
                else:
                    result = execute._run_candidate(args, input="", timeout=1, cwd=cwd)
                    self.assertEqual((result.returncode, result.stdout, result.stderr), (0, "ok\n", ""))
                self.assertLess(time.monotonic() - start, 2.5)
                pid = (Path(cwd) / "child.pid").read_text()
                stat = Path("/proc") / pid / "stat"
                end = time.monotonic() + 1
                while True:
                    try:
                        state = stat.read_text().rsplit(")", 1)[1].split()[0]
                    except FileNotFoundError:
                        break
                    if state in {"Z", "X"}:
                        break
                    self.assertLess(time.monotonic(), end, f"candidate child still running: {pid}")
                    time.sleep(.01)

    def test_cleanup_failure_blocks_matching_stdout(self):
        error = PermissionError(errno.EPERM, "synthetic signal failure")
        with patch("src.execute.os.killpg", side_effect=error):
            with self.assertRaisesRegex(execute.VerificationInfrastructureError, "group termination failed"):
                execute.verify(["print('ok')"], ("", "ok"), workers=1, detailed=True)
