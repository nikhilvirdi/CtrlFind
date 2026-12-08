import errno
import gc
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest
import warnings
from unittest.mock import patch

from src import execute


@unittest.skipUnless(sys.platform == "linux", "requires Linux process groups")
class LinuxCandidateTests(unittest.TestCase):
    def test_output_limit_stops_descendant_holding_pipes(self):
        code = (
            "from pathlib import Path\n"
            "import subprocess, sys, time\n"
            "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(4)'])\n"
            "Path('child').write_text(str(child.pid))\n"
            "sys.stdout.buffer.write(b'x' * 65537); sys.stdout.flush(); time.sleep(4)"
        )
        with TemporaryDirectory() as cwd:
            with self.assertRaises(execute.OutputLimitExceeded):
                execute._run_candidate([sys.executable, "-c", code], input="", timeout=1, cwd=cwd)
            stat = Path("/proc") / (Path(cwd) / "child").read_text() / "stat"
            deadline = time.monotonic() + 1
            while True:
                try:
                    state = stat.read_text().rsplit(")", 1)[1].split()[0]
                except FileNotFoundError:
                    break
                if state in {"Z", "X"}:
                    break
                self.assertLess(time.monotonic(), deadline)
                time.sleep(.01)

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
        processes = []
        launch = execute._LinuxCandidate

        def record(*args, **kwargs):
            child = launch(*args, **kwargs)
            processes.append(child)
            return child

        with (patch("src.execute.os.killpg", side_effect=error),
              patch("src.execute._LinuxCandidate", side_effect=record),
              warnings.catch_warnings(record=True) as observed):
            warnings.simplefilter("always", ResourceWarning)
            with self.assertRaisesRegex(execute.VerificationInfrastructureError, "group termination failed"):
                execute.verify(["print('ok')"], ("", "ok"), workers=1, detailed=True)
            child = processes.pop()
            self.assertIsNotNone(child.returncode)
            self.assertTrue(all(pipe.closed for pipe in (child.stdin, child.stdout, child.stderr)))
            del child
            gc.collect()
            self.assertFalse(any(issubclass(item.category, ResourceWarning) for item in observed))
