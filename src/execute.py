"""Stage 2: verify candidate snippets by running them on the query's example.

Competitive programming problems ship an example input and its expected
output. A snippet that matches it can be promoted, although one published
example cannot establish general correctness.

Each candidate runs in its own interpreter process, in a throwaway working
directory, with a timeout. On Windows Job Objects contain descendants.
"""
from __future__ import annotations

import os
import locale
import re
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from enum import Enum
import logging
from typing import Sequence

from .config import EXEC_TIMEOUT
from .bounded_io import CANDIDATE_OUTPUT_LIMITS, OutputLimitExceeded, PipeCapture

if os.name == "nt":
    from . import _windows_job

# Recognize the first supported dashed example with bare Input and Output labels.
EXAMPLE_RE = re.compile(
    r"-----Examples?-----\s*Input\s*\n(.*?)\n\s*Output\s*\n(.*?)(?:\n\s*Input\s*\n|\n-----|\Z)",
    re.S,
)
_OUTPUT_DECLARATION = re.compile(r"^-----Output-----[ \t]*\r?\n(.*?)(?=^-----|\Z)", re.M | re.S)
_SEPARATED_INTEGERS = re.compile(
    r"\b(?:space|whitespace)[ -]separated (?:integers?|numbers?)\b"
    r"|\b(?:separate (?:the )?(?:integers|numbers)|(?:integers|numbers) (?:are )?separated)"
    r" (?:by|with) (?:a )?(?:single )?(?:white)?spaces?\b",
    re.I,
)
_LAYOUT_REQUIRED = re.compile(
    r"\b(?:ascii|visual pattern|width|wide|padded|padding|leading|trailing|indent(?:ed|ation)?"
    r"|align(?:ed|ment)?|exactly one space"
    r"|(?:exactly|at least) \d+ (?:digits?|characters?|spaces?)|format(?:ted)? exactly"
    r"|(?:spaces?|blanks?|tabs?) (?:at the (?:start|end)|after (?:each|every|the last|the final))"
    r"|(?:start|end|finish) (?:each|every) (?:line|row) with)\b",
    re.I,
)
_INTEGER_ROW = re.compile(r"[ \t]*(?:[+-]?[0-9]+(?:[ \t]+[+-]?[0-9]+)*[ \t]*)?")


def parse_example(query: str) -> tuple[str, str] | None:
    """Extract the first pair, strip its exterior whitespace, and reject empty fields."""
    m = EXAMPLE_RE.search(query)
    if not m:
        return None
    inp, exp = m.group(1).strip(), m.group(2).strip()
    if not inp or not exp:
        return None
    return inp, exp


def allows_trailing_padding(query: str) -> bool:
    """Opt in only when the output section explicitly specifies separated numbers."""
    match = _OUTPUT_DECLARATION.search(query.partition("-----Example")[0])
    if match is None:
        return False
    declaration = " ".join(match.group(1).split())
    return bool(_SEPARATED_INTEGERS.search(declaration) and not _LAYOUT_REQUIRED.search(declaration))


def _trim_line_ends(output: str) -> str:
    return "\n".join(line.rstrip(" \t") for line in output.split("\n"))


class VerificationInfrastructureError(RuntimeError):
    """Execution failed in a way that cannot safely be ignored by the batch."""


class _LinuxCandidate(subprocess.Popen):
    """Keep the group leader's PID reserved until the group has been signaled."""

    _group_stopped = False

    def stop_group(self):
        if self._group_stopped:
            return
        try:
            os.killpg(self.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError as exc:
            raise VerificationInfrastructureError("Linux candidate group termination failed") from exc
        self._group_stopped = True

    def wait(self, timeout=None):
        if self.returncode is None and not self._group_stopped:
            end = None if timeout is None else time.monotonic() + timeout
            delay = 0.001
            while os.waitid(os.P_PID, self.pid, os.WEXITED | os.WNOWAIT | os.WNOHANG) is None:
                if end is not None:
                    remaining = end - time.monotonic()
                    if remaining <= 0:
                        raise subprocess.TimeoutExpired(self.args, timeout)
                    time.sleep(min(delay, remaining))
                else:
                    time.sleep(delay)
                delay = min(0.05, delay * 2)
            self.stop_group()
        return super().wait(timeout=timeout)


def _run_candidate(args, *, input, timeout, cwd):
    if os.name == "nt":
        return _windows_job.run(args, input=input, timeout=timeout, cwd=cwd)
    encoding = "utf-8" if sys.flags.utf8_mode else locale.getencoding()
    stdin = input.encode(encoding)
    linux = sys.platform == "linux"
    launch = _LinuxCandidate if linux else subprocess.Popen
    candidate = launch(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       bufsize=0, cwd=cwd, start_new_session=linux)
    capture = PipeCapture(candidate, CANDIDATE_OUTPUT_LIMITS)
    try:
        stdout, stderr = capture.read(stdin, timeout)
    finally:
        try:
            if linux:
                try:
                    candidate.stop_group()
                except VerificationInfrastructureError:
                    # Group containment is unresolved. Reap the owned direct child,
                    # and never signal the group again after releasing its leader PID.
                    try:
                        candidate.kill()
                        subprocess.Popen.wait(candidate, timeout=1)
                    except (OSError, subprocess.TimeoutExpired) as exc:
                        raise VerificationInfrastructureError("Linux candidate leader could not be reaped") from exc
                    raise
            elif candidate.returncode is None:
                candidate.kill()
            candidate.wait(timeout=1)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise VerificationInfrastructureError("Candidate cleanup could not be confirmed") from exc
        finally:
            try:
                capture.close()
            except OSError as exc:
                raise VerificationInfrastructureError("Candidate pipes could not be closed") from exc
    decoded = [stream.decode(encoding).replace("\r\n", "\n").replace("\r", "\n")
               for stream in (stdout, stderr)]
    return subprocess.CompletedProcess(args, candidate.returncode, *decoded)


class VerificationOutcome(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    TIMEOUT = "TIMEOUT"
    OUTPUT_LIMIT = "OUTPUT_LIMIT"
    INFRASTRUCTURE_ERROR = "INFRASTRUCTURE_ERROR"


_LOGGER = logging.getLogger(__name__)


def _capture_snippet(code: str, stdin_data: str, timeout: float) -> str | VerificationOutcome | None:
    try:
        with tempfile.TemporaryDirectory(prefix="cand_") as workdir:
            path = os.path.join(workdir, "solution.py")
            with open(path, "w", encoding="utf-8") as f:
                f.write(code)
            try:
                r = _run_candidate([sys.executable, path], input=stdin_data, timeout=timeout, cwd=workdir)
            except subprocess.TimeoutExpired:
                return VerificationOutcome.TIMEOUT
            except OutputLimitExceeded:
                return VerificationOutcome.OUTPUT_LIMIT
            except UnicodeError:
                _LOGGER.warning("Candidate input or output encoding failed")
                return VerificationOutcome.INFRASTRUCTURE_ERROR
            except OSError as exc:
                if os.name == "nt":
                    if isinstance(exc, _windows_job.PipeCaptureError):
                        _LOGGER.warning("%s", exc)
                        return VerificationOutcome.INFRASTRUCTURE_ERROR
                    raise VerificationInfrastructureError("Windows candidate launch or cleanup failed") from exc
                _LOGGER.warning("Candidate subprocess failed to run")
                return VerificationOutcome.INFRASTRUCTURE_ERROR
            if r.stdout is None or r.stderr is None:
                _LOGGER.warning("A candidate output pipe could not be read")
                return VerificationOutcome.INFRASTRUCTURE_ERROR
            return r.stdout.strip() if r.returncode == 0 else None
    except (OSError, UnicodeError):
        _LOGGER.warning("Candidate temporary file setup or cleanup failed")
        return VerificationOutcome.INFRASTRUCTURE_ERROR


def run_snippet(code: str, stdin_data: str, timeout: float = EXEC_TIMEOUT, *,
                strict: bool = False) -> str | None:
    """Return stripped stdout, or None when this call has no successful output."""
    output = _capture_snippet(code, stdin_data, timeout)
    if isinstance(output, VerificationOutcome):
        if strict and output is VerificationOutcome.INFRASTRUCTURE_ERROR:
            raise VerificationInfrastructureError("Candidate execution infrastructure failed")
        return None
    return output


def verify(
    codes: Sequence[str],
    example: tuple[str, str],
    timeout: float = EXEC_TIMEOUT,
    workers: int | None = None,
    *,
    allow_trailing_padding: bool = False,
    strict: bool = False,
    detailed: bool = False,
) -> list[bool] | list[VerificationOutcome]:
    """Compare successful captures against the normalized published example."""
    inp, exp = example
    if detailed:
        outs = capture_batch(codes, inp, timeout, workers)
    elif strict:
        outs = _run_batch(codes, workers, lambda code: run_snippet(code, inp + "\n", timeout, strict=True))
    else:
        outs = _run_batch(codes, workers, lambda code: run_snippet(code, inp + "\n", timeout))
    outcomes = compare_outputs(outs, exp, allow_trailing_padding=allow_trailing_padding)
    return outcomes if detailed else [outcome is VerificationOutcome.PASS for outcome in outcomes]


def capture_batch(codes: Sequence[str], stdin: str, timeout: float, workers: int | None):
    """Capture candidate outcomes using stdin alone. No expected output is needed."""
    return _run_batch(codes, workers, lambda code: _capture_snippet(code, stdin + "\n", timeout))


def _run_batch(codes, workers, run):
    workers = workers or os.cpu_count() or 2
    with ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            return list(pool.map(run, codes))
        except BaseException:
            if os.name == "nt" or sys.platform == "linux":
                pool.shutdown(wait=True, cancel_futures=True)
            raise


def compare_outputs(outs: Sequence[str | VerificationOutcome | None], exp: str, *,
                    allow_trailing_padding: bool = False) -> list[VerificationOutcome]:
    """Compare stripped, decoded stdout. Only eligible integer rows trim line-end spaces and tabs."""
    trim = allow_trailing_padding and all(_INTEGER_ROW.fullmatch(line) for line in exp.split("\n"))
    if trim:
        exp = _trim_line_ends(exp)
    outcomes = []
    for output in outs:
        if isinstance(output, VerificationOutcome):
            outcomes.append(output)
        elif output is not None and (_trim_line_ends(output) if trim else output) == exp:
            outcomes.append(VerificationOutcome.PASS)
        else:
            outcomes.append(VerificationOutcome.FAIL)
    return outcomes
