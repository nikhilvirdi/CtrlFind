"""Bounded binary subprocess pipe capture."""
from __future__ import annotations

from dataclasses import dataclass
import os
from selectors import DefaultSelector, EVENT_READ, EVENT_WRITE
import subprocess
import threading
import time


@dataclass(frozen=True)
class OutputLimits:
    stdout: int = 64 * 1024
    stderr: int = 64 * 1024

    def __post_init__(self):
        if any(type(size) is not int or size < 1 for size in (self.stdout, self.stderr)):
            raise ValueError("Output limits must be positive byte counts")


CANDIDATE_OUTPUT_LIMITS = OutputLimits()


class OutputLimitExceeded(Exception):
    """At least one stream exceeded its byte allowance."""


class PipeCapture:
    """Use unbuffered pipes. Stop the producer before closing or joining blocked I/O."""

    def __init__(self, process: subprocess.Popen, limits: OutputLimits):
        self.process = process
        self.limits = limits
        self.wake = threading.Event()
        self.too_large = threading.Event()
        self.errors: list[OSError] = []
        self.buffers = [bytearray(), bytearray()]
        self.threads: list[threading.Thread] = []
        self.closed = threading.Event()

    def _read(self, fd: int, buffer: bytearray, limit: int):
        while not self.closed.is_set():
            try:
                data = os.read(fd, min(8192, limit - len(buffer) + 1))
            except OSError as exc:
                if not self.closed.is_set():
                    self.errors.append(exc)
                return
            if not data:
                return
            if len(data) > limit - len(buffer):
                self.too_large.set()
                self.wake.set()
                return
            buffer.extend(data)

    def _write(self, stdin: bytes):
        pipe = self.process.stdin
        try:
            remaining = memoryview(stdin)
            while remaining and not self.closed.is_set():
                remaining = remaining[os.write(pipe.fileno(), remaining[:8192]):]
        except BrokenPipeError:
            pass  # A completed candidate may leave part of its stdin unread.
        except OSError as exc:
            if not self.closed.is_set():
                self.errors.append(exc)
        finally:
            pipe.close()

    def _start(self, target, *args):
        def task():
            try:
                target(*args)
            finally:
                self.wake.set()

        thread = threading.Thread(target=task, daemon=True)
        thread.start()
        self.threads.append(thread)

    def read(self, stdin: bytes, timeout: float) -> tuple[bytes, bytes]:
        if os.name != "nt":
            return self._read_selectable(stdin, timeout)
        deadline = time.monotonic() + timeout
        self._start(self._read, self.process.stdout.fileno(), self.buffers[0], self.limits.stdout)
        self._start(self._read, self.process.stderr.fileno(), self.buffers[1], self.limits.stderr)
        self._start(self._write, stdin)
        while True:
            self.wake.clear()
            if self.too_large.is_set():
                raise OutputLimitExceeded("Candidate output exceeded its byte allowance")
            if self.errors:
                raise self.errors[0]
            if not any(thread.is_alive() for thread in self.threads):
                self.process.wait(timeout=max(0, deadline - time.monotonic()))
                return bytes(self.buffers[0]), bytes(self.buffers[1])
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(self.process.args, timeout)
            # A thread can signal immediately before it exits.
            self.wake.wait(min(.01, remaining))

    def _read_selectable(self, stdin: bytes, timeout: float) -> tuple[bytes, bytes]:
        deadline = time.monotonic() + timeout
        remaining_input = memoryview(stdin)
        with DefaultSelector() as selector:
            for channel, limit, buffer in zip((self.process.stdout, self.process.stderr),
                                               (self.limits.stdout, self.limits.stderr), self.buffers):
                os.set_blocking(channel.fileno(), False)
                selector.register(channel, EVENT_READ, (limit, buffer))
            if remaining_input:
                os.set_blocking(self.process.stdin.fileno(), False)
                selector.register(self.process.stdin, EVENT_WRITE)
            else:
                self.process.stdin.close()
            while selector.get_map():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(self.process.args, timeout)
                for key, event in selector.select(remaining):
                    try:
                        if event == EVENT_WRITE:
                            remaining_input = remaining_input[os.write(key.fd, remaining_input[:8192]):]
                            if remaining_input:
                                continue
                        else:
                            limit, buffer = key.data
                            data = os.read(key.fd, min(8192, limit - len(buffer) + 1))
                            if len(data) > limit - len(buffer):
                                raise OutputLimitExceeded("Candidate output exceeded its byte allowance")
                            if data:
                                buffer.extend(data)
                                continue
                    except BlockingIOError:
                        continue
                    except BrokenPipeError:
                        if event != EVENT_WRITE:
                            raise
                    selector.unregister(key.fileobj)
                    key.fileobj.close()
        self.process.wait(timeout=max(0, deadline - time.monotonic()))
        return bytes(self.buffers[0]), bytes(self.buffers[1])

    def close(self) -> None:
        self.closed.set()
        deadline = time.monotonic() + 1
        for thread in self.threads:
            thread.join(max(0, deadline - time.monotonic()))
        for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
            stream.close()
        if any(thread.is_alive() for thread in self.threads):
            raise OSError("Subprocess pipes did not close after termination")
