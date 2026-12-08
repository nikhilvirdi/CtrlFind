"""Atomic publication and local-file writer exclusion."""
from contextlib import contextmanager
import os
from pathlib import Path
import tempfile


@contextmanager
def exclusive_writer(path: Path):
    """Reject concurrent writers. The OS releases the lock on process exit."""
    if path.is_symlink():
        raise ValueError("State lock cannot be a symlink")
    with path.open("a+b") as stream:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            def lock():
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)

            def unlock():
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            def lock():
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

            def unlock():
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        try:
            lock()
        except OSError as exc:
            raise RuntimeError(f"Cannot acquire exclusive writer lock for {path.name}") from exc
        try:
            yield
        finally:
            unlock()


@contextmanager
def atomic_output(path: Path):
    """Publish a complete replacement from a unique file in the same directory."""
    if path.is_symlink():
        raise ValueError("State file cannot be a symlink")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            temporary.replace(path)
        finally:
            handle.close()
            temporary.unlink(missing_ok=True)
