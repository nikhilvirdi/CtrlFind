"""Paths for new evaluation reports and their writable embedding cache."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .config import ARTIFACTS, ROOT
from .state_io import exclusive_writer


RUN_OUTPUTS = ARTIFACTS / "evaluation_runs"


def report_path(parser, output: Path | None, filename: str) -> Path:
    path = output if output is not None else RUN_OUTPUTS / filename
    if path.absolute() != path.resolve():
        parser.error("Choose a local output path without symlinks or parent traversal.")
    path = path.resolve()
    if path.suffix.lower() != ".json":
        parser.error("The output path must end in .json.")
    if _protected(path):
        parser.error("Use artifacts/evaluation_runs/ or a path outside the repository for new reports.")
    if path.exists():
        parser.error(f"Output already exists: {path}. Choose a fresh path with --output.")
    return path


def write_report(path: Path, report: dict) -> None:
    contents = json.dumps(report, indent=2, default=str)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(contents.encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
        # Windows rename refuses an existing destination. POSIX rename would replace it.
        if os.name == "nt":
            temporary.rename(path)
        else:
            os.link(temporary, path)
    except FileExistsError:
        raise SystemExit(f"Output already exists: {path}. Choose a fresh path with --output.") from None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _protected(path: Path) -> bool:
    return ((path.is_relative_to(ROOT.resolve()) or path.is_relative_to(ARTIFACTS.resolve()))
            and not path.is_relative_to(RUN_OUTPUTS))


@contextmanager
def evaluation_run(directory: Path, *, resume: bool = False):
    """Reserve a local run directory and hold its writer lock for the whole attempt."""
    path = directory.absolute()
    if path != path.resolve() or _protected(path) or path == RUN_OUTPUTS:
        raise ValueError("Choose a new local directory in evaluation_runs or outside the repository")
    if resume:
        if not path.is_dir() or not (path / "protocol.json").is_file():
            raise ValueError("Resume requires an existing run with a saved protocol")
    else:
        path.mkdir(parents=True, exist_ok=False)
    with exclusive_writer(path / ".run.lock"):
        if (path / "result.json").exists():
            raise ValueError("This run is complete. Choose a new directory")
        yield path


def bind_run(path: Path, protocol_id: str, protocol: dict) -> None:
    """Authenticate all reuse against the current inputs, runtime and policy."""
    manifest = path / "protocol.json"
    marker = json.loads(json.dumps({"protocol_id": protocol_id, "protocol": protocol}))
    if manifest.is_symlink():
        raise ValueError("Run protocol cannot be a symlink")
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != marker:
            raise ValueError("Run protocol does not match current inputs or configuration")
    else:
        write_report(manifest, marker)


def publish_run(path: Path, report: dict) -> Path:
    if report["status"] == "complete":
        destination = path / "result.json"
    else:
        n = 1
        while (path / f"interrupted-{n}.json").exists():
            n += 1
        destination = path / f"interrupted-{n}.json"
    write_report(destination, report)
    return destination


def evaluation_workspace(protocol_id: str) -> Path:
    if len(protocol_id) != 64 or any(char not in "0123456789abcdef" for char in protocol_id):
        raise ValueError("Use a SHA-256 evaluation protocol identity")
    directory = RUN_OUTPUTS / protocol_id
    if directory.resolve() != directory:
        raise SystemExit(f"The evaluation workspace must be a local directory: {directory}")
    return directory


def evaluation_encoder(protocol_id: str, *, workspace: Path | None = None):
    from .encoder import E5

    path = (workspace if workspace is not None else evaluation_workspace(protocol_id)) / "embeddings.npz"
    if path.is_symlink():
        raise SystemExit("The evaluation embedding cache cannot be a symlink")
    return E5(cache_path=path)
