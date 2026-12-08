"""Paths for new evaluation reports and their writable embedding cache."""

import json
from pathlib import Path

from .config import ARTIFACTS


RUN_OUTPUTS = ARTIFACTS / "evaluation_runs"


def report_path(parser, output: Path | None, filename: str) -> Path:
    path = output if output is not None else RUN_OUTPUTS / filename
    if path.is_symlink():
        parser.error(f"Output already exists: {path}. Choose a fresh path with --output.")
    path = path.resolve()
    if path.suffix.lower() != ".json":
        parser.error("The output path must end in .json.")
    if path.is_relative_to(ARTIFACTS.resolve()) and not path.is_relative_to(RUN_OUTPUTS):
        parser.error("Use artifacts/evaluation_runs/ or a path outside artifacts/ for new reports.")
    if path.exists():
        parser.error(f"Output already exists: {path}. Choose a fresh path with --output.")
    return path


def write_report(path: Path, report: dict) -> None:
    contents = json.dumps(report, indent=2, default=str)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as handle:
            handle.write(contents)
    except FileExistsError:
        raise SystemExit(f"Output already exists: {path}. Choose a fresh path with --output.") from None


def evaluation_workspace(protocol_id: str) -> Path:
    if len(protocol_id) != 64 or any(char not in "0123456789abcdef" for char in protocol_id):
        raise ValueError("Use a SHA-256 evaluation protocol identity")
    directory = RUN_OUTPUTS / protocol_id
    if directory.resolve() != directory:
        raise SystemExit(f"The evaluation workspace must be a local directory: {directory}")
    return directory


def evaluation_encoder(protocol_id: str):
    from .encoder import E5

    path = evaluation_workspace(protocol_id) / "embeddings.npz"
    if path.is_symlink():
        raise SystemExit("The evaluation embedding cache cannot be a symlink")
    return E5(cache_path=path)
