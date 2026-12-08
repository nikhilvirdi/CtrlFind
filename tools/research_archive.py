"""Validate private historical receipts without loading models, datasets, or candidate code."""
from __future__ import annotations

import argparse
from collections.abc import Iterable
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
# Archive-relative filename, trusted receipt hash, field, member directory.
RECEIPTS = (
    ("verification_depth_v3_post_stop_audit.json", "d2a4063026a7d4c73ab1710218d7ea5de772883048e8a8d3debadbc1fd5a49f3",
     "archived_artifact_sha256", "verification_depth_v3_run"),
    ("verification_depth_v3_run/frozen_before.json", "ba2610f7402d324aa3a72a17e256cd8a06f0fe99e2ea0dc0b139b80e9458c88a",
     "sha256", ""),
    ("step4_version_run/replay.json", "f857c14182689002992ed2198f26540c9e22ae9d09b2992e9c55e3e2129896e6",
     "sha256", "step4_version_run"),
    ("step5_adapt_run/release_checks.json", "1771e60ef77c7a845747cb00241bec367a4d739c6a20288d25dab8261e393ef6",
     "new_output_inventory", ""),
    ("phase_b/artifact_sha256.json", "a4a1b58d029043bbc873da4ff6447d463e1d6fbfb7bc6bb5845d0ab336780808",
     None, "phase_b"),
    ("behavioral_evidence/artifact_sha256.json", "7b2b3f3954af3f27628eac410765e0a17b67f85f7f0c8d1cc1f885cb8942c4b1",
     None, "behavioral_evidence"),
    ("embedding_research/artifact_sha256.json", "fc52acf6b9ea0ed2875bf136e99704edb712594773f7d6203cd0a31977181eed",
     None, "embedding_research"),
)
CHECKOUT_CRLF = {"baseline_frozen.json", "appsretrieval_results.json"}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def safe_member(root: Path, name: str) -> Path:
    member = PurePosixPath(name)
    if member.is_absolute() or not member.parts or ".." in member.parts or ":" in name or "\\" in name:
        raise ValueError("Unsafe archive member")
    path = root.joinpath(*member.parts)
    if path.resolve() != path or not path.is_relative_to(root):
        raise ValueError("Archive members cannot traverse symlinks")
    return path


def verify_archive(root: Path, *, checkout_eol: bool = False) -> dict:
    root = root.resolve()
    checked, missing, mismatched, converted, unavailable = [], [], [], [], []
    for receipt, expected, field, prefix in RECEIPTS:
        path = safe_member(root, receipt)
        if not path.is_file():
            unavailable.append(receipt)
            continue
        content = path.read_bytes()
        if sha(content) != expected:
            mismatched.append(receipt)
            continue
        entries = json.loads(content)
        if field is not None:
            entries = entries[field]
        for filename, record in entries.items():
            name = filename.removeprefix("artifacts/") if filename.startswith("artifacts/") else (
                f"{prefix}/{filename}" if prefix else filename
            )
            member = safe_member(root, name)
            if not member.is_file():
                missing.append(name)
                continue
            expected = record if isinstance(record, str) else record.get("expected", record.get("sha256"))
            length = record.get("bytes") if isinstance(record, dict) else None
            with member.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual == expected and (length is None or member.stat().st_size == length):
                checked.append(name)
            elif checkout_eol and name in CHECKOUT_CRLF:
                data = member.read_bytes()
                canonical = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
                if sha(canonical) == expected and (length is None or len(canonical) == length):
                    converted.append(name)
                else:
                    mismatched.append(name)
            else:
                mismatched.append(name)
    return {"exact": len(checked), "checkout_eol_matches": converted, "missing": missing,
            "unavailable_receipts": unavailable, "mismatched": mismatched}


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=ROOT)


def variants(content: bytes) -> Iterable[tuple[str, bytes]]:
    yield "Git bytes", content
    lf = content.removeprefix(b"\xef\xbb\xbf").replace(b"\r\n", b"\n")
    for mode, normalized in (("LF", lf), ("CRLF", lf.replace(b"\n", b"\r\n"))):
        yield mode, normalized
        yield f"{mode} with BOM", b"\xef\xbb\xbf" + normalized


def source_fingerprints(root: Path) -> dict:
    root = root.resolve()
    targets = {}
    for relative, field in (("step5_adapt_run/implementation.json", "sha256"),
                            ("step5_adapt_run/release_checks.json", "final_source_sha256")):
        receipt = safe_member(root, relative)
        targets[relative] = json.loads(receipt.read_bytes())[field]
    files = sorted({path for group in targets.values() for path in group})
    revisions = git("log", "--all", "--reflog", "--format=%H", "--", *files).decode().splitlines()
    hits = {path: {} for path in files}
    for revision in dict.fromkeys(revisions):
        for path in files:
            result = subprocess.run(["git", "show", f"{revision}:{path}"], cwd=ROOT, capture_output=True)
            if result.returncode == 0:
                for encoding, data in variants(result.stdout):
                    hits[path].setdefault(sha(data), {"commit": revision, "representation": encoding})
    return {"source_revisions_checked": len(set(revisions)), "receipts": {
        receipt: {path: {"sha256": expected, "match": hits[path].get(expected)}
                  for path, expected in entries.items()}
        for receipt, entries in targets.items()
    }}


def stage_source(revision: str, directory: Path) -> int:
    if not re.fullmatch(r"[0-9a-f]{7,40}", revision):
        raise ValueError("Specify an explicit Git commit SHA")
    commit = git("rev-parse", "--verify", f"{revision}^{{commit}}").decode().strip()
    path = directory.absolute()
    if path.resolve() != path or path.is_relative_to(ROOT.resolve()):
        raise ValueError("Stage historical source in a fresh private directory outside the repository")
    path.mkdir(parents=True, exist_ok=False)
    files = git("ls-tree", "-rz", "--name-only", commit).decode().split("\0")
    files = [file for file in files if file.endswith(".py") or file in ("docs/research-log.md", "requirements.txt",
                                                                        "requirements-demo.txt")]
    for file in files:
        dest = safe_member(path, file)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as stream:
            stream.write(git("show", f"{commit}:{file}"))
    (path / "source-commit.txt").write_text(commit + "\n", encoding="utf-8")
    return len(files)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    verified = commands.add_parser("verify")
    verified.add_argument("--archive-root", type=Path, default=ROOT / "artifacts")
    verified.add_argument("--allow-unavailable", action="store_true")
    verified.add_argument("--checkout-eol", action="store_true")
    fingerprints = commands.add_parser("source-fingerprints")
    fingerprints.add_argument("--archive-root", type=Path, default=ROOT / "artifacts")
    stage = commands.add_parser("stage-source")
    stage.add_argument("--revision", required=True)
    stage.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.command == "stage-source":
            print(f"Staged {stage_source(args.revision, args.run_dir)} source files")
            return 0
        if args.command == "source-fingerprints":
            print(json.dumps(source_fingerprints(args.archive_root), indent=2))
            return 0
        result = verify_archive(args.archive_root, checkout_eol=args.checkout_eol)
        print(json.dumps(result, indent=2))
        if result["mismatched"]:
            return 1
        unavailable = result["missing"] or result["unavailable_receipts"]
        return 2 if unavailable and not args.allow_unavailable else 0
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
