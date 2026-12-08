"""Create or verify the exact, provisional CtrlFind source distribution."""

import argparse
import hashlib
from pathlib import Path, PurePosixPath
import re


ROOT = Path(__file__).resolve().parents[1]
ALLOWLIST = ROOT / "release" / "public-files.tsv"
SCOPE = "LICENSE-SCOPE.tsv"
LICENSE_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
CATEGORIES = {"Apache-2.0", "Apache-2.0 + embedded OFL-1.1", "Apache-2.0 license text"}
EXCLUDED = {".git", "artifacts", "notebook", "release", ".github", "__pycache__", ".venv", ".uv-cache"}
SECRETS = re.compile(rb"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----|\b(?:gh[pousr]_[A-Za-z0-9]{30,}|"
                     rb"github_pat_[A-Za-z0-9_]{30,}|hf_[A-Za-z0-9]{25,}|AKIA[0-9A-Z]{16}|"
                     rb"sk-(?:proj-)?[A-Za-z0-9_-]{30,})\b|https?://[^\s/:]+:[^\s/@]+@")


def approved(path):
    relative = PurePosixPath(path)
    if (not relative.parts or relative.is_absolute() or relative.as_posix() != path
            or ".." in relative.parts or EXCLUDED.intersection(relative.parts)
            or re.search(r"[^A-Za-z0-9_./-]", path)
            or (relative.name not in {"LICENSE", "NOTICE", "Dockerfile", ".dockerignore"}
                and relative.suffix not in {".py", ".md", ".toml", ".txt", ".lock", ".svg"})):
        raise ValueError(f"Disallowed export path: {path}")
    return relative


def approved_files():
    manifest = ALLOWLIST.read_text(encoding="utf-8").splitlines()
    if not manifest or manifest[0] != "path\tsha256\tlicense_scope":
        raise ValueError("Missing export allowlist header")
    entries = {}
    for line in manifest[1:]:
        name, digest, category = line.split("\t")
        approved(name)
        if name.casefold() in entries or category not in CATEGORIES or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"Invalid or duplicate allowlist entry: {name}")
        entries[name.casefold()] = (name, digest, category)
    if entries.get("license") != ("LICENSE", LICENSE_SHA256, "Apache-2.0 license text") or "notice" not in entries:
        raise ValueError("The official license text and project notice are required")
    return sorted(entries.values())


def check_file(root, name, digest, *, canonicalize=False):
    path = root.joinpath(*approved(name).parts)
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"Missing or linked file: {name}")
    contents = path.read_bytes()
    if canonicalize:
        contents = contents.replace(b"\r\n", b"\n")
    if hashlib.sha256(contents).hexdigest() != digest:
        raise ValueError(f"File differs from the reviewed bytes: {name}")
    contents.decode("utf-8")
    if SECRETS.search(contents):
        raise ValueError(f"Potential credential in {name}")
    return contents


def scope_text(entries):
    return ("path\tlicense_scope\n" + "".join(f"{name}\t{category}\n" for name, _, category in entries)).encode()


def verify(destination, entries):
    expected = {name for name, _, _ in entries} | {SCOPE}
    actual = set()
    for path in destination.rglob("*"):
        name = path.relative_to(destination).as_posix()
        if path.is_symlink() or path.resolve() != path:
            raise ValueError(f"Linked export asset: {name}")
        if path.is_file():
            actual.add(name)
        elif not path.is_dir() or not any(member.startswith(name + "/") for member in expected):
            raise ValueError(f"Unexpected export directory: {name}")
    if actual != expected:
        raise ValueError(f"Unexpected or missing export files: {sorted(actual ^ expected)}")
    for name, digest, _ in entries:
        check_file(destination, name, digest)
    if (destination / SCOPE).read_bytes() != scope_text(entries):
        raise ValueError("Exported license scope differs from the allowlist")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    path = args.output.absolute()
    if path != path.resolve() or path.is_relative_to(ROOT):
        parser.error("Choose an explicit local directory outside the repository")
    try:
        entries = approved_files()
        if not args.verify:
            contents = {name: check_file(ROOT, name, digest, canonicalize=True) for name, digest, _ in entries}
            path.mkdir(exist_ok=False)
            for name, data in contents.items():
                output = path / name
                output.parent.mkdir(parents=True, exist_ok=True)
                with output.open("xb") as handle:
                    handle.write(data)
            with (path / SCOPE).open("xb") as handle:
                handle.write(scope_text(entries))
        verify(path, entries)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Verified {len(entries)} approved files and the license scope at {path}")


if __name__ == "__main__":
    main()
