"""Bundle the research repository and validate an exact restore under a private root."""

import argparse
from collections import Counter
from contextlib import contextmanager
from hashlib import file_digest, sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
BASELINE = "e44b746"
GENERATED = {"__pycache__", ".ipynb_checkpoints", ".git", ".ruff_cache", ".pytest_cache"}


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *map(str, args)])


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


@contextmanager
def blob_reader(repo):
    with subprocess.Popen(["git", "-C", str(repo), "cat-file", "--batch"],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        try:
            def read(oid):
                process.stdin.write(oid.encode("ascii") + b"\n")
                process.stdin.flush()
                returned, kind, length = process.stdout.readline().decode("ascii").split()
                if returned != oid or kind != "blob":
                    raise ValueError(f"Expected blob {oid}")
                data = process.stdout.read(int(length))
                if len(data) != int(length) or process.stdout.read(1) != b"\n":
                    raise ValueError(f"Incomplete blob {oid}")
                return data

            yield read
        finally:
            process.stdin.close()


def baseline_blobs(repo, revision):
    entries = {}
    for row in git(repo, "ls-tree", "-r", "-z", revision).split(b"\0"):
        if row:
            metadata, path = row.split(b"\t", 1)
            _, kind, oid = metadata.decode("ascii").split()
            if kind != "blob":
                raise ValueError(f"Unexpected tree entry at {path!r}")
            entries[path.decode("utf-8")] = oid
    return entries


def local_evidence(repo):
    for folder in (repo / "artifacts", repo / "notebook"):
        for path in folder.rglob("*"):
            relative = path.relative_to(repo)
            if not (GENERATED.intersection(relative.parts) or path.suffix in (".pyc", ".pyo")):
                if path.is_symlink():
                    raise ValueError(f"Unexpected link in the evidence tree at {relative}")
                if path.is_file():
                    yield relative.as_posix()
    if (repo / "Problem Statement.pdf").is_file():
        yield "Problem Statement.pdf"


def refs(repo):
    return dict(line.split(" ", 1) for line in git(repo, "for-each-ref", "--format=%(refname) %(objectname)")
                .decode("utf-8").splitlines())


def symbolic_refs(repo):
    lines = git(repo, "for-each-ref", "--format=%(refname) %(symref)").decode("utf-8").splitlines()
    return dict(line.split(" ", 1) for line in lines if not line.endswith(" "))


def build_bundle(repo, archive, scratch, source_refs, head, aliases):
    mirror = scratch / "mirror.git"
    git(repo, "clone", "--quiet", "--mirror", "--no-hardlinks", repo, mirror)
    if refs(mirror) != source_refs:
        raise ValueError("Mirror references differ from the source")
    reachable = set(git(repo, "rev-list", "--all").decode("ascii").splitlines())
    reflog = set(git(repo, "reflog", "--all", "--format=%H").decode("ascii").splitlines())
    reflog_only = sorted(reflog - reachable)
    for commit in reflog_only:
        git(mirror, "update-ref", f"refs/archive/reflog/{commit}", commit)
    bundle = archive / "research.bundle"
    git(mirror, "bundle", "create", bundle, "--all")
    restored = scratch / "restored.git"
    git(scratch, "init", "--bare", "--quiet", restored)
    git(restored, "bundle", "verify", bundle)
    git(restored, "fetch", "--quiet", "--no-tags", bundle, "+refs/*:refs/*")
    git(restored, "symbolic-ref", "HEAD", head)
    for name, target in aliases.items():
        git(restored, "symbolic-ref", name, target)
    if (refs(restored) != refs(mirror) or symbolic_refs(restored) != aliases
            or git(restored, "rev-parse", "HEAD") != git(repo, "rev-parse", "HEAD")):
        raise ValueError("Restored history or HEAD differs")
    git(restored, "fsck", "--full", "--no-reflogs")
    return restored, reflog_only


def evidence_metadata(name, revision):
    if name.startswith("artifacts/"):
        group = name.split("/", 2)[1].split(".", 1)[0]
        return group, "private research evidence; dataset or benchmark material may be present", [
            "repository path and bytes", "docs/reproduction.md", "study-specific receipts and runtime"]
    if name.startswith("notebook/") or name.endswith(".pdf"):
        return "historical research", "private; redistribution rights unresolved", ["archived source and inputs"]
    return revision, "private snapshot; consult the separate publication allowlist", ["recorded Git revision"]


def capture(repo, archive, tracked, revision):
    entries = []
    stored = {}
    with blob_reader(repo) as read_blob:
        for name in sorted(tracked.keys() | set(local_evidence(repo))):
            source = repo / name
            if source.is_symlink() or not source.is_file():
                raise ValueError(f"Missing or linked source at {name}")
            checksum = digest(source)
            oid = tracked.get(name)
            size = source.stat().st_size
            if oid and sha256(read_blob(oid)).hexdigest() == checksum:
                location = f"research.bundle#{oid}"
            elif (checksum, size) in stored:
                location = stored[checksum, size]
            else:
                location = f"worktree/{name}"
                target = archive / location
                target.parent.mkdir(parents=True, exist_ok=True)
                with source.open("rb") as original, target.open("xb") as copy:
                    shutil.copyfileobj(original, copy)
                if digest(target) != checksum:
                    raise ValueError(f"Source changed while copying {name}")
                stored[checksum, size] = location
            investigation, classification, dependencies = evidence_metadata(name, revision)
            entries.append({"original_path": name, "archive_path": location, "sha256": checksum, "size": size,
                            "investigation": investigation, "source_revision": revision if oid else None,
                            "capture_revision": revision, "reproduction_dependencies": dependencies,
                            "redistribution": classification})
    return entries


def restore_and_verify(repo, archive, restored, destination, entries):
    with blob_reader(restored) as read_blob:
        for entry in entries:
            name = entry["original_path"]
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            location = entry["archive_path"]
            if location.startswith("research.bundle#"):
                target.write_bytes(read_blob(location.split("#", 1)[1]))
            else:
                shutil.copyfile(archive / location, target)
            if (target.stat().st_size != entry["size"] or digest(target) != entry["sha256"]
                    or digest(repo / name) != entry["sha256"]):
                raise ValueError(f"Restore or original checksum mismatch at {name}")
    validator = destination / "tools/research_archive.py"
    receipt = json.loads(subprocess.check_output([sys.executable, "-B", str(validator), "verify"]))
    if receipt["exact"] != 137:
        raise ValueError("Expected all 137 historical receipt entries")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-root", type=Path, required=True, help="Existing access-controlled local directory")
    args = parser.parse_args()
    parent = args.private_root.absolute()
    if parent.resolve() != parent or parent.is_relative_to(ROOT) or not parent.is_dir():
        parser.error("Choose an existing local private root outside the repository")
    revision = git(ROOT, "rev-parse", "HEAD").decode("ascii").strip()
    if not revision.startswith(BASELINE) or git(ROOT, "diff", "--name-only", "HEAD"):
        parser.error(f"Archive the intact {BASELINE} baseline before changing tracked files")
    archive = parent / f"research-{revision[:12]}"
    archive.mkdir(mode=0o700, exist_ok=False)
    source_refs = refs(ROOT)
    aliases = symbolic_refs(ROOT)
    head = git(ROOT, "symbolic-ref", "HEAD").decode("ascii").strip()
    tracked = baseline_blobs(ROOT, revision)
    with TemporaryDirectory(prefix="restore-", dir=parent) as temporary:
        scratch = Path(temporary)
        restored, reflog_only = build_bundle(ROOT, archive, scratch, source_refs, head, aliases)
        entries = capture(ROOT, archive, tracked, revision)
        receipt = restore_and_verify(ROOT, archive, restored, scratch / "worktree", entries)
    if refs(ROOT) != source_refs or symbolic_refs(ROOT) != aliases or git(ROOT, "diff", "--name-only", "HEAD"):
        raise ValueError("The source repository changed during archival capture")
    fingerprints = json.loads(subprocess.check_output([sys.executable, "-B", str(ROOT / "tools/research_archive.py"),
                                                       "source-fingerprints"]))
    pending = [record["sha256"] for source in fingerprints["receipts"].values()
               for record in source.values() if record["match"] is None]
    bundle = archive / "research.bundle"
    summary = {"status": "validated", "revision": revision, "head": head, "source_refs": source_refs,
               "symbolic_refs": aliases,
               "reflog_only_commits": reflog_only, "bundle_sha256": digest(bundle),
               "bundle_size": bundle.stat().st_size, "restored_files": len(entries),
               "archived_bytes": sum(entry["size"] for entry in entries),
               "storage": dict(Counter(entry["archive_path"].split("/", 1)[0].split("#", 1)[0] for entry in entries)),
               "receipt_validation": receipt, "unresolved_fingerprint_references": len(pending),
               "unresolved_fingerprint_digests": len(set(pending)),
               "exclusions": ["virtual environments and package caches", "bytecode and notebook checkpoints",
                              "external model, dataset and container caches", "Git configuration and credentials",
                              "tool temporary directories outside the baseline and local evidence roots"]}
    write_json(archive / "manifest.json", entries)
    write_json(archive / "historical-fingerprints.json", fingerprints)
    write_json(archive / "validation.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
