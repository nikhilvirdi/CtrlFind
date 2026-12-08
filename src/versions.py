"""Content-addressed source objects with atomically published immutable versions."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

from .state_io import atomic_output, exclusive_writer


def content_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate key in version data")
    return result


def _read_json(text: str):
    return json.loads(text, object_pairs_hook=_unique)


def _identifier(value, *, version=False):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", value):
        raise ValueError("Invalid version identifier" if version else "Invalid document identifier")
    if version and re.fullmatch(r"(?:CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9])", value, re.I):
        raise ValueError("Reserved version identifier")


class VersionStore:
    def __init__(self, root: Path):
        self.root = Path(root).absolute()
        self.objects_path = self.root / "objects.jsonl"
        self.refs = self.root / "refs"
        self.log_path = self.root / "log.json"
        self.history_path = self.root / "history.json"

    def _check_path(self, path: Path):
        if path.resolve() != path or path.is_symlink():
            raise ValueError("Version store paths must be local and cannot be symlinks")

    def _objects(self) -> dict[str, str]:
        self._check_path(self.objects_path)
        objects = {}
        if self.objects_path.exists():
            with self.objects_path.open(encoding="utf-8") as stream:
                for line in stream:
                    row = _read_json(line)
                    if (not isinstance(row, dict) or set(row) != {"h", "t"}
                            or not isinstance(row["t"], str)
                            or row["h"] != content_hash(row["t"]) or row["h"] in objects):
                        raise ValueError("Invalid, duplicate, or corrupted version object")
                    objects[row["h"]] = row["t"]
        return objects

    def _read_history(self):
        self._check_path(self.history_path)
        self._check_path(self.log_path)
        if self.history_path.exists() and self.log_path.exists():
            raise ValueError("Version store mixes current and historical layouts")
        if self.history_path.exists():
            value = _read_json(self.history_path.read_text(encoding="utf-8"))
            if not isinstance(value, dict) or set(value) != {"schema", "versions"} or value["schema"] != 1:
                raise ValueError("Invalid version history schema")
            return value["versions"], False
        if not self.log_path.exists():
            return [], False
        names = _read_json(self.log_path.read_text(encoding="utf-8"))
        if not isinstance(names, list):
            raise ValueError("Invalid historical version log")
        rows = []
        for name in names:
            _identifier(name, version=True)
            path = self.refs / f"{name}.json"
            self._check_path(path)
            row = _read_json(path.read_text(encoding="utf-8"))
            if not isinstance(row, dict) or row.get("name") != name:
                raise ValueError("Historical reference does not match its name")
            rows.append(row)
        return rows, True

    def _snapshot(self):
        # History is replaced after its objects are durable. Read history first;
        # either object snapshot then contains every object it can reference.
        rows, legacy = self._read_history()
        objects = self._objects()
        if not isinstance(rows, list):
            raise ValueError("Invalid version list")
        seen = set()
        parent = None
        versions = {}
        for record in rows:
            if not isinstance(record, dict) or set(record) != {"name", "parent", "docs"}:
                raise ValueError("Malformed version manifest")
            name, docs = record["name"], record["docs"]
            _identifier(name, version=True)
            if name.casefold() in seen or parent != record["parent"] or not isinstance(docs, dict) or not docs:
                raise ValueError("Duplicate version, invalid parent or empty manifest")
            for doc, oid in docs.items():
                _identifier(doc)
                if not isinstance(oid, str) or oid not in objects:
                    raise ValueError("Manifest references a missing or invalid object")
            versions[name] = docs
            seen.add(name.casefold())
            parent = name
        return versions, objects, rows, legacy

    def snapshots(self) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
        versions, objects, _, _ = self._snapshot()
        return versions, objects

    def text(self, h: str) -> str:
        return self._objects()[h]

    def exists(self) -> bool:
        self._check_path(self.history_path)
        self._check_path(self.log_path)
        return self.history_path.exists() or self.log_path.exists()

    def names(self) -> list[str]:
        return list(self._snapshot()[0])

    def manifest(self, name: str) -> dict[str, str]:
        _identifier(name, version=True)
        return self._snapshot()[0][name]

    def checkout(self, name: str) -> dict[str, str]:
        _identifier(name, version=True)
        versions, objects = self.snapshots()
        return {doc: objects[oid] for doc, oid in versions[name].items()}

    def commit(self, name: str, docs: dict[str, str]) -> dict:
        """Add an immutable version. Concurrent writers fail before reading state."""
        _identifier(name, version=True)
        if not docs or not isinstance(docs, dict):
            raise ValueError("A version needs at least one document")
        self._check_path(self.root)
        self._check_path(self.log_path)
        if self.log_path.exists():
            raise ValueError("Historical version stores are read-only")
        self.root.mkdir(parents=True, exist_ok=True)
        with exclusive_writer(self.root / ".writer.lock"):
            versions, objects, rows, legacy = self._snapshot()
            if legacy:
                raise ValueError("Historical version stores are read-only")
            if name.casefold() in {key.casefold() for key in versions}:
                raise ValueError("Version already exists. Use a new identifier")
            mapping = {}
            count = len(objects)
            for doc, text in docs.items():
                _identifier(doc)
                if not isinstance(text, str):
                    raise ValueError("Version objects must be text")
                oid = content_hash(text)
                if objects.setdefault(oid, text) != text:
                    raise ValueError("Content hash collision")
                mapping[doc] = oid
            if len(objects) != count:
                with atomic_output(self.objects_path) as stream:
                    for oid, text in objects.items():
                        stream.write((json.dumps({"h": oid, "t": text}) + "\n").encode("utf-8"))
            parent = next(reversed(versions), None)
            rows.append({"name": name, "parent": parent, "docs": mapping})
            with atomic_output(self.history_path) as stream:
                stream.write(json.dumps({"schema": 1, "versions": rows}).encode("utf-8"))
            stats = {"version": name, "docs": len(mapping), "new_objects": len(objects) - count}
            if parent:
                stats.update(self._diff(versions[parent], mapping))
            return stats

    @staticmethod
    def _diff(first, second):
        return {"added": len(second.keys() - first.keys()), "removed": len(first.keys() - second.keys()),
                "changed": sum(first[doc] != second[doc] for doc in first.keys() & second.keys())}

    def diff(self, a: str, b: str) -> dict:
        _identifier(a, version=True)
        _identifier(b, version=True)
        versions, _ = self.snapshots()
        return self._diff(versions[a], versions[b])
