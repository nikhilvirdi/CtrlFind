from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.cache import DEFAULT_IDENTITY, EmbeddingCache
from src.state_io import exclusive_writer
from src.versions import VersionStore, content_hash


class VersionIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.store = VersionStore(self.root)

    def test_invalid_names_and_reference_replacement(self):
        for name in ("../../escape", "C:\\escape", "/escape", "v1.json", "a\\b", "CON", " v1"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.store.commit(name, {"a": "code"})
        self.store.commit("v1", {"a": "code"})
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.store.commit("V1", {"a": "replacement"})
        with self.assertRaises(KeyError):
            self.store.manifest("missing")
        self.assertEqual(self.store.checkout("v1"), {"a": "code"})

    def test_invalid_documents_and_objects_are_rejected(self):
        with self.assertRaises(ValueError):
            self.store.commit("v1", {"../a": "code"})
        self.store.commit("v1", {"a": "code"})
        valid = self.store.objects_path.read_bytes()
        for content in (b"", b'{"h":"wrong","t":"code"}\n', valid + valid):
            self.store.objects_path.write_bytes(content)
            with self.assertRaises(ValueError):
                self.store.checkout("v1")

    def test_invalid_manifest_structure_and_duplicate_json_keys(self):
        self.store.commit("v1", {"a": "code"})
        for text in ('{"schema":1,"schema":1,"versions":[]}', '{"schema":1,"versions":{}}',
                     '{"schema":1,"versions":[{"name":"v1","parent":"v1","docs":{"a":"missing"}}]}'):
            self.store.history_path.write_text(text, encoding="utf-8")
            with self.assertRaises(ValueError):
                self.store.names()

    def test_interrupted_publication_keeps_old_scope_and_can_retry(self):
        self.store.commit("v1", {"a": "code"})
        history = self.store.history_path.read_bytes()
        original = Path.replace

        def interrupt(source, destination):
            if destination == self.store.history_path:
                raise OSError("synthetic publication failure")
            return original(source, destination)

        with patch.object(Path, "replace", interrupt), self.assertRaises(OSError):
            self.store.commit("v2", {"b": "new code"})
        self.assertEqual(self.store.history_path.read_bytes(), history)
        self.assertEqual(self.store.checkout("v1"), {"a": "code"})
        self.assertEqual(self.store.names(), ["v1"])
        self.assertEqual(self.store.commit("v2", {"b": "new code"})["new_objects"], 0)
        self.assertEqual(self.store.checkout("v2"), {"b": "new code"})
        self.assertEqual({p.name for p in self.root.iterdir()}, {"history.json", "objects.jsonl", ".writer.lock"})

    def test_competing_writer_and_deduplication(self):
        with exclusive_writer(self.root / ".writer.lock"):
            with self.assertRaisesRegex(RuntimeError, "exclusive writer"):
                self.store.commit("v1", {"a": "code"})
        first = self.store.commit("v1", {"a": "code"})
        second = self.store.commit("v2", {"b": "code"})
        self.assertEqual((first["new_objects"], second["new_objects"]), (1, 0))

    def test_legacy_store_reads_validated_objects_and_remains_read_only(self):
        self.store.refs.mkdir()
        self.store.log_path.write_text('["v1"]', encoding="utf-8")
        (self.store.refs / "v1.json").write_text(
            json.dumps({"name": "v1", "parent": None, "docs": {"a": content_hash("code")}}), encoding="utf-8")
        self.store.objects_path.write_text(json.dumps({"h": content_hash("code"), "t": "code"}) + "\n",
                                           encoding="utf-8")
        self.assertEqual(self.store.checkout("v1"), {"a": "code"})
        with self.assertRaisesRegex(ValueError, "read-only"):
            self.store.commit("v2", {"a": "other"})
        self.assertFalse(self.store.history_path.exists())


class CacheOwnershipTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "cache.npz"
        self.identity = replace(DEFAULT_IDENTITY, dimensions=2)
        self.encode = Mock(side_effect=lambda rows: np.array([[1., 0.]] * len(rows), dtype=np.float32))

    def test_concurrent_requests_encode_shared_content_once(self):
        cache = EmbeddingCache(self.path, self.identity)
        with ThreadPoolExecutor(8) as executor:
            values = list(executor.map(lambda _: cache.get_many(["x"], self.encode)[1], range(20)))
        self.assertEqual(sum(values), 1)
        cache.save()
        self.assertEqual(len(EmbeddingCache(self.path, self.identity)), 1)

    def test_stale_writer_cannot_overwrite_new_generation(self):
        first, stale = (EmbeddingCache(self.path, self.identity) for _ in range(2))
        first.get_many(["a"], self.encode)
        stale.get_many(["b"], self.encode)
        first.save()
        with self.assertRaisesRegex(RuntimeError, "changed on disk"):
            stale.save()
        self.assertEqual(EmbeddingCache(self.path, self.identity).get_many(["a"], self.encode)[1], 0)

    def test_object_dtype_and_invalid_archive_never_load(self):
        np.savez(self.path, metadata=self.identity.metadata(), keys=np.array(["object"], dtype=object),
                 vecs=np.array([[1., 0.]], dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "Cannot use embedding cache"):
            EmbeddingCache(self.path, self.identity)
        self.path.write_bytes(b"not an npz archive")
        with self.assertRaises(ValueError):
            EmbeddingCache(self.path, self.identity)
