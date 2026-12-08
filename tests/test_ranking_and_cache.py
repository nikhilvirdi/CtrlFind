from dataclasses import replace
from math import log2
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

import evaluate_versions
from src.cache import DEFAULT_IDENTITY, EmbeddingCache, text_key
from src.data import Apps
from src.encoder import E5
from src.evolution import History
from src.ranking import passers_first, retrieval_metrics, similarity_order
from src.versions import VersionStore


class RankingTests(TestCase):
    def test_ties_at_both_cutoffs_and_stable_promotion(self):
        ids = [f"d{i:03}" for i in range(205)]
        ranked = similarity_order({did: .8 for did in reversed(ids)})
        self.assertEqual(ranked, ids)
        for k in (50, 200):
            self.assertEqual(ranked[k - 1:k + 1], ids[k - 1:k + 1])
        self.assertEqual(passers_first(ranked, {"d199", "d049"})[:3], ["d049", "d199", "d000"])
        self.assertEqual(passers_first(ranked, set()), ids)

    def test_graded_ideal_and_recall_include_unretrieved_relevance(self):
        result = retrieval_metrics(["noise", "c", "b"], {"a": 3, "b": 2, "c": 1}, (2, 3))
        self.assertAlmostEqual(result["ndcg_at_2"], (1 / log2(3)) / (3 + 2 / log2(3)))
        self.assertAlmostEqual(result["ndcg_at_3"], (1 / log2(3) + 1) / (3 + 2 / log2(3) + .5))
        self.assertEqual(result["mrr_at_2"], .5)
        self.assertEqual(result["recall_at_2"], 1 / 3)
        self.assertEqual(result["recall_at_3"], 2 / 3)

    def test_version_scope_and_deduplicated_entry_relevance(self):
        with TemporaryDirectory() as directory:
            store = VersionStore(Path(directory))
            store.commit("v1", {"b": "same", "a": "same"})
            store.commit("v2", {"a": "same", "c": "new"})
            encoder = Mock()
            encoder.encode_docs.return_value = (np.ones((3, 1)), 0)
            history = History(store, encoder)
            all_rows, _ = history.search(np.ones(1), None, 10)
            scoped, _ = history.search(np.ones(1), "v2", 10)
            self.assertEqual([history.entries[i].doc_id for i in all_rows], ["a", "b", "c"])
            self.assertEqual([history.entries[i].doc_id for i in scoped], ["a", "c"])
            qrels = history.judgments({"a": 1, "b": 2, "c": 2}, "v2")
            self.assertEqual(qrels, {scoped[0]: 1, scoped[1]: 2})
            self.assertEqual(retrieval_metrics(scoped[:1], qrels)["recall_at_10"], .5)

    def test_version_report_uses_scope_specific_ideal_and_all_eligible_bodies(self):
        with TemporaryDirectory() as directory:
            store = VersionStore(Path(directory))
            store.commit("v1", {"a": "body a", "b": "body b"})
            store.commit("v2", {"a": "buggy a", "b": "body b"})
            encoder = Mock()
            encoder.encode_docs.return_value = (np.array([[1.0], [0.5], [0.9]]), 0)
            encoder.encode_queries.return_value = (np.ones((1, 1)), 0)
            apps = Apps(["a", "b"], ["body a", "body b"], ["q"], ["query"],
                        {"q": {"a": 2, "b": 1}})
            bugs = {"v1": {}, "v2": {"a": True}}
            with patch.object(evaluate_versions, "evaluation_encoder", return_value=encoder):
                report = evaluate_versions.evaluate(store, apps, bugs, None, 1)
            self.assertEqual(report["denominators"], {"scope": 1, "cross_version": 1})
            self.assertEqual(report["scope_metrics"]["v1"]["ndcg_at_10"], 1)
            self.assertEqual(report["cross_version_metrics"]["similarity"]["recall_at_10"], .5)
            self.assertEqual(report["cross_version"]["q"]["verification"]["status"], "skipped")


class CacheIdentityTests(TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "test.npz"
        self.identity = replace(DEFAULT_IDENTITY, dimensions=2)
        self.encode = Mock(side_effect=lambda docs: np.array([[1, 0]] * len(docs), dtype=np.float32))

    def test_cache_reuses_unchanged_and_duplicate_content(self):
        cache = EmbeddingCache(self.path, self.identity)
        self.assertEqual(cache.get_many(["a", "b", "a"], self.encode)[1], 2)
        cache.save()
        cache = EmbeddingCache(self.path, self.identity)
        self.assertEqual(cache.get_many(["b", "c", "a"], self.encode)[1], 1)
        self.encode.assert_called_with(["c"])
        self.assertEqual(cache.get_many([], self.encode)[0].shape, (0, 2))

    def test_incompatible_identities_are_rejected(self):
        cache = EmbeddingCache(self.path, self.identity)
        cache.get_many(["q"], self.encode)
        cache.save()
        for changes in ({"max_length": 256}, {"dimensions": 3}, {"model_revision": "a" * 40},
                        {"tokenizer_revision": "b" * 40}, {"query_prefix": "other: "},
                        {"normalize": False}, {"inference": "different"}, {"pooling": "cls"}):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "embedding identity"):
                EmbeddingCache(self.path, replace(self.identity, **changes))

    def test_malformed_metadata_keys_dimensions_and_dtype_are_rejected(self):
        key = text_key(self.identity.fingerprint, "q")
        for metadata, keys, vectors in (
            ("{}", [key], np.ones((1, 2), np.float32)),
            (self.identity.metadata(), [key], np.ones((1, 3), np.float32)),
            (self.identity.metadata(), [key], np.ones((1, 2), np.float64)),
            (self.identity.metadata(), [key], np.array([[np.nan, 0]], dtype=np.float32)),
            (self.identity.metadata(), [key, key], np.ones((2, 2), np.float32)),
        ):
            np.savez(self.path, metadata=metadata, keys=keys, vecs=vectors)
            with self.assertRaises(ValueError):
                EmbeddingCache(self.path, self.identity)
        np.savez(self.path, keys=[key], vecs=np.ones((1, 2), np.float32))
        with self.assertRaisesRegex(ValueError, "cache fields"):
            EmbeddingCache(self.path, self.identity)

    def test_encoder_rejects_non_cpu_device_before_loading(self):
        with self.assertRaisesRegex(ValueError, "CPU"):
            E5(device="cuda")
