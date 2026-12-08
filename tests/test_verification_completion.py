from importlib import util
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from src import execute


class CandidateExecutionTests(unittest.TestCase):
    def test_allocation_failure_does_not_abort_other_candidates(self):
        allocate = tempfile.mkdtemp
        calls = iter((True, False))

        def allocate_once(*args, **kwargs):
            if next(calls):
                raise OSError("temporary storage unavailable")
            return allocate(*args, **kwargs)

        with patch.object(tempfile, "mkdtemp", side_effect=allocate_once):
            self.assertEqual(
                execute.verify(["print(1)", "print(1)"], ("input", "1"), workers=1),
                [False, True],
            )

    def test_cleans_candidate_files_after_success_and_timeout(self):
        allocate = tempfile.mkdtemp
        write = "from pathlib import Path\nPath('nested').mkdir()\nPath('nested/state').touch()"
        with tempfile.TemporaryDirectory() as parent:
            def in_parent(suffix=None, prefix=None, dir=None):
                return allocate(suffix, prefix, parent)

            with patch.object(tempfile, "mkdtemp", side_effect=in_parent):
                flags = execute.verify(
                    [write + "\nprint(1)", write + "\nprint(1, flush=True)\nimport time\ntime.sleep(5)"],
                    ("input", "1"), timeout=0.75, workers=1,
                )
            self.assertEqual(flags, [True, False])
            self.assertEqual(list(Path(parent).iterdir()), [])

    def test_empty_stdout_requires_success(self):
        self.assertEqual(
            execute.verify(["pass", "raise SystemExit(1)", "print(0)"], ("input", ""), workers=1),
            [True, False, False],
        )

    def test_float_and_mixed_output_stay_exact(self):
        for expected, actual in [("1.00", "1.0"), ("1\nEND", "1 \nEND")]:
            with self.subTest(expected=expected):
                self.assertEqual(
                    execute.verify([f"print({actual!r})"], ("input", expected), workers=1,
                                   allow_trailing_padding=True),
                    [False],
                )


class LiveCheckpointTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "win32", "requires Windows runner fingerprint")
    def test_windows_runner_change_misses_old_checkpoint_key(self):
        from src.mteb_wrappers import LiveExecReranker, SearchEncoderWrapper

        query = {"id": ["q"], "text": ["-----Example-----\nInput\nx\nOutput\n1"]}
        read_bytes = Path.read_bytes

        def previous_source(path):
            contents = read_bytes(path)
            return contents + b"\n# previous runner" if path.name == "_windows_job.py" else contents

        with tempfile.TemporaryDirectory() as directory:
            live = LiveExecReranker(SimpleNamespace(mteb_model_meta=None),
                                    Path(directory) / "verdicts.jsonl", k=2)
            live.doc_text = {"a": "print(0)", "b": "print(1)"}
            with patch.object(SearchEncoderWrapper, "search", return_value={"q": {"a": .8, "b": .4}}):
                with (patch.object(Path, "read_bytes", previous_source),
                      patch("src.mteb_wrappers.verify", return_value=[execute.VerificationOutcome.FAIL] * 2)):
                    self.assertEqual(list(live.search(query)["q"]), ["a", "b"])
                current = live.search(query)
                self.assertEqual(list(current["q"]), ["b", "a"])
                with patch("src.mteb_wrappers.verify", side_effect=AssertionError("cache miss")):
                    self.assertEqual(live.search(query), current)
            records = [json.loads(line) for line in live.checkpoint.read_text(encoding="utf-8").splitlines() if line]
            self.assertEqual([record["passer_ids"] for record in records], [[], ["b"]])
            self.assertEqual(records[0].keys(), records[1].keys())
            self.assertNotEqual(records[0]["verification_key"], records[1]["verification_key"])

    def test_legacy_and_interrupted_records_are_ignored_and_new_results_resume(self):
        from datasets import Dataset
        import numpy as np

        from src.mteb_wrappers import LiveExecReranker

        query = Dataset.from_dict({"id": ["q"], "text": ["-----Example-----\nInput\nx\nOutput\n1"]})
        corpus = Dataset.from_dict({"id": ["wrong", "gold"], "text": ["print(1)\nraise EOFError", "print(1)"]})
        encoder = SimpleNamespace(
            mteb_model_meta=None,
            encode=lambda batches, **kwargs: np.array([[1.0]]) if len(batches.dataset) == 1 else np.array([[0.8], [0.3]]),
            similarity=lambda queries, docs: queries @ docs.T,
        )
        metadata = SimpleNamespace(get_modalities=lambda prompt: ["text"])
        options = dict(task_metadata=metadata, hf_split="train", hf_subset="default", encode_kwargs={})
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "verdicts.jsonl"
            checkpoint.write_bytes(b'{"qid":"q","passer_ids":["wrong"]}\n{\xff')
            live = LiveExecReranker(encoder, checkpoint, k=2)
            live.index(corpus, **options)
            cold = live.search(query, top_k=2, **options)
            self.assertGreater(cold["q"]["gold"], cold["q"]["wrong"])
            with patch("src.mteb_wrappers.verify", side_effect=AssertionError("cache miss")):
                live.index(corpus, **options)
                self.assertEqual(live.search(query, top_k=2, **options), cold)
            self.assertEqual(json.loads(checkpoint.read_bytes().splitlines()[-1])["passer_ids"], ["gold"])

    def test_resume_keys_cover_source_examples_timeout_policy_and_top_k(self):
        from src.mteb_wrappers import LiveExecReranker, SearchEncoderWrapper

        sample = "-----Example-----\nInput\nx\nOutput\n1"
        query = {"id": ["q"], "text": [sample]}
        hits = {"a": 0.8, "b": 0.3}
        with tempfile.TemporaryDirectory() as directory:
            live = LiveExecReranker(SimpleNamespace(mteb_model_meta=None), Path(directory) / "verdicts.jsonl")
            live.checkpoint = Path(directory) / "verdicts.jsonl"
            live.k, live.timeout = 2, 1
            live.doc_text = {"a": "print(0)", "b": "print(1)"}
            with (
                patch.object(SearchEncoderWrapper, "search", side_effect=lambda *a, **kw: {"q": hits.copy()}),
                patch("src.mteb_wrappers.verify", wraps=execute.verify) as verify,
            ):
                live.search(query)
                live.search(query)
                self.assertEqual(verify.call_count, 1)
                live.doc_text["a"] = "print(1)"
                live.search(query)
                query["text"] = [sample.replace("\nx\n", "\ny\n")]
                live.search(query)
                query["text"] = [query["text"][0][:-1] + "2"]
                live.search(query)
                live.timeout = 2
                live.search(query)
                query["text"] = ["-----Output-----\nPrint space-separated integers.\n" + query["text"][0]]
                live.search(query)
                live.k = 1
                live.search(query)
                self.assertEqual(verify.call_count, 7)


class HistoryCacheTests(unittest.TestCase):
    def test_nul_does_not_merge_different_examples_across_versions(self):
        from src.evolution import Entry, History

        history = History.__new__(History)
        source = "print('c' if input() == 'a\\x00b' else 'x')"
        history.entries = [Entry("d", source, ["v1"]), Entry("d", source, ["v2"])]
        history._verdicts = {}
        earlier = ("a\x00b", "c")
        later = ("a", "b\x00c")
        self.assertEqual(history.verify([0], earlier), {0: True})
        with patch("src.evolution.verify", side_effect=AssertionError("cache miss")):
            self.assertEqual(history.verify([1], earlier), {1: True})
        self.assertEqual(history.verify([1], later), {1: False})
        history.entries[1].text = "print('b\\x00c')"
        self.assertEqual(history.verify([1], later), {1: True})


class DemoVerificationTests(unittest.TestCase):
    def test_query_source_and_policy_are_used_without_loading_demo_dataset(self):
        import numpy as np

        from src.data import Corpus

        path = Path(__file__).resolve().parents[1] / "demo.py"
        spec = util.spec_from_file_location("demo_fixture", path)
        demo = util.module_from_spec(spec)
        model = SimpleNamespace(device="cpu", encode_query=lambda _: np.ones(1),
                                encode_docs=lambda _: (np.array([[.8], [.3]]), 0))
        with (patch("src.encoder.E5", return_value=model),
              patch("src.data.load_corpus", return_value=Corpus(["d0", "d1"],
                    ["print('1 \\n2')", "print('1\\n2')"])),
              patch("src.versions.VersionStore.exists", return_value=False),
              patch.dict("os.environ", {"CTRLFIND_WORKER_IMAGE": ""})):
            spec.loader.exec_module(demo)
        self.assertIn("requires a configured offline worker", demo.search("query", "Original", 50, True)[0])
        for bad in ((4, "Original", 50, False), ("x" * 65537, "Original", 50, False),
                    ("x", "../outside", 50, False), ("x", "Original", 1.5, False),
                    ("x", "Original", 101, False), ("x", "Original", 50, "yes")):
            with self.subTest(bad_type=type(bad[0]), depth=bad[2]):
                self.assertEqual(demo.search(*bad)[1], "")
        with demo._REQUEST_LOCK:
            self.assertIn("already running", demo.search("query", "Original", 50, False)[0])
        with patch.object(demo, "QUERY_CACHE_SIZE", 2):
            demo._QUERIES.clear()
            for query in ("first", "second", "first", "third"):
                demo.search(query, "Original", 50, False)
            self.assertEqual(list(demo._QUERIES), [demo._digest("first"), demo._digest("third")])
        with (patch.object(demo, "HIST", True), patch.object(demo, "POOL_IDS", ["<id>", "d1"]),
              patch.object(demo, "POOL_VERS", [["<scope>"], ["v1"]]),
              patch.object(demo, "POOL_TEXT", ["print('<script>')", ""])):
            card = demo._card(1, 0, .7, "skipped", None)
            self.assertIn("&lt;id&gt; in &lt;scope&gt;", card)
            self.assertNotIn("<script>", card)
        demo._WORKER = Mock(side_effect=execute.verify)
        demo._WORKER.image = "synthetic"
        demo._card = lambda rank, i, score, verdict, was: f"{i}:{verdict} "
        run = demo.search
        query = "-----Example-----\nInput\nx\nOutput\n1\n2"
        self.assertEqual(run(query, "Original", 2, True)[1], "1:passed 0:failed ")
        scoped = "-----Output-----\nPrint space-separated integers.\n" + query
        self.assertEqual(run(scoped, "Original", 2, True)[1], "0:passed 1:passed ")
        demo.POOL_TEXT[0] += "\nraise EOFError"
        self.assertEqual(run(scoped, "Original", 2, True)[1], "1:passed 0:failed ")
        with patch.object(demo, "_WORKER", Mock(image="synthetic", side_effect=AssertionError("cache miss"))):
            stats, cards = run(scoped, "Original", 2, True)
        self.assertIn("2 reused", stats)
        self.assertEqual(cards, "1:passed 0:failed ")
        demo.POOL_TEXT[0] += "\n# Force a new verification cache key"
        failed = execute.VerificationOutcome.INFRASTRUCTURE_ERROR
        with patch.object(demo, "_WORKER", Mock(image="synthetic", return_value=[failed])) as worker:
            for _ in range(2):
                stats, cards = run(scoped, "Original", 2, True)
                self.assertIn("Execution could not verify 1 candidate", stats)
                self.assertEqual(cards, "1:passed 0:unavailable ")
            self.assertEqual(worker.call_count, 2)
