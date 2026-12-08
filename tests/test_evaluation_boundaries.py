from contextlib import redirect_stderr, redirect_stdout
from importlib import util
from io import StringIO
import json
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

import evaluate
import index
from src import data, execute
from src.evaluation_archive import _checked
from src.evaluation_runner import OfflineVerifier


class DataBoundaryTests(TestCase):
    def fake_shard(self, filename, columns, *, partition=None):
        if filename == data._CORPUS:
            self.assertIn(partition, (None, "train"))
            return [{"_id": "d2", "text": "print(2)", "title": ""},
                    {"_id": "d1", "text": "print(1)", "title": "Example"}]
        if filename == data._QUERIES and partition == "train":
            return [{"_id": "q1", "text": "Synthetic training"}]
        if filename == "data/train-00000-of-00001.parquet":
            return [{"query-id": "q1", "corpus-id": "d1", "score": 2},
                    {"query-id": "q1", "corpus-id": "d2", "score": 1}]
        raise AssertionError("Sealed data access")

    def test_index_demo_startup_and_search_only_read_corpus(self):
        fake = SimpleNamespace(device="cpu", encode_docs=Mock(return_value=(np.ones((2, 1)), 0)),
                               encode_queries=Mock(return_value=(np.ones((1, 1)), 0)), save=Mock())
        path = Path(__file__).resolve().parents[1] / "demo.py"
        spec = util.spec_from_file_location("synthetic_demo", path)
        demo = util.module_from_spec(spec)
        with (
            patch.object(data, "_read_shard", side_effect=self.fake_shard) as reads,
            patch("src.encoder.E5", return_value=fake),
            patch.object(index, "E5", return_value=fake),
            patch("src.versions.VersionStore.exists", return_value=False) as exists,
            patch("sys.argv", ["index.py"]),
            redirect_stdout(StringIO()),
        ):
            index.main()
            spec.loader.exec_module(demo)
            _, cards = demo.search(demo.load_example(0), "Original", 50, False)
        self.assertEqual([call.args[0] for call in reads.call_args_list], [data._CORPUS] * 2)
        self.assertNotEqual(exists.call_args, None)
        self.assertIn("d1", cards)
        self.assertLess(cards.index("d1"), cards.index("d2"))
        self.assertNotIn("Known answer", cards)
        fake.encode_docs.assert_called_with(["Example print(1)", "print(2)"])

    def test_training_requires_explicit_filter_and_supports_multiple_grades(self):
        with patch.object(data, "_read_shard", side_effect=self.fake_shard) as reads:
            apps = data.load_training(training_corpus_only=True)
            with self.assertRaises(PermissionError):
                data.load_heldout()
        self.assertEqual(apps.qrels, {"q1": {"d1": 2, "d2": 1}})
        self.assertEqual([x.kwargs.get("partition") for x in reads.call_args_list], ["train", "train", None])

    def test_source_pushes_filter_and_projection_to_parquet(self):
        with (
            patch("huggingface_hub.hf_hub_download", return_value="synthetic") as download,
            patch("pyarrow.parquet.read_table") as reader,
        ):
            reader.return_value.to_pylist.return_value = []
            data._read_shard(data._QUERIES, ["_id", "text"], partition="train")
        reader.assert_called_once_with("synthetic", columns=["_id", "text"], filters=[("partition", "=", "train")])
        self.assertEqual(download.call_args.kwargs["revision"], data.DATASET_REVISION)

    def test_heldout_cli_guard_precedes_data_and_model_access(self):
        for extra in ([], ["--authorize", "wrong"]):
            with (
                patch("sys.argv", ["evaluate.py", "--mode", "heldout", *extra]),
                patch.object(evaluate, "load_heldout", side_effect=AssertionError("sealed")),
                patch.object(evaluate, "evaluation_encoder", side_effect=AssertionError("encoder")),
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit) as stopped,
            ):
                evaluate.main()
            self.assertEqual(stopped.exception.code, 2)


class OfflineEvaluationTests(TestCase):
    def test_inspection_and_replay_do_not_load_data_or_execute(self):
        with (
            patch.object(evaluate, "load_training", side_effect=AssertionError("data")),
            patch.object(evaluate, "load_heldout", side_effect=AssertionError("sealed")),
            patch.object(evaluate, "evaluation_encoder", side_effect=AssertionError("inference")),
            patch("src.execute.capture_batch", side_effect=AssertionError("execution")),
            patch("mteb.evaluate", side_effect=AssertionError("evaluation")),
            patch.object(evaluate, "historical_scores", return_value={"ndcg_at_10": .19956, "mrr_at_10": .1905}) as inspect,
            patch.object(evaluate, "replay_training_archive", return_value={"queries": 477}) as replay,
            redirect_stdout(StringIO()),
        ):
            with patch("sys.argv", ["evaluate.py", "--mode", "cached"]):
                evaluate.main()
            with patch("sys.argv", ["evaluate.py", "--mode", "replay", "--replicate", "2"]):
                evaluate.main()
        inspect.assert_called_once_with()
        replay.assert_called_once_with(2)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            _checked(Path(__file__), "0" * 64)

    def test_worker_request_contains_no_expected_output_or_relevance(self):
        worker = OfflineVerifier("sha256:" + "a" * 64)
        secret = "controller-only-sentinel"
        with patch("subprocess.run", return_value=SimpleNamespace(
                stdout=json.dumps([{"stdout": secret}, {"status": "TIMEOUT"}]).encode())) as run:
            result = worker(["first", "second"], ("stdin", secret), 1, workers=1,
                            allow_trailing_padding=False, detailed=True)
        self.assertEqual(result, [execute.VerificationOutcome.PASS, execute.VerificationOutcome.TIMEOUT])
        payload = json.loads(run.call_args.kwargs["input"])
        self.assertEqual(set(payload), {"codes", "stdin", "timeout", "workers", "modules"})
        self.assertNotIn(secret, json.dumps(payload))
        self.assertNotIn("--mount", run.call_args.args[0])
        with patch("subprocess.run", return_value=SimpleNamespace(stdout=b'[{"status":"PASS"}]')):
            with self.assertRaises(execute.VerificationInfrastructureError):
                worker(["code"], ("stdin", secret), 1, workers=1,
                       allow_trailing_padding=False, detailed=True)
