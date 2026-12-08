from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import evaluate
import evaluate_versions
from src import evaluation_output
from src.data import Apps
from src.execute import VerificationInfrastructureError, VerificationOutcome


class EvaluationOutputTests(unittest.TestCase):
    def setUp(self):
        self.artifacts = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.runs = self.artifacts / "evaluation_runs"
        self.enterContext(patch.object(evaluation_output, "ARTIFACTS", self.artifacts))
        self.enterContext(patch.object(evaluation_output, "RUN_OUTPUTS", self.runs))
        self.enterContext(redirect_stdout(StringIO()))

    def test_training_cli_writes_to_policy_specific_location(self):
        historical = self.artifacts / "appsretrieval_results.json"
        historical.write_bytes(b"archived report")
        with (
            patch.object(sys, "argv", ["evaluate.py", "--mode", "training", "--policy", "similarity"]),
            patch.object(evaluate, "load_training", return_value=object()),
            patch.object(evaluate, "live_report", return_value={"status": "complete"}),
            patch.object(evaluate, "load_heldout", side_effect=AssertionError("sealed")),
        ):
            evaluate.main()
        self.assertEqual(historical.read_bytes(), b"archived report")
        new = self.runs / "appsretrieval_training_similarity.json"
        self.assertEqual(json.loads(new.read_bytes()), {"status": "complete"})

    def test_cli_rejects_protected_and_existing_output_before_evaluation(self):
        existing = self.artifacts / "existing.json"
        existing.write_bytes(b"existing report")
        new_existing = self.runs / "existing.json"
        self.runs.mkdir()
        new_existing.write_bytes(b"existing report")
        for cli, args in ((evaluate, ["--mode", "inspect"]), (evaluate_versions, [])):
            for output in (self.artifacts / "baseline_frozen.json", new_existing):
                with (
                    self.subTest(cli=cli.__name__, output=output),
                    patch.object(sys, "argv", [cli.__name__, *args, "--output", str(output)]),
                    patch.object(cli, "evaluation_encoder", side_effect=AssertionError("evaluation started")),
                    redirect_stderr(StringIO()),
                    self.assertRaises(SystemExit) as caught,
                ):
                    cli.main()
                self.assertEqual(caught.exception.code, 2)
        self.assertEqual(new_existing.read_bytes(), b"existing report")

    def test_report_created_after_path_check_is_preserved(self):
        report = self.runs / "report.json"
        self.runs.mkdir()
        report.write_bytes(b"other run")
        with self.assertRaisesRegex(SystemExit, "already exists"):
            evaluation_output.write_report(report, {"score": 1})
        self.assertEqual(report.read_bytes(), b"other run")

    def test_embedding_cache_never_seeds_from_archive(self):
        frozen = self.artifacts / "emb_cache.npz"
        frozen.write_bytes(b"archive")
        with patch("src.encoder.E5") as encoder:
            for protocol in ("a" * 64, "b" * 64):
                evaluation_output.evaluation_encoder(protocol)
                encoder.assert_called_with(cache_path=self.runs / protocol / "embeddings.npz")
        self.assertEqual(frozen.read_bytes(), b"archive")

    def test_incomplete_query_is_kept_in_denominator_without_promotion(self):
        example = "-----Example-----\nInput\nx\nOutput\n1"
        apps = Apps(["d1", "d2"], ["print(0)", "print(1)"], ["q1", "q2"], [example, "plain"],
                    {"q1": {"d2": 1}, "q2": {"d1": 1}})
        encoder = SimpleNamespace(encode_docs=lambda _: (np.array([[1.0], [.5]]), 2),
                                  encode_queries=lambda _: (np.ones((2, 1)), 2),
                                  save=lambda: None)
        with patch.object(evaluate, "evaluation_encoder", return_value=encoder):
            for fatal in (False, True):
                def runner(*args, **kwargs):
                    if fatal:
                        raise VerificationInfrastructureError("containment")
                    return [VerificationOutcome.INFRASTRUCTURE_ERROR, VerificationOutcome.PASS]
                runner.image = "sha256:" + "a" * 64
                result = evaluate.live_report(apps, "train", "k50", 1, runner)
                self.assertEqual(result["denominator"], 2)
                self.assertIsNone(result["metrics"])
                self.assertFalse(list(self.runs.glob("*/candidate_verdicts.jsonl")))
                if fatal:
                    self.assertEqual(result["verification"]["unresolved_submissions"], 2)
                    self.assertEqual(result["queries"]["q2"]["verification"]["reason"], "run_stopped")
                else:
                    self.assertEqual(result["queries"]["q1"]["top"], ["d1", "d2"])
                    self.assertEqual(result["diagnostic_all_query_metrics"]["mrr_at_10"], .75)

    def test_protocol_binds_qrels_partition_policy_and_worker_image(self):
        apps = Apps(["d"], ["body"], ["q"], ["query"], {"q": {"d": 1}})
        protocol = lambda partition, policy, image: evaluate.identity_digest(
            evaluate.protocol(apps, partition, policy, 1, image))
        initial = protocol("train", "k50", "A")
        self.assertEqual(initial, protocol("train", "k50", "A"))
        self.assertNotEqual(initial, protocol("test", "k50", "A"))
        self.assertNotEqual(initial, protocol("train", "k200", "A"))
        self.assertNotEqual(initial, protocol("train", "k50", "B"))
        apps.qrels["q"]["d"] = 2
        self.assertNotEqual(initial, protocol("train", "k50", "A"))
