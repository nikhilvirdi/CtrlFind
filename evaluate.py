"""Inspect historical evidence, replay training archives, or run a partitioned evaluation."""
from __future__ import annotations

import argparse
from collections import Counter
from importlib.metadata import distributions
from pathlib import Path
import locale
import os
import platform
import sys

from src.config import ADAPT_LIMIT, DATASET, DEFAULT_K, EXEC_TIMEOUT
from src.data import Apps, DATASET_REVISION, load_heldout, load_training
from src.encoder import encoder_identity
from src.evaluation_archive import historical_scores, replay_training_archive
from src.evaluation_runner import WORKER_LIMITS, candidate_limits
from src.evaluation_output import (bind_run, evaluation_encoder, evaluation_run, evaluation_workspace,
                                   publish_run, report_path, write_report)
from src.ranking import METRIC_VERSION, RANKING_VERSION, mean_metrics, retrieval_metrics, similarity_order


AUTHORIZATION = f"{DATASET}@{DATASET_REVISION}:test"
POLICIES = ("similarity", "k50", "k200", "adapt")


def protocol(apps: Apps, partition: str, policy: str, workers: int, image: str | None) -> dict:
    root = Path(__file__).resolve().parent
    sources = ["evaluate.py", "src/data.py", "src/cache.py", "src/encoder.py", "src/config.py",
               "src/ranking.py", "src/evaluation_output.py"]
    if policy != "similarity":
        sources += ["src/mteb_wrappers.py", "src/execute.py", "src/evaluation_runner.py", "src/bounded_io.py"]
    return {
        "schema": 2, "dataset": DATASET, "dataset_revision": DATASET_REVISION, "partition": partition,
        "corpus_sha256": identity_digest(list(zip(apps.doc_ids, apps.doc_texts, apps.retrieval_texts, strict=True))),
        "queries_sha256": identity_digest(list(zip(apps.query_ids, apps.query_texts, strict=True))),
        "qrels_sha256": identity_digest(apps.qrels),
        "encoder": encoder_identity().metadata(), "verification": policy,
        "depth": {"similarity": 0, "k50": DEFAULT_K, "k200": ADAPT_LIMIT,
                  "adapt": [DEFAULT_K, ADAPT_LIMIT]}[policy],
        "timeout_seconds": EXEC_TIMEOUT if image else None, "workers": workers if image else None,
        "worker_image": image, "ranking": RANKING_VERSION, "metrics": METRIC_VERSION,
        "worker_limits": WORKER_LIMITS if image else None,
        "candidate_limits": candidate_limits(workers) if image else None,
        "cutoffs": [10, 50, 100, 200],
        "evidence": "first-supported-dashed-stdin-stdout-example",
        "comparison": "exit-zero-stripped-stdout-scoped-integer-line-padding",
        "incomplete_policy": "similarity-fallback-withhold-official-aggregate",
        "checkpoint_policy": "retry-timeouts-resume-complete-pass-fail-only",
        "embedding_cache_policy": "validated-protocol-local-no-historical-seed",
        "runtime": {"python": sys.version, "platform": platform.platform(), "machine": platform.machine(),
                    "cpu_threads": os.cpu_count(), "locale_encoding": locale.getpreferredencoding(False),
                    "utf8_mode": sys.flags.utf8_mode,
                    "inference_environment": {name: os.environ.get(name) for name in
                                              ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
                    "dependencies": sorted((dist.metadata["Name"], dist.version)
                                           for dist in distributions() if dist.metadata["Name"]),
                    "dependency_lock_sha256": file_digest(root / "uv.lock") if (root / "uv.lock").is_file() else None},
        "source_sha256": {name: file_digest(root / name) for name in sources},
    }


def file_digest(path: Path) -> str:
    from hashlib import file_digest as digest

    with path.open("rb") as handle:
        return digest(handle, "sha256").hexdigest()


def identity_digest(value: object) -> str:
    import hashlib
    import json

    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("ascii")).hexdigest()


def live_report(apps: Apps, partition: str, policy: str, workers: int, runner=None, *,
                workspace: Path | None = None) -> dict:
    manifest = protocol(apps, partition, policy, workers, runner.image if runner else None)
    run_id = identity_digest(manifest)
    if workspace is not None:
        bind_run(workspace, run_id, manifest)
    encoder = evaluation_encoder(run_id, workspace=workspace)
    docs, doc_misses = encoder.encode_docs(apps.retrieval_texts)
    queries, query_misses = encoder.encode_queries(apps.query_texts)
    encoder.save()
    session = None
    if policy != "similarity":
        from src.mteb_wrappers import VerificationSession

        checkpoint = (workspace or evaluation_workspace(run_id)) / "candidate_verdicts.jsonl"
        if checkpoint.is_symlink():
            raise ValueError("A verification checkpoint cannot be a symlink")
        session = VerificationSession(checkpoint, dict(zip(apps.doc_ids, apps.doc_texts, strict=True)),
                                      protocol_id=run_id, workers=workers,
                                      k=ADAPT_LIMIT if policy == "k200" else DEFAULT_K,
                                      adapt=policy == "adapt", verifier=runner)
    result = {"kind": "live_evaluation", "protocol_id": run_id, "protocol": manifest,
              "denominator": len(apps.query_ids), "queries": {},
              "encoded": {"documents": doc_misses, "queries": query_misses}}
    from src.mteb_wrappers import FatalVerificationError, verification_report

    fatal = False
    for qid, statement, vector in zip(apps.query_ids, apps.query_texts, queries, strict=True):
        if fatal:
            order, audit = [], verification_report("skipped", "run_stopped")
        else:
            hits = dict(zip(apps.doc_ids, map(float, docs @ vector), strict=True))
            if session is None:
                order, audit = similarity_order(hits), verification_report("skipped", "similarity_only")
            else:
                try:
                    order, audit = session.rerank(qid, statement, hits)
                except FatalVerificationError as exc:
                    order, audit, fatal = [], exc.audit, True
        result["queries"][qid] = {"verification": audit, "top": order[:200],
                                  "metrics": retrieval_metrics(order, apps.qrels[qid]) if order else None}
    reports = list(result["queries"].values())
    audits = [row["verification"] for row in reports]
    attempted, reused = Counter(), Counter()
    for audit in audits:
        (reused if audit["reused"] else attempted).update(audit["counts"])
    result["verification"] = {
        "query_statuses": dict(Counter(audit["status"] for audit in audits)),
        "attempted": sum(audit["attempted"] for audit in audits),
        "reused": sum(audit["reused"] for audit in audits),
        "attempted_outcomes": dict(attempted), "reused_outcomes": dict(reused),
        "unresolved_submissions": sum(len(audit.get("unresolved_batch_ids", [])) for audit in audits),
    }
    result["status"] = "fatal" if fatal else "incomplete" if any(
        audit["status"] == "incomplete" for audit in audits) else "complete"
    if not fatal:
        metrics = [row["metrics"] for row in reports]
        aggregate = mean_metrics(metrics)
        result["diagnostic_all_query_metrics"] = aggregate if result["status"] == "incomplete" else None
        result["metrics"] = aggregate if result["status"] == "complete" else None
    else:
        result["metrics"] = None
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("inspect", "cached", "replay", "training", "heldout"), required=True)
    parser.add_argument("--policy", choices=POLICIES)
    parser.add_argument("--authorize", help="Exact dataset, revision, and partition for held-out evaluation")
    parser.add_argument("--replicate", type=int, choices=(1, 2))
    parser.add_argument("--worker-image", help="Local offline Linux worker image ID")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--run-dir", type=Path, help="Explicit directory for live reports and caches")
    parser.add_argument("--resume", action="store_true", help="Resume an incomplete run with the same protocol")
    parser.add_argument("--archive-root", type=Path, help="Root containing the private archived artifacts")
    args = parser.parse_args()
    live = args.mode in ("training", "heldout")
    if not live and any(option is not None for option in
                        (args.policy, args.authorize, args.worker_image, args.workers)):
        parser.error("Live evaluation options require --mode training or heldout")
    if args.mode == "heldout" and args.authorize != AUTHORIZATION:
        parser.error(f"Held-out evaluation requires --authorize {AUTHORIZATION}")
    if args.mode != "heldout" and args.authorize is not None:
        parser.error("--authorize is only accepted with --mode heldout")
    if live and (args.run_dir is None or args.output or args.archive_root):
        parser.error("Live evaluation requires --run-dir and uses its own result path")
    if not live and (args.run_dir or args.resume):
        parser.error("--run-dir and --resume require a live evaluation")
    if (args.mode == "replay") != (args.replicate is not None):
        parser.error("Archive replay requires --mode replay --replicate 1 or 2")
    policy = args.policy or "k50"
    if live and (policy != "similarity") != (args.worker_image is not None):
        parser.error("Verification policies require --worker-image. Similarity-only does not use it.")
    workers = args.workers if args.workers is not None else 12
    if not 1 <= workers <= 12 or (args.workers is not None and policy == "similarity"):
        parser.error("Use 1 to 12 verification workers")
    filename = f"appsretrieval_{args.mode}_{policy}.json" if live else f"appsretrieval_{args.mode}.json"
    output = report_path(parser, args.output, filename) if args.output else None
    if live:
        from src.evaluation_runner import OfflineVerifier

        try:
            runner = OfflineVerifier(args.worker_image) if args.worker_image else None
            with evaluation_run(args.run_dir, resume=args.resume) as workspace:
                apps = load_training() if args.mode == "training" else load_heldout(authorized=True)
                report = live_report(apps, "train" if args.mode == "training" else "test", policy, workers,
                                     runner, workspace=workspace)
                print(f"Wrote {publish_run(workspace, report)}")
        except (ValueError, FileExistsError, RuntimeError) as exc:
            parser.error(str(exc))
    elif args.mode == "replay":
        report = (replay_training_archive(args.replicate, root=args.archive_root) if args.archive_root
                  else replay_training_archive(args.replicate))
    else:
        report = historical_scores(root=args.archive_root) if args.archive_root else historical_scores()
    if output:
        write_report(output, report)
        print(f"Wrote {output}")
    elif args.mode == "replay":
        print(f"Replayed {report['queries']} archived training queries for replicate {args.replicate}")
    elif not live:
        print(f"Historical NDCG@10 {report['ndcg_at_10'] * 100:.2f}   "
              f"MRR@10 {report['mrr_at_10'] * 100:.2f}")
    if report.get("status") in ("incomplete", "fatal"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
