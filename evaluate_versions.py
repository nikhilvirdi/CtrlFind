"""Evaluate version-scoped and cross-version retrieval with training judgments."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluate import file_digest, identity_digest, protocol
from src.config import ADAPT_LIMIT, DEFAULT_K, TRAINING_VERSIONS_DIR
from src.data import load_training, validate_training_version_store
from src.evaluation_output import bind_run, evaluation_encoder, evaluation_run, evaluation_workspace, publish_run
from src.evaluation_runner import OfflineVerifier
from src.evolution import History, rank_newest
from src.mteb_wrappers import VerificationSession, FatalVerificationError, verification_report
from src.ranking import mean_metrics, retrieval_metrics
from src.versions import VersionStore


def evaluate(store: VersionStore, apps, bugs, limit: int | None, k: int, runner=None, *,
             workspace: Path | None = None) -> dict:
    policy = "similarity" if runner is None else "k200" if k == ADAPT_LIMIT else "k50"
    manifest = protocol(apps, "train", policy, 12, runner.image if runner else None)
    snapshot = store.snapshots()
    versions, objects = snapshot
    manifest["versions_sha256"] = identity_digest(list(versions.items()))
    used = {oid for docs in versions.values() for oid in docs.values()}
    manifest["version_objects_sha256"] = identity_digest({oid: objects[oid] for oid in used})
    manifest["version_eligibility_sha256"] = identity_digest(bugs)
    manifest["cross_version_query_limit"] = limit
    manifest["version_sources"] = {name: file_digest(Path(__file__).resolve().parent / name)
                                   for name in ("evaluate_versions.py", "src/evolution.py", "src/versions.py")}
    run_id = identity_digest(manifest)
    if workspace is not None:
        bind_run(workspace, run_id, manifest)
    encoder = evaluation_encoder(run_id, workspace=workspace)
    history = History(store, encoder, snapshot=snapshot)
    vectors, _ = encoder.encode_queries(apps.query_texts)
    encoder.save()
    report = {"kind": "training_version_evaluation", "protocol_id": run_id,
              "protocol": manifest, "scope": {}, "cross_version": {}, "status": "complete"}
    for name in history.names:
        report["scope"][name] = {}
        for qid, vector in zip(apps.query_ids, vectors, strict=True):
            ranked, _ = history.search(vector, name, 200)
            report["scope"][name][qid] = retrieval_metrics(ranked, history.judgments(apps.qrels[qid], name))
    # A source body shared by two versions has a single judgment.
    excluded = {i for i, entry in enumerate(history.entries)
                if any(bugs[name].get(entry.doc_id, False) for name in entry.versions)}
    keys = {i: json.dumps(key, ensure_ascii=False, separators=(",", ":"))
            for i, key in history.tie_keys.items()}
    reverse = {key: i for i, key in keys.items()}
    tie_keys = {keys[i]: key for i, key in history.tie_keys.items()}
    session = None
    if runner is not None:
        checkpoint = (workspace or evaluation_workspace(run_id)) / "candidate_verdicts.jsonl"
        if checkpoint.is_symlink():
            raise ValueError("A verification checkpoint cannot be a symlink")
        docs = {keys[i]: entry.text for i, entry in enumerate(history.entries)}
        session = VerificationSession(checkpoint, docs, protocol_id=run_id, k=k, workers=12,
                                      verifier=runner)
    selected = slice(limit)
    stopped = False
    for qid, statement, vector in zip(apps.query_ids[selected], apps.query_texts[selected],
                                       vectors[selected], strict=True):
        ordered, scores = history.search(vector, None, len(history.entries))
        judgments = history.judgments(apps.qrels[qid], excluded=excluded)
        newest = rank_newest(ordered[:k], scores, history)
        row = {"similarity": retrieval_metrics(ordered[:k], judgments, (10,)),
               "newest": retrieval_metrics(newest, judgments, (10,))}
        if stopped:
            row["verification"] = verification_report("skipped", "run_stopped")
        elif session is not None:
            try:
                ranked, audit = session.rerank(qid, statement, {keys[i]: scores[i] for i in ordered},
                                               tie_keys=tie_keys)
            except FatalVerificationError as exc:
                row["verification"] = exc.audit
                report["status"], stopped = "fatal", True
            else:
                row["verification"] = audit
                row["verified"] = retrieval_metrics([reverse[key] for key in ranked[:k]], judgments, (10,))
                if audit["status"] == "incomplete":
                    report["status"] = "incomplete"
        else:
            row["verification"] = verification_report("skipped", "similarity_only")
        report["cross_version"][qid] = row
    cross = list(report["cross_version"].values())
    report["denominators"] = {"scope": len(apps.query_ids), "cross_version": len(cross)}
    report["scope_metrics"] = {name: mean_metrics(list(rows.values())) for name, rows in report["scope"].items()}
    report["cross_version_metrics"] = {
        arm: mean_metrics([row[arm] for row in cross]) for arm in ("similarity", "newest")
    }
    if runner is not None:
        successful = report["status"] == "complete"
        report["cross_version_metrics"]["verified"] = (
            mean_metrics([row["verified"] for row in cross]) if successful else None
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, help="Limit cross-version evaluation to the first N training queries")
    parser.add_argument("--k", type=int, choices=(DEFAULT_K, ADAPT_LIMIT), default=DEFAULT_K)
    parser.add_argument("--worker-image", help="Enable verification with this local offline Linux image ID")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.n is not None and args.n <= 0:
        parser.error("--n must be positive")
    root = TRAINING_VERSIONS_DIR
    try:
        with evaluation_run(args.run_dir, resume=args.resume) as workspace:
            validate_training_version_store(root)
            runner = OfflineVerifier(args.worker_image) if args.worker_image else None
            bugs = json.loads((root / "bugs.json").read_text(encoding="utf-8"))
            report = evaluate(VersionStore(root), load_training(training_corpus_only=True),
                              bugs, args.n, args.k, runner, workspace=workspace)
            print(f"Wrote {publish_run(workspace, report)}")
    except (ValueError, FileExistsError, RuntimeError) as exc:
        parser.error(str(exc))
    if report["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
