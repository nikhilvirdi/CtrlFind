"""Inspect immutable historical scores or replay the archived training verdicts."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

from .config import ARTIFACTS
from .ranking import passers_first, retrieval_metrics


FROZEN_SHA256 = "7d789a3659772ff383f00ba266a7526cb9d97aa246d4ddb289709635d973663d"
REPLAY_RECEIPT_SHA256 = "d2a4063026a7d4c73ab1710218d7ea5de772883048e8a8d3debadbc1fd5a49f3"


def _checked(path: Path, digest: str) -> bytes:
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"Archived SHA-256 mismatch: {path.name}")
    return content


def historical_scores(*, root: Path | None = None) -> dict:
    root = ARTIFACTS if root is None else root
    frozen = json.loads(_checked(root / "baseline_frozen.json", FROZEN_SHA256))
    scores, = frozen["scores"]["test"]
    return {
        "kind": "historical_score_inspection", "receipt_sha256": FROZEN_SHA256,
        "dataset_revision": frozen["dataset_revision"], "mteb": frozen["mteb_version"],
        "ndcg_at_10": scores["ndcg_at_10"], "mrr_at_10": scores["mrr_at_10"],
    }


def replay_training_archive(replicate: int, *, root: Path | None = None) -> dict:
    if replicate not in (1, 2):
        raise ValueError("Choose archived replicate 1 or 2")
    root = ARTIFACTS if root is None else root
    receipt = json.loads(_checked(root / "verification_depth_v3_post_stop_audit.json",
                                  REPLAY_RECEIPT_SHA256))
    folder = root / "verification_depth_v3_run"
    digests = receipt["archived_artifact_sha256"]
    names = ["plan.json", f"cold{replicate}.jsonl.gz", f"rankings{replicate}.json.gz"]
    plan, verdicts, ranks = [_checked(folder / name, digests[name]) for name in names]
    plan, ranks = json.loads(plan), json.loads(gzip.decompress(ranks))
    rows = plan["rows"]
    outputs = {}
    if set(rows) != set(ranks):
        raise ValueError("Archived rankings do not cover the registered population")
    for (qid, row), line in zip(rows.items(), gzip.decompress(verdicts).splitlines(), strict=True):
        batch = json.loads(line)
        ordered = row["top"]
        records = batch["records"]
        if qid != batch["qid"] or [r["id"] for r in records] != (ordered if row["example"] else []):
            raise ValueError(f"Archived verdict ordering mismatch for {qid}")
        arms = {}
        for policy, depth in (("K50", 50), ("K100", 100), ("K200", 200), ("ADAPT", 50)):
            used = records[:depth]
            if policy == "ADAPT" and not any(r["passed"] for r in used):
                used = records
            passing = [r["id"] for r in used if r["passed"]]
            reordered = passers_first(ordered, set(passing))
            saved = ranks[qid][policy]
            if (reordered, passing, len(used)) != (saved["top200"], saved["passes"], saved["attempts"]):
                raise ValueError(f"Archived rank or verdict mismatch for {qid} {policy}")
            gold = row["gold"]
            gold_rank = reordered.index(gold) + 1 if gold in reordered else row["rank"]
            if saved["rank"] != gold_rank:
                raise ValueError(f"Archived gold rank mismatch for {qid} {policy}")
            arms[policy] = retrieval_metrics(reordered, {row["gold"]: 1})
        outputs[qid] = arms
    return {
        "kind": "archived_training_verdict_replay", "replicate": replicate,
        "receipt_sha256": REPLAY_RECEIPT_SHA256, "inputs": {name: digests[name] for name in names},
        "dataset_revision": plan["dataset_revision"],
        "original_protocol_status": receipt["original_protocol_status"],
        "queries": len(outputs), "per_query_metrics": outputs,
    }
