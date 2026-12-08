"""Score fixed training orders and summarize paired candidate evidence."""

from collections import Counter
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ARMS = ("semantic", "first", "published", "independent", "oracle")


def metrics(rank):
    return [100 / math.log2(rank + 1) if rank <= 10 else 0,
            100 / rank if rank <= 10 else 0, 100 * (rank <= 10), 100 * (rank <= 50)]


def project(meta, measured, known_incorrect, valid_on_panel):
    first = measured["first"]
    hits = meta["top200"]
    passes = [did for did, record in (first["records"] if first else {}).items() if record["status"] == "PASS"]
    result = {}
    for arm in ARMS:
        ext = measured["arms"].get(arm, {})
        accepted = ext["passers"] if ext else passes if arm == "first" else []
        by_arm = set(accepted)
        order = sorted(hits, key=lambda did: did not in by_arm)
        rank = order.index(meta["gold"]) + 1 if meta["gold"] in order else meta["stage1_gold_rank"]
        waves = ([first] if first and arm != "semantic" else []) + ext.get("waves", [])
        result[arm] = {"rank": rank, "scores": metrics(rank), "passers": accepted,
                       "available": bool(first) if arm == "first" else ext.get("available", False),
                       "seconds": sum(wave["seconds"] for wave in waves),
                       "attempts": sum(len(wave["records"]) for wave in waves),
                       "fresh_attempts_in_paired_run": sum(wave["fresh"] for wave in waves),
                       "actual_child_launches": sum(item.get("launched", False)
                                                    for wave in waves for item in wave["records"].values()),
                       "statuses": dict(Counter(item["status"] for wave in waves for item in wave["records"].values()))}
    contradictions = set()
    for wave in measured["arms"].get("independent", {}).get("waves", []):
        contradictions.update(did for did, record in wave["records"].items()
                              if record.get("exit_code") == 0 and record.get("tokens_match") is False)
    wrong = set(known_incorrect)
    if meta["cohort"] != "challenge":
        # The independently derived panel cases require unique token values.
        # The q2323 challenge has its own historical adjudication.
        wrong.update(contradictions)
    assert wrong.isdisjoint(valid_on_panel)
    return {"id": meta["id"], "cohort": meta["cohort"], "gold": meta["gold"], "arms": result,
            "independent_output_contradictions": sorted(contradictions),
            "confirmed_incorrect": sorted(wrong), "validated_on_observed_inputs": sorted(valid_on_panel)}


def summarize(rows):
    sample = np.random.default_rng(20261208).integers(0, len(rows), size=(10000, len(rows)))
    first = np.array([q["arms"]["first"]["scores"] for q in rows])
    denominator = sum(q["gold"] in q["arms"]["first"]["passers"] for q in rows)
    results = {}
    for arm in ARMS:
        items = [q["arms"][arm] for q in rows]
        score = np.array([r["scores"] for r in items])
        delta = score - first
        times = np.array([r["seconds"] for r in items])
        retained = sum(q["gold"] in q["arms"][arm]["passers"] for q in rows)
        confirmed = sum(len(set(q["arms"][arm]["passers"]) & set(q["confirmed_incorrect"])) for q in rows)
        valid = sum(len(set(q["arms"][arm]["passers"]) & set(q["validated_on_observed_inputs"])) for q in rows)
        total = sum(len(r["passers"]) for r in items)
        statuses = Counter()
        for item in items:
            statuses.update(item["statuses"])
        results[arm] = {"scores": score.mean(0).tolist(), "delta_vs_first": delta.mean(0).tolist(),
                        "delta_ci95": np.percentile(delta[sample].mean(1), [2.5, 97.5], axis=0).T.tolist(),
                        "applicable": sum(i["available"] for i in items), "queries": len(rows),
                        "latency_mean_p50_p95": [float(times.mean()), float(np.median(times)),
                                                  float(np.quantile(times, .95, method="inverted_cdf"))],
                        "attempts": sum(i["attempts"] for i in items),
                        "child_launches": sum(i["actual_child_launches"] for i in items),
                        "statuses": dict(statuses), "promotion_total": total,
                        "gold_promoted": retained, "gold_first_promoted": denominator,
                        "independent_wrong_promoted": confirmed, "validated_on_observed_inputs_promoted": valid,
                        "unadjudicated_promoted": total - confirmed - valid}
    return results


def main():
    plan = json.loads((HERE / "plan.json").read_text(encoding="utf-8"))
    control = json.loads((HERE / "cycle_control.json").read_text(encoding="utf-8"))
    assert {r["arm"] for r in control["cases"]} == {"first", "published", "oracle"}
    assert all(r["valid_output"] and r["valid_published_or_oracle_output"] and r["matches_archived_stdout"]
               for r in control["cases"])
    with (HERE / "observations.jsonl").open(encoding="utf-8") as file:
        observations = [json.loads(line) for line in file]
    assert observations[0]["kind"] == "start" and observations[-1]["kind"] == "finish"
    rows = []
    for meta, measured in zip(plan["rows"], observations[1:-1], strict=True):
        assert meta["id"] == measured["qid"] and measured["kind"] == "query"
        valid = [control["candidate_id"]] if meta["id"] == control["query_id"] else []
        rows.append(project(meta, measured, plan["known_incorrect"].get(meta["query_id"], []), valid))
    by_cohort = {group: [q for q in rows if q["cohort"] == group]
                 for group in ("development", "confirmation", "challenge")}
    summary = {group: summarize(data) for group, data in by_cohort.items() if group != "challenge"}
    applicable = {}
    for group in ("development", "confirmation"):
        applicable[group] = {}
        for arm in ARMS[2:]:
            selected = [q for q in by_cohort[group] if q["arms"][arm]["available"]]
            if selected:
                s = summarize(selected)
                applicable[group][arm] = {name: s[name] for name in ("semantic", "first", arm)}
    challenge = {}
    for q in by_cohort["challenge"]:
        challenge[q["id"]] = {arm: q["arms"][arm]["passers"] for arm in ARMS[1:]}
    publication = {"metrics": ["NDCG@10", "MRR@10", "Recall@10", "Recall@50"],
                   "full_panels": summary, "applicable_subsets": applicable, "challenge": challenge,
                   "rows": rows, "runtime": [observations[0], observations[-1]]}
    print(json.dumps(publication, ensure_ascii=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
