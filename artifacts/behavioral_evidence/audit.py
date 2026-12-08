"""Recheck archive integrity, fixture provenance, and historical first-wave agreement."""

from collections import Counter
import gzip
import json

import prepare
from study import explicit_pairs, published


HERE = prepare.HERE
ROOT = prepare.ROOT


def main():
    integrity = prepare.phase_a_validation.integrity()
    phase_b = prepare.read_json(ROOT / "artifacts/phase_b/artifact_sha256.json")
    assert all(prepare.sha_file(ROOT / "artifacts/phase_b" / p) == r["sha256"] for p, r in phase_b.items())
    plan = prepare.read_json(HERE / "plan.json")
    archive = prepare.read_json(ROOT / "artifacts/verification_depth_v3_run/plan.json")
    app_path = HERE / "local/apps-train.parquet"
    assert prepare.sha_file(app_path) == plan["apps_train_sha256"]
    assert prepare.sha_file(HERE / "local/panel.json.gz") == plan["payload_sha256"]
    with gzip.open(HERE / "local/panel.json.gz", "rt", encoding="ascii") as f:
        payload = json.load(f)
    all_codes = set(payload["codes"].values())
    mutations = prepare.read_json(ROOT / "artifacts/step4_version_run/plan.json")["text_changes"]["v2"]
    overlap = sum(code in all_codes for code in mutations.values())
    urls = prepare.upstream(app_path)
    upstream_by_id = {r["problem_id"]: r for values in urls.values() for r in values}
    published_counts = Counter()
    path = prepare.parquet("queries/*.parquet")
    qids = list(archive["rows"])
    source = prepare.pq.read_table(path, columns=["_id", "text"],
                                  filters=[("partition", "=", "train"), ("_id", "in", qids)]).to_pylist()
    for q in source:
        first = prepare.execute.parse_example(q["text"])
        pairs, _ = explicit_pairs(q["text"])
        extra, reason = published(q["text"], first)
        published_counts.update({"production_first": bool(first), "explicit_multiple": len(pairs) > 1,
                                 "eligible_extra_pairs": len(extra), reason: 1})
    oracle_edges = Counter()
    for planned, row in zip(plan["rows"], payload["rows"], strict=True):
        assert planned["id"] == row["id"]
        if planned["oracle_mapping"][0] != "additional":
            continue
        key = planned["oracle_mapping"][1]
        record = json.loads(upstream_by_id[key["problem_id"]]["input_output"])
        pos = key["fixture_index"]
        raw_input, output = record["inputs"][pos], record["outputs"][pos]
        fixture = row["cases"]["oracle"][0]
        assert fixture == [prepare.norm(raw_input), prepare.norm(output)]
        outputs = {prepare.norm(out) for raw, out in zip(record["inputs"], record["outputs"], strict=True)
                   if isinstance(raw, str) and isinstance(out, str) and prepare.norm(raw) == fixture[0]}
        oracle_edges.update({"selected_rows": 1, "conflicting_upstream_outputs": len(outputs) > 1,
                             "leading_input_space_trimmed": raw_input.startswith((" ", "\t"))})
    with (HERE / "observations.jsonl").open(encoding="utf-8") as file:
        observed = {r["qid"]: r for r in map(json.loads, file) if r.get("kind") == "query"}
    baseline = {}
    for rep in (1, 2):
        comparison = Counter()
        with (ROOT / f"artifacts/phase_b/r{rep}_K50.jsonl").open(encoding="utf-8") as f:
            for r in map(json.loads, f):
                if r.get("kind") != "query":
                    continue
                current = observed[r["qid"]]["first"]["records"]
                assert list(current) == list(r["observations"])
                for did, old in r["observations"].items():
                    new = current[did]["status"]
                    comparison.update({"pairs": 1, "pass_disagreements": (new == "PASS") != (old["verdict"] == "PASS"),
                                       "timeout_changes": (new == "TIMEOUT") != (old["verdict"] == "TIMEOUT")})
        baseline[rep] = dict(comparison)
    prepare.write_json(HERE / "audit.json", {"parser_census_codeforces_477": dict(published_counts),
                                              "oracle_edge_checks": dict(oracle_edges), "v2_mutant_code_overlap": overlap,
                                              "historical_linux_k50": baseline,
                                              "frozen": len(integrity["frozen_and_v3"]["frozen"]["sha256"]),
                                              "step3": len(integrity["frozen_and_v3"]["v3"]),
                                              "step4": len(integrity["step4"]), "step5": len(integrity["step5"]),
                                              "phase_b": len(phase_b)})


if __name__ == "__main__":
    main()
