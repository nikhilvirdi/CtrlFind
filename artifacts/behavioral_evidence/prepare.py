"""Build the preregistered training panel and audit APPS fixture provenance."""

from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import random
import sys
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "artifacts"))
sys.path.insert(0, str(ROOT))

import phase_a_validation
from retrieval_consistency import REVISION, parquet, pq, read_json, sha_file, write_json
from src import execute
from step5_adapt_witnesses import CASES as WITNESSES
from verification_depth_cases import CASES as DERIVED
from study import explicit_pairs, published, token_output, unique_output

APPS_REVISION = "4e6e3a80cd104a48bf29c51eae491bbb4d9b33fc"
INDEPENDENT = {qid: DERIVED[qid] for qid in (
    "q1606", "q2075", "q2095", "q2127", "q2006", "q2134", "q2196", "q2201"
)}
INDEPENDENT["q2155"] = [
    ("1 3\n1\n500\n1000", "1\n1\n1", "The sole type is acquired on the first day for every threshold."),
    ("2 2\n500\n1000", "2\n2", "Two draws give two types with probability one half. One draw cannot."),
]
INDEPENDENT["q2323"] = [
    ("2\n0 0\n1 0\n1\n0 1", "2 0 0 1 0",
     "Distance zero places the user at either antenna. Both give squared-distance multiset {0, 1}."),
]


def canonical_url(url):
    if not url:
        return None
    parts = urlsplit(url)
    return (parts.hostname.removeprefix("www."), parts.path.rstrip("/")) if parts.hostname else None


def norm(text):
    return text.replace("\r\n", "\n").strip()


def upstream(path):
    table = pq.read_table(path, columns=["problem_id", "question", "url", "input_output"])
    assert len(table) == 5000
    by_url = defaultdict(list)
    for row in table.to_pylist():
        by_url[canonical_url(row["url"])].append(row)
    return by_url


def oracle(query, matches, first):
    if len(matches) != 1:
        return [], "missing_url" if not matches else "ambiguous_url", {}
    item = matches[0]
    if norm(item["question"]) != norm(query):
        return [], "statement_differs", {}
    evidence = {"problem_id": item["problem_id"], "revision": APPS_REVISION}
    try:
        cases = json.loads(item["input_output"])
        inputs, outputs = cases["inputs"], cases["outputs"]
    except (KeyError, TypeError, ValueError):
        return [], "missing_fixture", evidence
    evidence["upstream_cases"] = len(inputs) if isinstance(inputs, list) else None
    if cases.get("fn_name"):
        return [], "callable", evidence
    if not isinstance(inputs, list) or not isinstance(outputs, list) or len(inputs) != len(outputs) or not inputs:
        return [], "invalid_fixture", evidence
    pairs, _ = explicit_pairs(query)
    if not first or not pairs or first != pairs[0] or not unique_output(query):
        return [], "unsafe_stdout_contract", evidence
    seen = {norm(inp) for inp, _ in pairs}
    for i, (inp, out) in enumerate(zip(inputs, outputs, strict=True)):
        if isinstance(inp, str) and isinstance(out, str) and norm(inp) and token_output(norm(out)) and norm(inp) not in seen:
            return [(norm(inp), norm(out))], "additional", {**evidence, "fixture_index": i}
    return [], "no_distinct_string_fixture", evidence


def main():
    phase_a_validation.integrity()
    phase_b = read_json(ROOT / "artifacts/phase_b/artifact_sha256.json")
    for name, entry in phase_b.items():
        assert sha_file(ROOT / "artifacts/phase_b" / name) == entry["sha256"], name
    plan_path = ROOT / "artifacts/verification_depth_v3_run/plan.json"
    plan = read_json(plan_path)
    dev = read_json(ROOT / "artifacts/step5_adapt_run/plan.json")["order"]
    assert len(dev) == len(set(dev)) == 120
    confirmation = []
    for half in ("A", "B"):
        eligible = sorted(set(plan["halves"][half]) - set(dev) - INDEPENDENT.keys())
        confirmation.extend(random.Random(f"20261208:evidence:{half}").sample(eligible, 30))
    train_path = parquet("queries/*.parquet")
    all_queries = pq.read_table(train_path, columns=["_id", "text", "meta_information"],
                                filters=[("partition", "=", "train")]).to_pylist()
    assert len(all_queries) == 5000
    known = {row["_id"]: row for row in all_queries}
    candidate_rows = plan["rows"]
    app_path = HERE / "local/apps-train.parquet"
    apps = upstream(app_path)
    ids = {did for q in dev + confirmation for did in candidate_rows[q]["top"][:50]}
    ids.update(did for _, _, candidates, _ in WITNESSES.values() for did in candidates)
    corpus = parquet("corpus/*.parquet")
    assert sha_file(corpus) == plan["full_corpus"]["parquet_sha256"]
    snippets = pq.read_table(corpus, columns=["_id", "text"], filters=[("_id", "in", list(ids))]).to_pylist()
    codes = dict(sorted((row["_id"], row["text"]) for row in snippets))
    assert codes.keys() == ids
    references = {row["_id"]: row["corpus-id"] for row in pq.read_table(
        parquet("data/train-*.parquet"), columns=["query-id", "corpus-id"]).rename_columns(
        ["_id", "corpus-id"]).to_pylist()}
    coverage, mappings = {}, {}
    for q in sorted(known):
        query = known[q]["text"]
        url = canonical_url(known[q]["meta_information"]["url"])
        first = execute.parse_example(query)
        extra, status, metadata = oracle(query, apps.get(url, []), first)
        coverage[q] = (status, metadata)
        if q in candidate_rows:
            mappings[q] = extra
    fixtures = []
    rows = []
    panels = [(q, "development") for q in dev] + [(q, "confirmation") for q in confirmation]
    panels += [(q, "challenge") for q in WITNESSES]
    for q, origin in panels:
        query = known[q]["text"]
        rid = f"challenge:{q}" if origin == "challenge" else q
        assert canonical_url(known[q]["meta_information"]["url"])[0] == "codeforces.com"
        marked = candidate_rows[q]
        assert hashlib.sha256(query.encode()).hexdigest() == marked["query_sha256"]
        assert references[q] == marked["gold"]
        first = execute.parse_example(query)
        assert (list(first) if first else None) == marked["example"]
        alternatives, reason = published(query, first)
        explicit, _ = explicit_pairs(query)
        existing_inputs = {norm(inp) for inp, _ in explicit}
        independent = [(inp, out) for inp, out, _ in INDEPENDENT.get(q, []) if norm(inp) not in existing_inputs]
        ids = WITNESSES[q][2] if origin == "challenge" else marked["top"][:50]
        # The challenge is a diagnostic including candidates outside top 50.
        cases = {"published": alternatives, "independent": independent, "oracle": mappings[q]}
        provenance = {"published": REVISION, "independent": "enumeration_or_derivation_v1",
                      "oracle": coverage[q][1]}
        rows.append({"id": rid, "ids": ids, "first": first, "padding": marked["padding"],
                     "provenance": provenance, "cases": cases})
        fixtures.append({"id": rid, "query_id": q, "cohort": origin, "gold": marked["gold"],
                         "stage1_gold_rank": marked["rank"], "top200": marked["top"], "candidate_ids": ids,
                         "baseline_available": bool(first), "published_screen": reason,
                         "case_counts": {arm: len(values) for arm, values in cases.items()},
                         "case_sha256": {arm: [hashlib.sha256(json.dumps(pair).encode()).hexdigest() for pair in values]
                                         for arm, values in cases.items()},
                         "oracle_mapping": coverage[q], "independent_derivations": INDEPENDENT.get(q, [])})
    payload = {"rows": rows, "codes": codes, "source_sha256": sha_file(ROOT / "src/execute.py")}
    raw = gzip.compress(json.dumps(payload, ensure_ascii=True).encode("ascii"), mtime=0)
    with (HERE / "local/panel.json.gz").open("xb") as out:
        out.write(raw)
    write_json(HERE / "plan.json", {"coir_revision": REVISION, "apps_revision": APPS_REVISION,
                                   "apps_train_sha256": sha_file(app_path), "v3_plan_sha256": sha_file(plan_path),
                                   "corpus_sha256": sha_file(corpus), "payload_sha256": hashlib.sha256(raw).hexdigest(),
                                   "development": dev, "confirmation": confirmation, "rows": fixtures,
                                   "upstream_census_5000": dict(Counter(s for s, _ in coverage.values())),
                                   "upstream_census_codeforces_477": dict(Counter(coverage[q][0] for q in candidate_rows)),
                                   "known_incorrect": {q: candidates for q, (_, _, candidates, _) in WITNESSES.items()}})


if __name__ == "__main__":
    main()
