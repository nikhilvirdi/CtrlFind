"""Phase B training-only Docker verifier benchmark and archive comparison."""

import argparse
from collections import Counter
import gzip
import hashlib
from importlib.metadata import version
import json
import locale
import math
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import local
import time
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import execute

PHASE = ROOT / "artifacts/phase_b"
STEP5 = ROOT / "artifacts/step5_adapt_run"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def emit(obj):
    print(json.dumps(obj, ensure_ascii=True, separators=(",", ":")), flush=True)


def prepare(destination):
    import phase_a_validation as phase_a
    from retrieval_consistency import REVISION, parquet, pq

    phase_a.integrity()
    registered = read(STEP5 / "plan.json")
    v3plan = read(ROOT / "artifacts/verification_depth_v3_run/plan.json")
    order, rows = registered["order"], registered["rows"]
    assert len(order) == len(set(order)) == 120
    for half in ("A", "B"):
        sample = random.Random(f"20261125:step5:{half}").sample(
            sorted(q for q in v3plan["halves"][half] if v3plan["rows"][q]["example"]), 60)
        assert sample == registered["halves"][half]
    assert order == registered["halves"]["A"] + registered["halves"]["B"]
    queries = pq.read_table(parquet("queries/*.parquet"), columns=["_id", "text", "meta_information"],
                            filters=[("partition", "=", "train"), ("_id", "in", order)]).to_pylist()
    qtext = {row["_id"]: row["text"] for row in queries}
    assert qtext.keys() == set(order) and all("codeforces.com/" in row["meta_information"]["url"] for row in queries)
    for q in order:
        assert rows[q] == v3plan["rows"][q]
        assert hashlib.sha256(qtext[q].encode()).hexdigest() == rows[q]["query_sha256"]
        assert list(execute.parse_example(qtext[q])) == rows[q]["example"]
        assert execute.allows_trailing_padding(qtext[q]) == rows[q]["padding"]
    ids = sorted({did for q in order for did in rows[q]["top"]})
    corpus = parquet("corpus/*.parquet")
    assert digest(corpus) == v3plan["full_corpus"]["parquet_sha256"]
    snippets = pq.read_table(corpus, columns=["_id", "text"], filters=[("_id", "in", ids)]).to_pylist()
    docs = {row["_id"]: row["text"] for row in snippets}
    assert docs.keys() == set(ids)
    data = {"order": order, "rows": rows, "queries": qtext, "docs": docs, "revision": REVISION}
    with destination.open("xb") as out:
        out.write(gzip.compress(json.dumps(data, ensure_ascii=True).encode("ascii"), mtime=0))
    return {"payload_sha256": digest(destination), "bytes": destination.stat().st_size,
            "requested_doc_ids": ids, "query_ids": order, "dataset_revision": REVISION,
            "corpus_sha256": digest(corpus), "step5_plan_sha256": digest(STEP5 / "plan.json")}


def cgroups():
    paths = ("cpu.max", "cpu.stat", "cpuset.cpus.effective", "memory.max", "memory.current",
             "memory.peak", "memory.events", "memory.swap.max", "pids.max", "pids.current")
    return {name: Path("/sys/fs/cgroup", name).read_text().strip() for name in paths}


class Code(str):
    pass


def benchmark(k, repeat):
    import resource
    import torch
    from src.mteb_wrappers import LiveExecReranker, SearchEncoderWrapper

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    assert sys.platform == "linux" and os.getuid() != 0
    assert os.cpu_count() == len(os.sched_getaffinity(0)) == 12 and execute.EXEC_TIMEOUT == 1
    initial = cgroups()
    assert initial["cpu.max"].split() == ["1200000", "100000"]
    assert initial["memory.max"] == str(4 * 1024**3) and initial["pids.max"] == "256"
    status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines())
    assert status["NoNewPrivs"].strip() == "1" and int(status["CapEff"], 16) == 0
    assert status["Seccomp"].strip() == "2" and os.statvfs("/app").f_flag & os.ST_RDONLY
    assert set(os.listdir("/sys/class/net")) == {"lo"}
    raw = sys.stdin.buffer.read()
    panel = json.loads(gzip.decompress(raw))
    docs = {}
    for did, text in panel["docs"].items():
        docs[did] = Code(text)
        docs[did].did = did
    emit({"kind": "start", "depth": k, "repeat": repeat, "kernel": platform.release(),
          "python": sys.version, "versions": {p: version(p) for p in ("mteb", "torch", "numpy", "sentence-transformers")},
          "affinity": sorted(os.sched_getaffinity(0)), "uid": os.getuid(), "cgroups": initial,
          "encoding": locale.getencoding(), "utf8_mode": sys.flags.utf8_mode,
          "payload_sha256": hashlib.sha256(raw).hexdigest(),
          "source_sha256": digest(ROOT / "src/execute.py")})
    with TemporaryDirectory(prefix="phase_b_") as scratch:
        path = Path(scratch) / "verdicts.jsonl"
        runner = LiveExecReranker(SimpleNamespace(mteb_model_meta=None), path, k=k)
        runner.doc_text = docs
        assert not path.exists() and not runner.adapt
        started = time.perf_counter()
        parent_cpu = time.process_time()
        for q in panel["order"]:
            fixture = panel["rows"][q]
            hits = {did: -rank / 200 for rank, did in enumerate(fixture["top"])}
            records = {did: {} for did in fixture["top"][:k]}
            state = local()
            capture, spawn, launch = execute._capture_snippet, execute._LinuxCandidate, execute._run_candidate
            verifier = execute.verify

            def capture_observed(code, *args):
                state.record = records[code.did]
                state.record.update(started=True, launched=False)
                return capture(code, *args)

            def spawn_observed(*args, **kwargs):
                process = spawn(*args, **kwargs)
                state.record["launched"] = True
                return process

            def launch_observed(*args, **kwargs):
                item = state.record
                begin = time.perf_counter()
                try:
                    result = launch(*args, **kwargs)
                    item["exit"] = result.returncode
                    item["stdout_sha256"] = hashlib.sha256(result.stdout.strip().encode("utf-8")).hexdigest()
                    return result
                except subprocess.TimeoutExpired:
                    item["launch_status"] = "timeout"
                    raise
                except execute.VerificationInfrastructureError:
                    item["launch_status"] = "cleanup_error"
                    raise
                except (OSError, UnicodeError) as exc:
                    item["launch_status"] = type(exc).__name__
                    raise
                finally:
                    item["launch_seconds"] = time.perf_counter() - begin

            def verify_observed(codes, *args, **kwargs):
                assert list(records) == [c.did for c in codes]
                assert kwargs["detailed"] and kwargs["workers"] == 12
                assert list(args[0]) == fixture["example"] and kwargs["allow_trailing_padding"] == fixture["padding"]
                outcomes = verifier(codes, *args, **kwargs)
                for item, verdict in zip(records.values(), outcomes, strict=True):
                    item["verdict"] = verdict
                return outcomes

            offset = path.stat().st_size if path.exists() else 0
            order = abort = None
            with (patch.object(SearchEncoderWrapper, "search", return_value={q: hits}),
                  patch("src.mteb_wrappers.verify", side_effect=verify_observed),
                  patch.object(execute, "_capture_snippet", side_effect=capture_observed),
                  patch.object(execute, "_run_candidate", side_effect=launch_observed),
                  patch.object(execute, "_LinuxCandidate", side_effect=spawn_observed)):
                start = time.perf_counter()
                try:
                    result = runner.search({"id": [q], "text": [panel["queries"][q]]}, top_k=200)[q]
                    order = sorted(result, key=lambda did: (result[did], did), reverse=True)
                except execute.VerificationInfrastructureError as exc:
                    abort = str(exc)
                seconds = time.perf_counter() - start
            cached = path.stat().st_size > offset
            assert cached == (not abort and all(v.get("verdict") in ("PASS", "FAIL", "TIMEOUT") for v in records.values()))
            emit({"kind": "query", "qid": q, "seconds": seconds, "observations": records,
                  "rank_order": order, "abort": abort, "checkpoint_written": cached})
        elapsed = time.perf_counter() - started
        cpu = time.process_time() - parent_cpu
        emit({"kind": "finish", "wall_seconds": elapsed, "parent_cpu_seconds": cpu,
              "parent_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              "child_cpu_seconds": sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2]),
              "checkpoint_records": sum(bool(line) for line in path.read_bytes().splitlines()),
              "cgroups": cgroups()})


def compare(directory):
    result = {}
    windows = {}
    linux = {}
    expected_order = read(STEP5 / "plan.json")["order"]
    expected_payload = read(directory / "panel.json")["payload_sha256"]
    expected_source = digest(ROOT / "src/execute.py")
    for rep in (1, 2):
        with gzip.open(STEP5 / f"rep{rep}_cold.json.gz", "rt", encoding="ascii") as out:
            windows[rep] = json.load(out)
    for repeat in (1, 2):
        for depth in (50, 200):
            arm = f"K{depth}"
            records = [json.loads(line) for line in (directory / f"r{repeat}_{arm}.jsonl").read_text().splitlines()]
            first, rows, last = records[0], records[1:-1], records[-1]
            assert first["kind"] == "start" and last["kind"] == "finish" and len(rows) == 120
            assert first["payload_sha256"] == expected_payload and first["source_sha256"] == expected_source
            assert [q["qid"] for q in rows] == expected_order
            linux[repeat, arm] = rows
            values = sorted(q["seconds"] for q in rows)
            obs = [item for q in rows for item in q["observations"].values()]
            stats = {"mean": statistics.mean(values), "p50": statistics.median(values),
                     "p90": values[math.ceil(.9 * len(values)) - 1], "p95": values[math.ceil(.95 * len(values)) - 1],
                     "max": max(values), "sum": sum(values), "launches": sum(x.get("launched", False) for x in obs),
                     "verdicts": dict(Counter(x.get("verdict", "NO_VERDICT") for x in obs)),
                     "cleanup_errors": sum(x.get("launch_status") == "cleanup_error" for x in obs),
                     "aborts": [q["qid"] for q in rows if q["abort"]],
                     "cpu_utilization_cores": (int(dict(line.split() for line in last["cgroups"]["cpu.stat"].splitlines())["usage_usec"])
                                               - int(dict(line.split() for line in first["cgroups"]["cpu.stat"].splitlines())["usage_usec"]))
                                              / (last["wall_seconds"] * 1_000_000),
                     "start": first, "finish": last, "windows": {}}
            complete = [q["seconds"] for q in rows if not q["abort"]]
            stats["complete_query_count"] = len(complete)
            stats["complete_mean_seconds"] = statistics.mean(complete) if complete else None
            stats["launch_mean_seconds"] = statistics.mean(x["launch_seconds"] for x in obs if "launch_seconds" in x)
            for rep, reference in windows.items():
                differences = Counter()
                changes = []
                for q in rows:
                    old = reference[q["qid"]][arm]
                    differences["rank_order"] += q["rank_order"] != old["order"]
                    assert list(q["observations"]) == [candidate["id"] for candidate in old["records"]]
                    for did, item in zip(q["observations"], old["records"], strict=True):
                        now = q["observations"][did]
                        verdict, phase = now.get("verdict"), item["phase"]
                        pass_change = verdict is not None and ((verdict == "PASS") != item["passed"])
                        timeout_change = (verdict == "TIMEOUT") != (phase == "timeout")
                        exit_change = "exit" in now and "exit_code" in item and now["exit"] != item["exit_code"]
                        definitive = pass_change and verdict in ("PASS", "FAIL") and phase in ("exit_zero", "nonzero")
                        differences.update(pairs=1, pass_fail=pass_change, timeout=timeout_change,
                                           exit_code=exit_change, definitive=definitive)
                        if definitive or pass_change or timeout_change or exit_change:
                            changes.append([q["qid"], did, verdict, now.get("exit"), item["passed"], phase, item.get("exit_code")])
                stats["windows"][rep] = {"counts": dict(differences), "changes": changes}
            result[f"r{repeat}_{arm}"] = stats
    repeat_noise = {}
    for arm in ("K50", "K200"):
        count = Counter()
        for a, b in zip(linux[1, arm], linux[2, arm], strict=True):
            assert a["qid"] == b["qid"] and a["observations"].keys() == b["observations"].keys()
            count["rank_order"] += a["rank_order"] != b["rank_order"]
            for did, left in a["observations"].items():
                current = left.get("verdict")
                following = b["observations"][did].get("verdict")
                count.update(pairs=1, status=current != following,
                             timeout=(current == "TIMEOUT") != (following == "TIMEOUT"),
                             pass_fail=(current == "PASS") != (following == "PASS"))
        repeat_noise[arm] = dict(count)
    result["linux_repeat_noise"] = repeat_noise
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("prepare").add_argument("destination", type=Path)
    run = sub.add_parser("run")
    run.add_argument("depth", type=int, choices=(50, 200))
    run.add_argument("repeat", type=int, choices=(1, 2))
    sub.add_parser("compare").add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.mode == "prepare":
        emit(prepare(args.destination))
    elif args.mode == "run":
        benchmark(args.depth, args.repeat)
    else:
        emit(compare(args.directory))
