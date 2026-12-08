"""Research-only fixture extraction and restricted paired execution."""

from collections import Counter
import ctypes
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from threading import local
import time
from unittest.mock import patch

from src import execute


Outcome = execute.VerificationOutcome
ARMS = ("first", "published", "independent", "oracle")
HEADING = re.compile(r"^-----Examples?-----[ \t]*$", re.M)
SECTION = re.compile(r"^-----[^\n]+-----[ \t]*$", re.M)
LABEL = re.compile(r"^(Input|Output)[ \t]*$", re.M)
PLACEHOLDER = re.compile(r"no sample (?:input|output)|\btruncated\b|\.{3}|…|^\s*(?:Note|Explanation)\s*:", re.I | re.M)
AMBIGUOUS = re.compile(
    r"\b(?:any (?:valid|correct|such|order|one|solution|answer|of (?:the|them))|"
    r"(?:multiple|several) (?:valid |possible )?(?:answers|solutions|ways)|"
    r"(?:absolute|relative) error|tolerance|arbitrary order|in any order|"
    r"if there (?:are|is) (?:several|multiple)|(?:print|output) any)\b", re.I,
)
TOKENS = re.compile(r"[A-Za-z0-9+*#?.:,|/\\=()\[\]<>_ \t\n-]+")


def example_section(question):
    heading = list(HEADING.finditer(question))
    if len(heading) != 1:
        return None
    body = question[heading[0].end():]
    return SECTION.split(body, maxsplit=1)[0]


def explicit_pairs(question):
    body = example_section(question)
    if body is None:
        return [], "missing_or_multiple_headings"
    labels = list(LABEL.finditer(body))
    if not labels or body[:labels[0].start()].strip() or [m[1] for m in labels] != ["Input", "Output"] * (len(labels)//2):
        return [], "unsupported_or_malformed_labels"
    fields = [body[m.end(): labels[i+1].start() if i+1 < len(labels) else len(body)].strip()
              for i, m in enumerate(labels)]
    if any(not value or PLACEHOLDER.search(value) or re.search(r"^(?:Input|Output)\s*:", value, re.M)
           for value in fields):
        return [], "empty_placeholder_or_mixed_labels"
    pairs = list(zip(fields[::2], fields[1::2], strict=True))
    if len(dict(pairs)) != len(set(pairs)):
        return [], "conflicting_input"
    return list(dict.fromkeys(pairs)), "explicit"


def unique_output(question):
    return not AMBIGUOUS.search(question.split("-----Example", 1)[0])


def token_output(value):
    return bool(value and TOKENS.fullmatch(value) and not PLACEHOLDER.search(value)
                and all(len(re.findall(r"[A-Za-z]{2,}", line)) <= 2 for line in value.splitlines()))


def published(question, first):
    pairs, reason = explicit_pairs(question)
    if not pairs:
        return [], reason
    if pairs[0] != first:
        return [], "first_pair_differs"
    if len(pairs) == 1:
        return [], "single_pair"
    if not unique_output(question) or not all(token_output(out) for _, out in pairs[1:]):
        return [], "ambiguous_output"
    return pairs[1:], "additional"


def identity(cases, provenance, padding, settings):
    return hashlib.sha256(json.dumps([cases, provenance, padding, settings], sort_keys=True).encode()).hexdigest()


def follow(ids, cases, observe):
    pending = list(ids)
    waves = []
    for case in cases:
        if not pending:
            break
        evidence = observe(pending, case)
        pending = [did for did in pending if evidence["records"][did]["status"] == Outcome.PASS]
        waves.append(evidence)
    return pending, waves


def protect_controller():
    import resource

    assert sys.platform == "linux" and os.getuid() != 0
    libc = ctypes.CDLL(None, use_errno=True)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    assert libc.prctl(4, 0, 0, 0, 0) == 0  # PR_SET_DUMPABLE
    assert libc.prctl(3, 0, 0, 0, 0) == 0  # PR_GET_DUMPABLE
    assert Path("/sys/fs/cgroup/memory.max").read_text().strip() == str(4 * 1024**3)
    assert Path("/sys/fs/cgroup/pids.max").read_text().strip() == "256"
    assert os.cpu_count() == len(os.sched_getaffinity(0)) == 12
    assert sorted(os.listdir("/sys/class/net")) == ["lo"]
    process_status = Path("/proc/self/status").read_text()
    assert "NoNewPrivs:\t1" in process_status and "CapEff:\t0000000000000000" in process_status
    assert os.statvfs("/app").f_flag & os.ST_RDONLY
    assert not Path("/var/run/docker.sock").exists()
    # Verify the kernel denies a candidate access to a private controller descriptor.
    fd = os.open("/dev/null", os.O_RDONLY)
    try:
        path = f"/proc/{os.getpid()}/fd/{fd}"
        code = ("import os\ntry:\n os.open(" + repr(path) + ", os.O_RDONLY)\n"
                "except PermissionError:\n print('denied')\n")
        assert execute.verify([code], ("", "denied"), workers=1) == [True]
    finally:
        os.close(fd)


class Candidate(str):
    pass


def run():
    import resource

    protect_controller()
    data = json.loads(gzip.decompress(sys.stdin.buffer.read()))
    sys.stdin.close()
    source = hashlib.sha256(Path(execute.__file__).read_bytes()).hexdigest()
    assert source == data["source_sha256"]
    settings = {"python": sys.version, "kernel": os.uname().release, "verifier_sha256": source,
                "timeout": execute.EXEC_TIMEOUT, "workers": 12, "encoding": "UTF-8",
                "limits": {key: Path("/sys/fs/cgroup", key).read_text().strip() for key in
                           ("cpu.max", "memory.max", "memory.swap.max", "pids.max", "cpuset.cpus.effective")}}
    print(json.dumps({"kind": "start", "settings": settings, "controller_fd_denied": True}), flush=True)
    original_capture, original_run = execute._capture_snippet, execute._run_candidate
    for q in data["rows"]:
        padding, provenance = q["padding"], q["provenance"]
        if not q["first"]:
            print(json.dumps({"kind": "query", "qid": q["id"], "first": None, "arms": {}}), flush=True)
            continue
        shared = {}
        state = local()

        def observe(ids, example):
            records, fresh = {}, []
            for did in ids:
                cached = shared.get((tuple(example), did))
                if cached:
                    records[did] = cached
                else:
                    candidate = Candidate(data["codes"][did])
                    candidate.did = did
                    fresh.append(candidate)
                    records[did] = {}

            def capture(code, *args):
                state.item = records[code.did]
                return original_capture(code, *args)

            def launch(*args, **kwargs):
                state.item["launched"] = True
                result = original_run(*args, **kwargs)
                state.item["exit_code"] = result.returncode
                state.item["stdout_sha256"] = hashlib.sha256(result.stdout.strip().encode()).hexdigest()
                state.item["tokens_match"] = result.stdout.split() == example[1].split()
                return result

            begin = time.perf_counter()
            with (patch.object(execute, "_capture_snippet", side_effect=capture),
                  patch.object(execute, "_run_candidate", side_effect=launch)):
                outcomes = execute.verify(fresh, tuple(example), workers=12, detailed=True,
                                          allow_trailing_padding=padding) if fresh else []
            wall = time.perf_counter() - begin if fresh else 0
            for code, outcome in zip(fresh, outcomes, strict=True):
                item = records[code.did]
                item["status"] = outcome.value
                if outcome is not Outcome.INFRASTRUCTURE_ERROR:
                    shared[(tuple(example), code.did)] = item
            return {"records": records, "seconds": wall, "fresh": len(fresh),
                    "fixture_sha256": identity(example, "input_output", padding, settings)}

        initial = observe(q["ids"], q["first"])
        survivors = [did for did in q["ids"] if initial["records"][did]["status"] == Outcome.PASS]
        details = {}
        for arm in ARMS[1:]:
            cases = q["cases"][arm]
            passers, waves = follow(survivors, cases, observe)
            details[arm] = {"passers": passers, "waves": waves, "available": bool(cases),
                            "evidence_sha256": identity([q["first"], *cases], [arm, provenance.get(arm)],
                                                        padding, settings)}
        print(json.dumps({"kind": "query", "qid": q["id"], "first": initial, "arms": details}), flush=True)
    print(json.dumps({"kind": "finish", "controller_cpu_seconds": time.process_time(),
                      "child_cpu_seconds": sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2]),
                      "container_peak_bytes": int(Path("/sys/fs/cgroup/memory.peak").read_text())}), flush=True)


if __name__ == "__main__":
    run()
