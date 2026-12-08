"""Adjudicate the q2154 cycle covers without using a reference implementation."""

from collections import Counter
import gzip
import hashlib
import inspect
import json
import subprocess

from docker_study import HERE, launcher


def valid_cover(stdin, stdout):
    try:
        n = int(stdin)
        lines = stdout.strip().splitlines()
        if not lines or not 1 <= int(lines[0]) == len(lines) - 1 <= n * n:
            return False
        groups = [list(map(int, line.split())) for line in lines[1:]]
        edges = Counter()
        for size, *group in groups:
            if size not in (3, 4) or size != len(group) or len(set(group)) != size:
                return False
            if any(not 1 <= i <= n for i in group):
                return False
            for a, b in zip(group, group[1:] + group[:1], strict=True):
                edges[min(a, b), max(a, b)] += 1
        return len(edges) == n * (n - 1) // 2 and set(edges.values()) == {2}
    except ValueError:
        return False


def main():
    with gzip.open(HERE / "local/panel.json.gz", "rt", encoding="ascii") as stream:
        panel = json.load(stream)
    row = next(q for q in panel["rows"] if q["id"] == "q2154")
    with (HERE / "observations.jsonl").open(encoding="utf-8") as stream:
        observed = next(q for q in map(json.loads, stream) if q.get("qid") == row["id"])
    cases = [("first", 0, row["first"])]
    cases.extend((arm, i, pair) for arm in ("published", "oracle")
                 for i, pair in enumerate(row["cases"][arm]))
    study = (HERE / "study.py").read_text(encoding="utf-8")
    program = (
        "import hashlib, json, sys\n"
        f"exec(compile({study!r}, 'study.py', 'exec'), (scope := {{'__name__': 'study'}}))\n"
        "execute = scope['execute']\n"
        f"assert hashlib.sha256(scope['Path'](execute.__file__).read_bytes()).hexdigest() == {panel['source_sha256']!r}\n"
        "scope['protect_controller']()\n"
        "from collections import Counter\n"
        + inspect.getsource(valid_cover) +
        "code, inp = json.load(sys.stdin)\nsys.stdin.close()\n"
        "out = execute.run_snippet(code, inp, strict=True)\n"
        "print(json.dumps({'valid_output': out is not None and valid_cover(inp, out),\n"
        "                  'stdout_sha256': hashlib.sha256(out.encode()).hexdigest() if out is not None else None}))\n"
    )
    image = (HERE.parent / "phase_b/research_image_id.txt").read_text().strip()
    commands = [*launcher.DOCKER, "run", "-i", *launcher.ISOLATION, image, "python", "-B", "-X", "utf8",
                "-c", program]
    result = []
    for arm, i, (stdin, expected) in cases:
        observation = observed["first"] if arm == "first" else observed["arms"][arm]["waves"][i]
        previous = observation["records"]["d2154"]
        completed = subprocess.run(commands, input=json.dumps([panel["codes"]["d2154"], stdin]),
                                   capture_output=True, text=True, encoding="utf-8")
        if completed.returncode:
            raise SystemExit(completed.stderr)
        control = json.loads(completed.stdout)
        control.update(arm=arm, index=i, fixture_input_sha256=hashlib.sha256(stdin.encode()).hexdigest(),
                       valid_published_or_oracle_output=valid_cover(stdin, expected),
                       matches_archived_stdout=control["stdout_sha256"] == previous["stdout_sha256"],
                       original_verdict=previous["status"], original_exit_code=previous["exit_code"])
        result.append(control)
    print(json.dumps({"query_id": row["id"], "candidate_id": "d2154", "cases": result}, separators=(",", ":")))


if __name__ == "__main__":
    main()
