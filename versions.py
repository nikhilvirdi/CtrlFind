"""Build and inspect the training-only version history.

  python versions.py build --worker-image sha256:...   generate and index training snapshots
  python versions.py list           show versions
  python versions.py diff v1 v2     compare two versions
"""
from __future__ import annotations

import argparse
import json
import random
import time

from src.config import TRAINING_VERSIONS_DIR
from src.data import load_training, training_version_provenance, validate_training_version_store
from src.versions import VersionStore
from src.state_io import atomic_output


def build(tracked_n: int, seed: int, worker_image: str) -> None:
    from src.encoder import E5
    from src.execute import VerificationOutcome, allows_trailing_padding, parse_example
    from src.evaluation_runner import OfflineVerifier
    from src.history import make_history

    root = TRAINING_VERSIONS_DIR
    if root.resolve() != root or (root.exists() and any(root.iterdir())):
        raise SystemExit(f"Version building requires an empty local directory: {root}")

    runner = OfflineVerifier(worker_image)
    apps = load_training(training_corpus_only=True)
    rng = random.Random(seed)
    tracked_q = rng.sample(apps.query_ids, tracked_n)
    tracked_docs = {did for q in tracked_q for did, grade in apps.qrels[q].items() if grade > 0}

    base = dict(zip(apps.doc_ids, apps.doc_texts))

    # example for each tracked snippet, taken from the problem it answers
    q_text = dict(zip(apps.query_ids, apps.query_texts))
    cases = {}
    for q in tracked_q:
        if (example := parse_example(q_text[q])) is not None:
            for did, grade in apps.qrels[q].items():
                if grade > 0:
                    cases.setdefault(did, (example, allows_trailing_padding(q_text[q])))

    def observable(doc_id: str, code: str) -> bool:
        case = cases.get(doc_id)
        if case is None:
            return False
        ex, padding = case
        outcome, = runner([code], ex, 1.0, workers=1, allow_trailing_padding=padding, detailed=True)
        return outcome is VerificationOutcome.FAIL

    print(f"generating history, {len(tracked_docs)} tracked snippets")
    versions, bugs = make_history(base, tracked_docs, seed=seed, observable=observable)

    store = VersionStore(root)
    print("committing versions")
    for name in ["v1", "v2", "v3"]:
        print("  ", store.commit(name, versions[name]))
    for filename, metadata in (("bugs.json", bugs), ("tracked.json", tracked_q),
                               ("provenance.json", training_version_provenance())):
        with atomic_output(root / filename) as stream:
            stream.write(json.dumps(metadata).encode("utf-8"))

    print("\nindexing each version (only changed snippets are encoded)")
    e5 = E5()
    for name in store.names():
        docs = store.checkout(name)
        t0 = time.perf_counter()
        _, n = e5.encode_docs(list(docs.values()))
        e5.save()
        print(f"   {name}: {n} encoded, {len(docs) - n} reused, {time.perf_counter() - t0:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--tracked", type=int, default=300,
                   help="training queries whose relevant documents get distinct versions")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--worker-image", required=True)
    sub.add_parser("list")
    d = sub.add_parser("diff")
    d.add_argument("a"); d.add_argument("b")
    args = ap.parse_args()

    if args.cmd == "build":
        if args.tracked < 1:
            ap.error("--tracked must be positive")
        build(args.tracked, args.seed, args.worker_image)
        return
    validate_training_version_store(TRAINING_VERSIONS_DIR)
    store = VersionStore(TRAINING_VERSIONS_DIR)
    if args.cmd == "list":
        for n in store.names():
            print(n, len(store.manifest(n)), "snippets")
    else:
        print(store.diff(args.a, args.b))


if __name__ == "__main__":
    main()
