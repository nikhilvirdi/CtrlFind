"""Prepare a doc-only cache and measure the offline E5 path on training data."""

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

ROOT = Path.cwd() if __file__ == "<stdin>" else Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "artifacts"))
sys.path.insert(0, str(ROOT))

import numpy as np
from src.cache import EmbeddingCache, text_key
from src.config import DOC_PREFIX, EMB_CACHE, MAX_SEQ_LEN, MODEL_NAME


def prepare(directory):
    from mteb._create_dataloaders import _corpus_to_dict
    from phase_b import digest, read
    from retrieval_consistency import MODEL, MODEL_REVISION, parquet, pq

    directory.mkdir()
    qid = "q2103"
    queries = pq.read_table(parquet("queries/*.parquet"), columns=["_id", "text"],
                            filters=[("partition", "=", "train"), ("_id", "=", qid)]).to_pylist()
    assert len(queries) == 1
    plan = read(ROOT / "artifacts/step5_adapt_run/plan.json")
    import hashlib
    assert hashlib.sha256(queries[0]["text"].encode()).hexdigest() == plan["rows"][qid]["query_sha256"]
    corpus = pq.read_table(parquet("corpus/*.parquet"), columns=["_id", "text", "title"]).to_pylist()
    assert len(corpus) == 8765
    formatted = [_corpus_to_dict({"id": row["_id"], **row})["text"] for row in corpus]
    keys = list(dict.fromkeys(text_key(MODEL_NAME, DOC_PREFIX + text) for text in formatted))
    with ZipFile(EMB_CACHE) as archive, archive.open("vecs.npy") as raw:
        with archive.open("keys.npy") as keyfile:
            indices = {key: i for i, key in enumerate(np.load(keyfile, allow_pickle=False).tolist())}
        assert set(keys) <= indices.keys(), "Full document cache is not available"
        assert np.lib.format.read_magic(raw) == (1, 0)
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(raw)
        assert not fortran and shape[1] == 768 and dtype == np.float32
        offset = raw.tell()
        vectors = np.empty((len(keys), shape[1]), dtype)
        length = shape[1] * dtype.itemsize
        target = sorted((indices[key], j) for j, key in enumerate(keys))
        for index, row in target:
            raw.seek(offset + index * length)
            vectors[row] = np.frombuffer(raw.read(length), dtype)
        np.savez(directory / "doc_cache.npz", keys=keys, vecs=vectors)
    (directory / "input.json").write_text(json.dumps({"query": queries[0], "corpus": corpus}), encoding="utf-8")
    for source in sorted(MODEL.rglob("*")):
        if source.is_file() and source.suffix != ".md":
            target = directory / "model" / source.relative_to(MODEL)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
    return {"query": qid, "training_only": True, "document_count": len(corpus), "distinct_vectors": len(keys),
            "model_revision": MODEL_REVISION,
            "sha256": {p.relative_to(directory).as_posix(): digest(p) for p in directory.rglob("*") if p.is_file()}}


def measure(directory, depth):
    import torch
    from datasets import Dataset
    from sentence_transformers import SentenceTransformer
    from src import execute
    from src.config import QUERY_PREFIX
    from src.encoder import E5
    from src.mteb_wrappers import E5Encoder, LiveExecReranker

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    phases = {}
    phase = "input"
    stop = Event()

    def sample():
        p = phase
        current = int(Path("/sys/fs/cgroup/memory.current").read_text())
        with open("/proc/self/status", encoding="ascii") as status:
            rss = next(int(line.split()[1]) * 1024 for line in status if line.startswith("VmRSS:"))
        row = phases.setdefault(p, {"parent_rss_peak_bytes": 0, "container_sampled_peak_bytes": 0, "samples": 0})
        row["parent_rss_peak_bytes"] = max(row["parent_rss_peak_bytes"], rss)
        row["container_sampled_peak_bytes"] = max(row["container_sampled_peak_bytes"], current)
        row["samples"] += 1

    def monitor():
        while not stop.wait(.02):
            sample()

    worker = Thread(target=monitor, daemon=True)
    worker.start()
    try:
        data = json.loads((directory / "input.json").read_text(encoding="utf-8"))
        e5 = E5.__new__(E5)
        e5.device, e5.batch_size = "cpu", 16
        phase = "model_loading"
        e5.model = SentenceTransformer(str(directory / "model"), device="cpu", local_files_only=True)
        e5.model.max_seq_length = MAX_SEQ_LEN
        sample()
        phase = "embedding_cache"
        e5.cache = EmbeddingCache(directory / "doc_cache.npz", MODEL_NAME)
        with TemporaryDirectory() as scratch:
            e5.cache.path = Path(scratch) / "emb_cache.npz"
            sample()
            phase = "query_and_retrieval"
            corpus = Dataset.from_list([{"id": r["_id"], "text": r["text"], "title": r["title"]}
                                        for r in data["corpus"]])
            query = Dataset.from_dict({"id": [data["query"]["_id"]], "text": [data["query"]["text"]]})
            opts = dict(task_metadata=SimpleNamespace(get_modalities=lambda _: ["text"]),
                        hf_split="train", hf_subset="default", encode_kwargs={"batch_size": 16})
            encode = e5._encode_raw

            def encode_query_only(texts):
                assert len(texts) == 1 and texts[0].startswith(QUERY_PREFIX), "Unexpected document cache miss"
                return encode(texts)

            e5._encode_raw = encode_query_only

            def verify(codes, *args, **kwargs):
                nonlocal phase
                phase = "verification"
                assert len(codes) == depth
                sample()
                verdicts = execute.verify(codes, *args, **kwargs)
                sample()
                phase = "reranking"
                return verdicts

            model = LiveExecReranker(E5Encoder(e5, "ctrlfind/e5-memory"), Path(scratch) / "verdicts.jsonl", k=depth)
            model.index(corpus, **opts)
            with patch("src.mteb_wrappers.verify", side_effect=verify):
                results = model.search(query, top_k=200, **opts)
            assert len(results[data["query"]["_id"]]) == 200
            sample()
    finally:
        stop.set()
        worker.join()
    return {"qid": data["query"]["_id"], "depth": depth, "model": MODEL_NAME, "docs": len(data["corpus"]),
            "phases": phases, "container_peak_bytes": int(Path("/sys/fs/cgroup/memory.peak").read_text())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--depth", type=int, choices=(50, 200))
    args = parser.parse_args()
    print(json.dumps(prepare(args.directory) if args.depth is None else measure(args.directory, args.depth)))
