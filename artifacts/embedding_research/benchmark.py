"""Run one pinned CPU encoder on one registered training half, offline."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OPENBLAS_NUM_THREADS="4",
                  MKL_NUM_THREADS="4", OMP_NUM_THREADS="4")
import numpy as np
import pyarrow.parquet as pq
import torch
import transformers
from transformers import AutoModel, AutoTokenizer

HERE = Path(__file__).resolve().parent
CACHE = Path.home() / ".cache/huggingface/hub"
DATA = CACHE / "datasets--CoIR-Retrieval--apps/snapshots/f22508f96b7a36c2415181ed8bb76f76e04ae2d5"
MODELS = {
    "e5": ("intfloat/e5-base-v2", "f52bf8ec8c7124536f0efb74aca902b2995e5bcd", 512),
    "small": ("intfloat/e5-small-v2", "ffb93f3bd4047442299a41ebb6fa998a38507c52", 512),
    "bge": ("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a", 512),
    "mini": ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41", 256),
    "unix": ("microsoft/unixcoder-base", "5604afdc964f6c53782a6813140ade5216b99006", 512),
}

def rss():
    values = (ctypes.c_size_t * 10)()
    values[0] = ctypes.sizeof(values)
    assert ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1), ctypes.byref(values), values[0])
    return values[2]

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

@torch.inference_mode()
def main(key, half):
    assert json.loads((HERE/"before.json").read_text())["frozen"] == 5
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    name, rev, limit = MODELS[key]
    path = HERE / "local" / rev
    if not path.exists():
        path = CACHE / ("models--"+name.replace("/", "--")) / "snapshots" / rev
    plan = json.loads((HERE.parent/"verification_depth_v3_run/plan.json").read_text())
    qids = plan["halves"][half]
    corpus_path, = DATA.glob("corpus/*.parquet")
    assert digest(corpus_path) == plan["full_corpus"]["parquet_sha256"]
    corpus = pq.read_table(corpus_path, columns=["_id","text"]).to_pydict()
    ids = np.asarray(corpus["_id"])
    assert ids.tolist() == plan["full_corpus"]["document_ids_in_parquet_order"]
    qfile, = DATA.glob("queries/*.parquet")
    queries = {r["_id"]:r["text"] for r in pq.read_table(qfile, columns=["_id","text"],
               filters=[("partition","=","train"),("_id","in",qids)]).to_pylist()}
    qrel, = DATA.glob("data/train-*.parquet")
    gold = {r["query-id"]:r["corpus-id"] for r in pq.read_table(qrel,
            filters=[("query-id","in",qids)]).to_pylist()}
    assert all(gold[q] == plan["rows"][q]["gold"] and hashlib.sha256(queries[q].encode()).hexdigest()
               == plan["rows"][q]["query_sha256"] for q in qids)
    start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model = AutoModel.from_pretrained(path, local_files_only=True, trust_remote_code=False,
                                     weights_only=True).cpu().eval()
    load_time = time.perf_counter()-start
    def tokens(texts, query):
        prefix = ""
        if key in ("e5","small"):
            prefix = "query: " if query else "passage: "
        if key == "bge" and query:
            prefix = "Represent this sentence for searching relevant passages: "
        encoded = tokenizer([prefix+t for t in texts], add_special_tokens=key!="unix",
                            truncation=False, verbose=False)["input_ids"]
        if key == "unix":
            marker = tokenizer.convert_tokens_to_ids("<encoder-only>")
            assert marker != tokenizer.unk_token_id
            return [[tokenizer.cls_token_id,marker,tokenizer.sep_token_id,*v,tokenizer.sep_token_id] for v in encoded]
        return encoded
    def forward(rows):
        clipped = [r if len(r)<=limit else r[:limit-1]+r[-1:] for r in rows]
        x = tokenizer.pad({"input_ids":clipped},padding=True,return_tensors="pt")
        hidden = model(**x).last_hidden_state
        mask = x.attention_mask.unsqueeze(-1)
        pooled = hidden[:,0] if key=="bge" else (hidden*mask).sum(1)/mask.sum(1)
        return torch.nn.functional.normalize(pooled).numpy()
    for _ in range(3):
        forward(tokens(["Find a Python function that sorts integers."],True))
    indexing = {}
    vectorfile = HERE/"local"/(rev+".npy")
    if half == "A":
        cpu = time.process_time()
        start = time.perf_counter()
        rows = tokens(corpus["text"],False)
        order = sorted(range(len(rows)),key=lambda i:len(rows[i]))
        matrix = np.empty((len(ids),model.config.hidden_size),dtype="float32")
        peak = rss()
        for offset in range(0,len(order),16):
            batch = order[offset:offset+16]
            matrix[batch] = forward([rows[i] for i in batch])
            peak = max(peak,rss())
        indexing = dict(seconds=time.perf_counter()-start,cpu=time.process_time()-cpu,peak_rss=peak,
                        truncated=sum(len(r)>limit for r in rows))
        del rows
        np.save(vectorfile,matrix)
    else:
        archived = json.loads((HERE/f"{key}_A.json").read_text())
        assert archived["model"] == name and archived["revision"] == rev and archived["limit"] == limit
        assert digest(vectorfile) == archived["vector_sha256"]
        matrix = np.load(vectorfile,allow_pickle=False)
    assert np.isfinite(matrix).all() and np.allclose(np.linalg.norm(matrix,axis=1),1,atol=1e-5)
    observations = {}
    samples = []
    peak = rss()
    cpu = time.process_time()
    for q in qids:
        for repeat in range(3 if half=="A" and q in qids[:24] else 1):
            start = time.perf_counter()
            row = tokens([queries[q]],True)
            vec = forward(row)[0]
            encoded = time.perf_counter()
            scores = matrix @ vec
            order = np.lexsort((ids,-scores))
            end = time.perf_counter()
            assert np.isfinite(scores).all()
            top = ids[order[:200]].tolist()
            if repeat:
                assert observations[q]["top"] == top
            observations[q] = dict(rank=int(np.flatnonzero(ids[order]==gold[q])[0]+1), top=top,
                                   tokens=len(row[0]),gold=gold[q])
            samples.append(dict(q=q,repeat=repeat,encode=encoded-start,search=end-encoded))
            peak=max(peak,rss())
    filenames = {p.name:p.stat().st_size for p in path.iterdir() if p.is_file()}
    record = dict(model=name, revision=rev, half=half, limit=limit, pool="CLS" if key=="bge" else "masked mean",
                  parameters=sum(w.numel() for w in model.parameters()), dimension=matrix.shape[1], files=filenames,
                  torch=torch.__version__, transformers=transformers.__version__, load=load_time, indexing=indexing,
                  query_peak_rss=peak, query_cpu=time.process_time()-cpu, vector_bytes=vectorfile.stat().st_size,
                  vector_sha256=digest(vectorfile), observations=observations, samples=samples)
    (HERE/f"{key}_{half}.json").write_text(json.dumps(record,separators=(",",":")),encoding="utf-8")
    print(key,half,len(observations),indexing,flush=True)

if __name__=="__main__":
    main(*sys.argv[1:])
