"""Record training split identity and pinned model input checksums."""
import hashlib
import json
from pathlib import Path
import platform
import sys

import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
hub=Path.home()/".cache/huggingface/hub"
plan=json.loads((HERE.parent/"verification_depth_v3_run/plan.json").read_text())
ids=plan["halves"]
src=hub/"datasets--CoIR-Retrieval--apps/snapshots"/plan["dataset_revision"]
queryfile,=src.glob("queries/*.parquet")
rows=pq.read_table(queryfile,columns=["_id","text"],filters=[("partition","=","train"),("_id","in",ids["A"]+ids["B"])]).to_pylist()
norm={r["_id"]:hashlib.sha256(" ".join(r["text"].split()).casefold().encode()).hexdigest() for r in rows}
overlap=set(norm[q] for q in ids["A"]) & set(norm[q] for q in ids["B"])
from benchmark import MODELS
models={}
for key,(name,rev,limit) in MODELS.items():
    local=HERE/"local"/rev
    downloaded=local.exists()
    path=local if downloaded else hub/("models--"+name.replace("/","--"))/"snapshots"/rev
    files={}
    for p in sorted(path.iterdir()):
        if p.is_file() and (p.suffix in (".json",".safetensors") or p.name in ("vocab.txt","merges.txt","pytorch_model.bin")):
            with p.open("rb") as f:
                files[p.name]={"bytes":p.stat().st_size,"sha256":hashlib.file_digest(f,"sha256").hexdigest()}
    models[key]=dict(model=name,revision=rev,files=files,downloaded_bytes=sum(r["bytes"] for r in files.values()) if downloaded else 0)
result=dict(halves=ids,overlapping_query_digests=sorted(overlap),models=models,
            cpu=platform.processor(),platform=platform.platform(),python=sys.version,
            corpus=plan["full_corpus"]["parquet_sha256"])
(HERE/"inputs.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
