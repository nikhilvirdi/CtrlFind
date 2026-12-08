"""Run each selected model's actual K50 in the validated restricted Phase B image."""
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pyarrow.parquet as pq

from compare import HERE, compare, read

def main():
    sys.path.insert(0,str(HERE.parent/"behavioral_evidence"))
    from docker_study import launcher
    sys.path.insert(0,str(HERE.parents[1]))
    from src import execute
    root=HERE.parents[1]
    plan=json.loads((HERE.parent/"verification_depth_v3_run/plan.json").read_text())
    phase=HERE.parent/"phase_b"
    image=(phase/"research_image_id.txt").read_text().strip()
    program=(HERE.parent/"behavioral_evidence/study.py").read_text()
    data=Path.home()/".cache/huggingface/hub/datasets--CoIR-Retrieval--apps/snapshots"/plan["dataset_revision"]
    source_hash=hashlib.sha256((root/"src/execute.py").read_bytes()).hexdigest()
    witnesses=json.loads((HERE.parent/"behavioral_evidence/plan.json").read_text())["known_incorrect"]
    for row in json.loads((HERE.parent/"behavioral_evidence/results.json").read_text())["rows"]:
        witnesses.setdefault(row["id"],[]).extend(row["confirmed_incorrect"])
    results={}
    orders={}
    for key in ("e5",read("selection.json")["finalist"]):
        run=read(key+"_B.json")
        ids={did for q in run["observations"].values() for did in q["top"][:50]}
        corpus,=data.glob("corpus/*.parquet")
        codes={r["_id"]:r["text"] for r in pq.read_table(corpus,columns=["_id","text"],
               filters=[("_id","in",list(ids))]).to_pylist()}
        rows=[]
        for q,r in run["observations"].items():
            meta=plan["rows"][q]
            rows.append(dict(id=q,ids=r["top"][:50],first=meta["example"],padding=meta["padding"],
                             provenance={},cases={arm:[] for arm in ("published","independent","oracle")}))
        payload=gzip.compress(json.dumps(dict(rows=rows,codes=codes,source_sha256=source_hash)).encode(),mtime=0)
        path=HERE/f"k50_{key}.jsonl"
        if not path.exists():
            tmp=path.with_suffix(".partial")
            with tmp.open("wb") as out:
                subprocess.run([*launcher.DOCKER,"run","-i",*launcher.ISOLATION,image,"python","-B","-X","utf8","-c",program],
                               input=payload,stdout=out,check=True)
            tmp.rename(path)
        observations=[json.loads(line) for line in path.read_text().splitlines()]
        assert observations[-1]["kind"]=="finish" and observations[0]["controller_fd_denied"]
        updated={}
        counts=dict(attempts=0, timeouts=0, infrastructure=0, gold_passes=0, gold_improved=0, known_wrong=0)
        times=[]
        for q,obs in zip(rows,observations[1:-1],strict=True):
            qid=q["id"]
            assert obs["qid"]==qid
            r=run["observations"][qid]
            first=obs["first"]
            verdicts=first["records"] if first else {}
            assert list(verdicts)==(q["ids"] if first else [])
            passed={did for did,it in verdicts.items() if it["status"]=="PASS"}
            ranked=sorted(r["top"],key=lambda did:did not in passed)
            after=ranked.index(r["gold"])+1 if r["gold"] in ranked else r["rank"]
            updated[qid]={"rank":after}
            counts["attempts"]+=len(verdicts)
            counts["timeouts"]+=sum(it["status"]=="TIMEOUT" for it in verdicts.values())
            counts["infrastructure"]+=sum(it["status"]=="INFRASTRUCTURE_ERROR" for it in verdicts.values())
            counts["gold_passes"]+=r["gold"] in passed
            counts["gold_improved"]+=after<r["rank"]
            counts["known_wrong"]+=len(set(witnesses.get(qid,[]))&passed)
            times.append(first["seconds"] if first else 0.)
        import numpy as np
        query_seconds={s["q"]:s["encode"]+s["search"] for s in run["samples"] if s["repeat"]==0}
        combined=np.array(times)+[query_seconds[q["id"]] for q in rows]
        orders[key]=updated
        results[key]=dict(counts=counts,verify_mean=float(np.mean(times)),verify_p95=float(np.percentile(times,95)),
                          composed_mean=float(combined.mean()),composed_p95=float(np.percentile(combined,95)),
                          container=observations[-1],rows=updated,post=compare(orders["e5"],updated),
                          change_from_semantic=compare(run["observations"],updated))
    (HERE/"end_to_end.json").write_text(json.dumps(results,indent=2),encoding="utf-8")

if __name__=="__main__":
    main()
