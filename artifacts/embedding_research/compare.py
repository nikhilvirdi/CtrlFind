"""Calculate paired retrieval effects and lock the finalist before opening half B."""
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
KEYS = ("e5","small","bge","mini","unix")
METRICS = ("NDCG10","MRR10","R10","R50","R100","R200")

def read(name):
    return json.loads((HERE/name).read_text(encoding="utf-8"))

def values(rank):
    return [100/math.log2(rank+1) if rank<=10 else 0,100/rank if rank<=10 else 0,
            *[100*(rank<=k) for k in (10,50,100,200)]]

def compare(base, rows):
    qids = list(base)
    assert set(qids)==set(rows)
    a = np.array([base[q]["rank"] for q in qids])
    b = np.array([rows[q]["rank"] for q in qids])
    control = np.array([values(r) for r in a])
    alt = np.array([values(r) for r in b])
    changes = alt-control
    samples=np.random.default_rng(20261208).integers(0,len(b),(10000,len(b)))
    intervals=np.percentile(changes[samples].mean(1),[2.5,97.5],axis=0).T
    return dict(metrics=dict(zip(METRICS,alt.mean(0))),delta=dict(zip(METRICS,changes.mean(0))),
                relative_pct=dict(zip(METRICS,100*changes.mean(0)/np.maximum(control.mean(0),1e-10))),
                ci95=dict(zip(METRICS,intervals.tolist())),n=len(qids), gains=int(sum(b<a)),
                losses=int(sum(b>a)),ties=int(sum(b==a)),rank_hist=np.histogram(b,[1,2,11,51,101,201,8766])[0].tolist(),
                extremes=[(qids[i],int(a[i]),int(b[i])) for i in (np.argmax(a-b),np.argmin(a-b))])

def timing(run):
    first=[s for s in run["samples"] if s["repeat"]==0]
    a=np.array([[s["encode"],s["search"],s["encode"]+s["search"]] for s in first])
    reps=[[s["encode"]+s["search"] for s in run["samples"] if s["repeat"]==i and s["q"] in list(run["observations"])[:24]]
          for i in range(3)]
    return dict(mean=a.mean(0).tolist(),p50=np.median(a,0).tolist(),p95=np.percentile(a,95,axis=0).tolist(),
                repetition_means=[float(np.mean(t)) for t in reps if t])

def main(half):
    keys = KEYS if half=="A" else ("e5",read("selection.json")["finalist"])
    runs = {k:read(f"{k}_{half}.json") for k in keys}
    baseline=runs["e5"]
    results={}
    for k,r in runs.items():
        rows=r["observations"]
        out=compare(baseline["observations"],rows)
        out["timing"]=timing(r)
        out["truncated_queries"]=sum(x["tokens"]>r["limit"] for x in rows.values())
        if half=="A":
            out["gates"]=[out["delta"]["R50"]>=3,out["ci95"]["R50"][0]>0,out["delta"]["NDCG10"]>=0,
                         out["timing"]["mean"][2]<=1.25*timing(baseline)["mean"][2],
                         max(r["query_peak_rss"],r["indexing"]["peak_rss"])<=4*1024**3,
                         r["indexing"]["seconds"]<=1.5*baseline["indexing"]["seconds"]]
            out["gates"] = list(map(bool, out["gates"]))
        results[k]=out
    if half=="A":
        eligible=[k for k in KEYS[1:] if all(results[k]["gates"])]
        finalist=max(eligible or KEYS[1:],key=lambda k:(results[k]["metrics"]["R50"],
                     results[k]["metrics"]["NDCG10"],-results[k]["timing"]["mean"][2]))
        target=HERE/"selection.json"
        lock={"eligible":eligible,"finalist":finalist}
        if target.exists():
            assert read(target.name)==lock
        else:
            target.write_text(json.dumps(lock),encoding="utf-8")
    (HERE/f"summary_{half}.json").write_text(json.dumps(results,indent=2),encoding="utf-8")

if __name__=="__main__":
    main(sys.argv[1])
