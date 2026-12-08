"""Recompute scores and verify rank identities and source integrity on training IDs."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from compare import HERE, KEYS, compare, read

def main():
    root=HERE.parents[1]
    plan=json.loads((HERE.parent/"verification_depth_v3_run/plan.json").read_text())
    locked=read("selection.json")
    cutoff_replay={}
    for half,keys in (("A",KEYS),("B",("e5",locked["finalist"]))):
        baseline=read(f"e5_{half}.json")["observations"]
        cutoff_replay[half]={str(k):sum((r["rank"]<=k)!=(plan["rows"][q]["rank"]<=k)
                                       for q,r in baseline.items()) for k in (10,50,100,200)}
        for key in keys:
            run=read(f"{key}_{half}.json")
            rows=run["observations"]
            assert list(rows)==plan["halves"][half]
            for q,row in rows.items():
                assert len(set(row["top"]))==200
                assert (row["gold"] in row["top"])==(row["rank"]<=200)
                if row["rank"]<=200:
                    assert row["top"][row["rank"]-1]==row["gold"]
            scores=compare(baseline,rows)
            assert scores["metrics"]==read(f"summary_{half}.json")[key]["metrics"]
            assert scores["ci95"]==read(f"summary_{half}.json")[key]["ci95"]
            with (HERE/"local"/(run["revision"]+".npy")).open("rb") as f:
                assert hashlib.file_digest(f,"sha256").hexdigest()==run["vector_sha256"]
    docs=read("inputs.json")
    assert docs["halves"]==plan["halves"]
    assert read("after.json")==read("before.json")
    files=subprocess.check_output(["git","ls-files","-z","--","*.py"],cwd=root).decode().strip("\0").split("\0")
    code=[root/f for f in files]+list(HERE.glob("*.py"))
    for path in code:
        compile(path.read_bytes(),str(path),"exec")
    print(json.dumps(dict(python_files_compiled=len(code),historical_E5_cutoff_changes=cutoff_replay,
                          recomputed=True,hashes=read("after.json"),cross_half_query_duplicates=docs["overlapping_query_digests"])))

if __name__=="__main__":
    main()
