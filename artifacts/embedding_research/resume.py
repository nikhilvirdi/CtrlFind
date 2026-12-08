"""Continue the registered stages serially, preserving completed measurements."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

def run(script, *args, receipt=None):
    command = [sys.executable, "-B", "-X", "utf8", str(HERE/script), *args]
    print("Starting", script, *args, flush=True)
    if receipt is None:
        subprocess.run(command, cwd=ROOT, check=True)
    else:
        result = subprocess.run(command, cwd=ROOT, capture_output=True, check=True)
        (HERE/receipt).write_bytes(result.stdout)

def main():
    run("integrity.py", receipt="resume_integrity.json")
    assert json.loads((HERE/"resume_integrity.json").read_bytes()) == json.loads((HERE/"before.json").read_bytes())
    run("inputs.py")
    for model in ("e5","small","bge","mini","unix"):
        saved=HERE/f"{model}_A.json"
        if saved.exists():
            record=json.loads(saved.read_bytes())
            with (HERE/"local"/(record["revision"]+".npy")).open("rb") as f:
                assert hashlib.file_digest(f,"sha256").hexdigest()==record["vector_sha256"]
            assert len(record["observations"])==238
        else:
            run("benchmark.py", model, "A")
    run("compare.py", "A")
    winner=json.loads((HERE/"selection.json").read_bytes())["finalist"]
    for model in ("e5",winner):
        if not (HERE/f"{model}_B.json").exists():
            run("benchmark.py", model, "B")
    run("compare.py", "B")
    run("verify_finalist.py")
    run("integrity.py", receipt="after.json")
    run("validate.py", receipt="validation.json")
    with (HERE/"windows_tests.txt").open("wb") as log:
        rc=subprocess.run([sys.executable,"-B","-m","unittest","discover","-s","tests","-v"],
                          cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    rc.check_returncode()
    run("report.py", receipt="results.md")
    print("Measurements and validation finished", flush=True)

if __name__=="__main__":
    main()
