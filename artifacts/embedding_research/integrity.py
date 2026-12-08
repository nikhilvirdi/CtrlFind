"""Validate historical receipts without using held-out queries or relevance."""
import hashlib
import json
from pathlib import Path
import sys

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out.parent))
import phase_a_validation

def check():
    previous = phase_a_validation.integrity()
    manifests = {}
    for name in ("phase_b", "behavioral_evidence"):
        root = out.parent / name
        entries = json.loads((root / "artifact_sha256.json").read_text())
        for filename, receipt in entries.items():
            with (root / filename).open("rb") as stream:
                assert hashlib.file_digest(stream, "sha256").hexdigest() == receipt["sha256"], filename
        manifests[name] = len(entries)
    return {"v3": len(previous["frozen_and_v3"]["v3"]), "frozen": len(previous["frozen_and_v3"]["frozen"]["sha256"]),
            "step4": len(previous["step4"]), "step5": len(previous["step5"]), **manifests}

if __name__ == "__main__":
    print(json.dumps(check()))
