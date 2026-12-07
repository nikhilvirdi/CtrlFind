"""Create an allowlisted research image, run synthetic tests, then fixed-depth timing."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/phase_b"
LOCAL = ROOT / "artifacts/phase_b_local"
DOCKER = ["docker", "--context", "desktop-linux"]
IMAGE = "ctrlfind:phase-b-research"
ISOLATION = ["--rm", "--init", "--network", "none", "--read-only", "--user", "65534:65534",
             "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--memory", "4g",
             "--memory-swap", "4g", "--cpus", "12", "--cpuset-cpus", "0-11", "--pids-limit", "256",
             "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=512m,mode=1777", "-e", "HOME=/tmp",
             "-e", "OMP_NUM_THREADS=4", "-e", "OPENBLAS_NUM_THREADS=4", "-e", "MKL_NUM_THREADS=4",
             "-e", "HF_HUB_OFFLINE=1", "-e", "HF_DATASETS_OFFLINE=1",
             "-e", "HF_HUB_DISABLE_TELEMETRY=1", "-e", "GRADIO_ANALYTICS_ENABLED=false"]


def command(args, name, *, stdin=None, separate=False):
    destination = OUT / name
    print(f"Running {name}", flush=True)
    with destination.open("xb") as out:
        if separate:
            with destination.with_suffix(".stderr.txt").open("xb") as err:
                return subprocess.run(DOCKER + args, stdin=stdin, stdout=out, stderr=err, check=True, cwd=ROOT)
        return subprocess.run(DOCKER + args, stdout=out, stderr=subprocess.STDOUT, check=True, cwd=ROOT)


def build():
    context = LOCAL / "context"
    context.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(OUT / "Dockerfile", context / "Dockerfile")
    files = ["src/execute.py", "src/mteb_wrappers.py", "src/evaluation_output.py", "evaluate.py", "evaluate_versions.py",
             "artifacts/query_example_preprocessing.py", "artifacts/phase_b.py"]
    files.extend(path.relative_to(ROOT) for path in sorted((ROOT / "tests").glob("test_*.py")))
    for name in files:
        destination = context / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, destination)
    command(["build", "--progress", "plain", "-t", IMAGE, str(context)], "research_image_build.txt")
    command(["image", "inspect", IMAGE, "--format", "{{.Id}}"], "research_image_id.txt")


def validate():
    smoke = (
        "from pathlib import Path; import sys, os, gradio, torch, datasets; "
        "from src.execute import verify; "
        "assert set(p.name for p in Path('/app').iterdir()) == {'src','artifacts','demo.py','requirements-demo.txt'}; "
        "p=Path('/app/artifacts'); assert set(x.name for x in p.iterdir()) == {'versions'}; "
        "assert not Path('/var/run/docker.sock').exists(); "
        "assert verify(['print(1)', 'print(1); raise SystemExit(1)'], ('', '1'), workers=1)==[True,False]; "
        "print(sys.version, gradio.__version__, torch.__version__, datasets.__version__, os.getuid())"
    )
    command(["run", *ISOLATION, "ctrlfind:phase-b-local", "python", "-B", "-X", "utf8", "-c", smoke],
            "demo_image_smoke.txt")
    command(["run", *ISOLATION, IMAGE, "python", "-B", "-X", "utf8", "-m", "unittest",
             "discover", "-s", "tests", "-v"], "linux_regression.txt")


def run():
    with (LOCAL / "panel.json.gz").open("rb") as data:
        for k, rep in ((50, 1), (200, 1), (200, 2), (50, 2)):
            data.seek(0)
            command(["run", "-i", *ISOLATION, IMAGE, "python", "-B", "-X", "utf8", "artifacts/phase_b.py",
                     "run", str(k), str(rep)], f"r{rep}_K{k}.jsonl", stdin=data, separate=True)


def memory():
    mount = f"type=bind,src={LOCAL / 'memory'},dst=/inputs,readonly"
    with (OUT / "memory.py").open("rb") as script:
        for k in (50, 200):
            script.seek(0)
            command(["run", "-i", *ISOLATION, "--mount", mount, IMAGE, "python", "-B", "-X", "utf8",
                     "-", "/inputs", "--depth", str(k)], f"memory_K{k}.txt", stdin=script, separate=True)


def ui():
    script = """
from types import SimpleNamespace
from unittest.mock import patch
from urllib.request import urlopen
import numpy as np
from src.data import Apps

fixture = Apps(["d"], ["print(1)"], ["q"], ["Toy problem"], {"q": "d"})
model = SimpleNamespace(device="cpu", encode_docs=lambda docs: (np.ones((len(docs), 1)), 0))
with (patch("src.data.load_apps", return_value=fixture),
      patch("src.encoder.E5", return_value=model),
      patch("src.versions.VersionStore.exists", return_value=False)):
    from demo import build_ui, CSS
app, theme = build_ui()
try:
    app.launch(server_name="127.0.0.1", server_port=7860,
               theme=theme, css=CSS, prevent_thread_lock=True)
    with urlopen("http://127.0.0.1:7860/", timeout=10) as response:
        assert response.status == 200
        print("Synthetic Gradio startup: HTTP 200")
finally:
    app.close()
"""
    command(["run", *ISOLATION, "ctrlfind:phase-b-local", "python", "-B", "-X", "utf8", "-c", script],
            "demo_ui_smoke.txt")


def startup():
    script = """
import json, statistics, sys, tempfile, time
from src.execute import _run_candidate
samples = []
with tempfile.TemporaryDirectory() as cwd:
    for trial in range(110):
        started = time.perf_counter()
        result = _run_candidate([sys.executable, "-c", "pass"], input="", timeout=1, cwd=cwd)
        assert result.returncode == 0
        if trial >= 10:
            samples.append((time.perf_counter() - started) * 1000)
print(json.dumps({"total_samples": len(samples), "ms_mean": statistics.mean(samples),
                  "ms_p50": statistics.median(samples), "ms_p95": sorted(samples)[94],
                  "samples_ms": samples}))
"""
    command(["run", *ISOLATION, IMAGE, "python", "-B", "-X", "utf8", "-c", script],
            "startup_proxy.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "validate", "run", "memory", "ui", "startup"))
    action = parser.parse_args().mode
    {"build": build, "validate": validate, "run": run, "memory": memory, "ui": ui, "startup": startup}[action]()
