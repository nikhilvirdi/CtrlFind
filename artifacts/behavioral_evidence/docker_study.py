"""Reuse the Phase B image and its runtime restrictions."""

import argparse
import importlib.util
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
path = HERE.parent / "phase_b/run_docker.py"
spec = importlib.util.spec_from_file_location("phase_b_launcher", path)
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("study", "tests", "regression"))
    mode = cli.parse_args().mode
    image = (HERE.parent / "phase_b/research_image_id.txt").read_text().strip()
    args = [*launcher.DOCKER, "run", "-i", *launcher.ISOLATION, image, "python", "-B", "-X", "utf8"]
    if mode == "study":
        args.extend(["-c", (HERE / "study.py").read_text(encoding="utf-8")])
        with ((HERE / "local/panel.json.gz").open("rb") as source,
              (HERE / "observations.jsonl").open("xb") as out,
              (HERE / "runtime.stderr.txt").open("xb") as err):
            subprocess.run(args, stdin=source, stdout=out, stderr=err, check=True)
    elif mode == "tests":
        text = (HERE / "study.py").read_text(encoding="utf-8")
        test = (HERE / "test_study.py").read_text(encoding="utf-8")
        args.extend(["-c", "import sys, types\n"
                     f"module = types.ModuleType('study'); sys.modules['study'] = module\n"
                     f"exec({text!r}, module.__dict__)\n" + test])
        with (HERE / "linux_targeted.txt").open("xb") as out:
            subprocess.run(args, stdout=out, stderr=subprocess.STDOUT, check=True)
    else:
        args.extend(["-m", "unittest", "discover", "-s", "tests", "-v"])
        with (HERE / "linux_regression.txt").open("xb") as out:
            subprocess.run(args, stdout=out, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    main()
