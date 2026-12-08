"""Export pip compatibility snapshots from the canonical uv lock."""
import argparse
from pathlib import Path
import subprocess


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    reports = (("requirements-demo.txt", ()), ("requirements.txt", ("--extra", "evaluation")))
    ok = True
    for filename, extra in reports:
        result = subprocess.check_output(
            ["uv", "--no-config", "export", "--locked", "--offline", "--no-dev", "--extra", "demo",
             "--no-emit-project", "--no-header", "--no-annotate", *extra],
            cwd=root, text=True, encoding="utf-8",
        )
        contents = ("# Generated from uv.lock by tools/export_requirements.py.\n"
                    "--index-url https://pypi.org/simple\n"
                    "--extra-index-url https://download.pytorch.org/whl/cpu\n"
                    "--require-hashes\n--only-binary :all:\n\n" + result)
        path = root / filename
        if args.check:
            if path.read_text(encoding="utf-8") != contents:
                print(f"{filename} differs from uv.lock")
                ok = False
        else:
            path.write_text(contents, encoding="utf-8", newline="\n")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
