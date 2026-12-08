"""Compile each Python file once without modifying the checkout."""
import subprocess
from pathlib import Path


def main() -> None:
    entries = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z", "--", "*.py"]
    ).decode("utf-8").split("\0")
    paths = {Path(path) for path in entries if path}
    files = sorted(path for path in paths if path.is_file())
    for path in files:
        compile(path.read_bytes(), str(path), "exec")
    print(f"Compiled {len(files)} distinct Python files")
    if len(files) != len(paths):
        print(f"Source files absent from checkout: {len(paths) - len(files)}")


if __name__ == "__main__":
    main()
