"""Inventory installed packages or query OSV using package names and versions only."""
from __future__ import annotations

import argparse
from importlib.metadata import distributions
import json
import re
import subprocess
import sys
from urllib.parse import quote
from urllib.request import Request, urlopen


def inventory(debian: bool) -> dict:
    components = []
    for dist in distributions():
        name = dist.metadata.get("Name")
        if name:
            key = re.sub(r"[-_.]+", "-", name).lower()
            components.append({"type": "library", "name": key, "version": dist.version,
                               "purl": f"pkg:pypi/{key}@{quote(dist.version, safe='.-')}"})
    if debian:
        package_format = "${binary:Package}\t${Version}\t${source:Package}\t${source:Version}\n"
        packages = subprocess.check_output(["dpkg-query", "-W", "-f", package_format], text=True)
        for row in packages.splitlines():
            binary, version, source, source_version = row.split("\t")
            components.append({"type": "library", "name": binary, "version": version,
                               "purl": f"pkg:deb/debian/{quote(binary, safe='.-')}@{quote(version, safe='.-')}?distro=trixie",
                               "properties": [{"name": "debian:source", "value": source},
                                              {"name": "debian:source-version", "value": source_version}]})
    return {"bomFormat": "CycloneDX", "specVersion": "1.5", "version": 1,
            "metadata": {"component": {"type": "application", "name": "CtrlFind runtime",
                                       "version": sys.version.split()[0]}},
            "components": sorted(components, key=lambda item: (item["purl"], item["version"]))}


def scan(bom: dict) -> dict:
    queries = {}
    for item in bom["components"]:
        if item["purl"].startswith("pkg:pypi/"):
            version = item["version"].split("+", 1)[0]
            queries[("PyPI", item["name"], version)] = None
        elif item["purl"].startswith("pkg:deb/debian/"):
            properties = {entry["name"]: entry["value"] for entry in item["properties"]}
            queries[("Debian:13", properties["debian:source"], properties["debian:source-version"])] = None
    keys = sorted(queries)
    findings = []
    for start in range(0, len(keys), 100):
        batch = keys[start:start + 100]
        payload = {"queries": [{"package": {"ecosystem": ecosystem, "name": name}, "version": version}
                               for ecosystem, name, version in batch]}
        request = Request("https://api.osv.dev/v1/querybatch", data=json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=30) as result:
            answers = json.load(result)["results"]
        for key, answer in zip(batch, answers, strict=True):
            if answer.get("next_page_token"):
                raise ValueError("Incomplete OSV results. Scan this package separately.")
            if answer.get("vulns"):
                ecosystem, name, version = key
                findings.append({"ecosystem": ecosystem, "name": name, "version": version,
                                 "advisories": sorted(row["id"] for row in answer["vulns"])})
    return {"database": "OSV", "queries": len(keys), "affected": findings}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inventory", "scan"))
    parser.add_argument("--debian", action="store_true", help="Include Debian 13 source packages")
    parser.add_argument("--bom", type=argparse.FileType("r"), help="Read a collected inventory for scanning")
    args = parser.parse_args()
    try:
        bom = json.load(args.bom) if args.bom else inventory(args.debian)
        data = scan(bom) if args.command == "scan" else bom
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        print(f"Inventory or advisory lookup unavailable: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(data, indent=2))
    return 1 if data.get("affected") else 0


if __name__ == "__main__":
    raise SystemExit(main())
