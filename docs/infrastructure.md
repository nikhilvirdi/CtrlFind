# Installation and engineering validation

## Environment

Use **uv 0.13.9** and the checked `uv.lock`. The environment matrix pins x86-64 Linux to CPython **3.11.18** and AMD64 Windows to **3.13.18**. Windows **3.13.13** was also exercised for historical compatibility. The lock resolves Python 3.11–3.13 for those architectures. Python 3.12 and other OS/architecture combinations remain outside the tested matrix.

```sh
uv --no-config sync --locked --no-build --no-dev --python CPYTHON_PATH
uv --no-config sync --locked --no-build --no-dev --extra evaluation
uv --no-config sync --locked --no-build --no-dev --extra demo
uv --no-config sync --locked --no-build --extra evaluation --extra demo --group research
uv pip check
```

Use the reviewed interpreter path. On Windows, use the `20261201` CPython 3.13.18 AMD64 install-only distribution. Its archive SHA-256 is `f8d22ea1ca7274e0f48910911c0082b5b0562b1dd254d1aafa56887a2b4eee10`, and Python must report OpenSSL 3.5.10. The CI workflow checks both. Avoid deeply nested Windows environment paths, which can prevent Transformers from discovering modules. The Linux evaluation controller validated the `20261201` CPython 3.11.18 x86-64 install-only distribution with archive SHA-256 `5d3be3d499b5b68b95f06e310a1d79fddaad5012b0b657f292e649bda355b749`. The restricted worker separately uses the pinned official CPython base with the Debian security overlay. [Reviewed interpreter release](https://github.com/astral-sh/python-build-standalone/releases/tag/20261201)

The base installs CPU Torch, NumPy, PyArrow, Hugging Face Hub, and Sentence Transformers. Evaluation adds MTEB **2.21.0**. The demo adds Gradio and Pygments. The research group adds the Datasets client. The development group adds Ruff. The locked encoder uses Torch **2.15.0+cpu**, Sentence Transformers **6.3.0**, Tokenizers **0.23.3**, and platform-specific Transformers **5.24.0 Windows / 5.24.1 Linux**. NumPy is **2.4.6** for Python 3.11 and **2.5.5** for 3.12–3.13. Torch alone uses the explicit PyTorch CPU registry. Remaining dependencies use PyPI. The lock records registry URLs and wheel hashes. Compatibility requirements are generated from the lock by `python tools/export_requirements.py`; `--check` validates them without writes.

The previous requirements were unpinned for most runtime dependencies. Establishing the first lock resolves some previously floating transitives to new versions. Evaluation now fingerprints the installed distribution versions and lock digest, in addition to the encoder and data identities. Later dependency changes require a new protocol identity. Archived results retain their original runtime requirements, including MTEB **2.21.7** for the frozen aggregate.

Provision E5-base-v2 from revision `f52bf8ec8c7124536f0efb74aca902b2995e5bcd` in the local Hugging Face cache, then set `HF_HUB_OFFLINE=1` for authored-input smoke tests. The controller's CoIR revision is pinned separately. No generic test or CI job needs dataset provisioning. Use `python -B -X utf8 tools/synthetic_smoke.py --real-encoder` only when the pinned model is already available.

## Container build and execution

```sh
docker build --platform linux/amd64 --target worker --tag ctrlfind-worker:local .
docker build --platform linux/amd64 --target demo --tag ctrlfind-demo:local .
docker image inspect --format '{{.Id}}' ctrlfind-worker:local
uv run --no-sync python -B -X utf8 tools/synthetic_smoke.py --worker-image IMAGE_ID
```

Both targets use the pinned official CPython image, apt package versions and hashes in `debian-security.lock`, and an allowlisted build context. The build checks each modified Debian package against both signed APT metadata and its recorded SHA-256. If the upstream repository retires a pinned version, the build fails. Preserve the verified packages or use the dated Debian archive with the same digests before registering a benchmark. The verified uv builder is mounted only during build steps. Installed pip 24.0, setuptools, and wheel inherited from the base are removed from the runtime environment. Some required Python dependencies may install their own locked setuptools into the demo environment.

The worker has no ML packages, datasets, archive, or controller source. Its default interpreter is the checksum-pinned December CPython 3.11.18 build, with OpenSSL 3.5.10, Expat 2.11.0 and SQLite 3.54.1. The worker build removes its installed package tools. The controller gives each candidate a separate container with no external network or host mounts and a fixed share of the wave budget. Keep the evaluation controller in the host environment. The demo has no worker socket and runs similarity only in its container. Bind a local demonstration to host loopback and provision assets separately. [Execution security](execution-security.md) · [Distribution review](distribution.md)

## Automated and local checks

```sh
uv run --no-sync ruff check src tests tools evaluate.py evaluate_versions.py demo.py index.py versions.py
uv run --no-sync python -B -X utf8 -m unittest discover -s tests -v
python -B -X utf8 tools/check_sources.py
python -B -X utf8 tools/research_archive.py verify
git diff --check
```

The workflow uses pinned actions and read-only repository permissions. Sparse checkout excludes research ledgers, fixtures and model artifacts. Tests use authored inputs. The Linux container job builds and exercises both targets and runs the OSV image scan. The Windows job includes Job Object tests. Linux tests cover process groups. Compilation counts distinct materialized Python paths. A public checkout may lack private receipts. CI reports them as unavailable and fails on mismatched evidence that is present. Private archive validation requires every receipt by default. Hosted CI execution is a separate check from local validation.

Generate a lock SBOM with `uv export --locked --format cyclonedx1.5`. Use `python -B tools/supply_chain.py inventory` for installed Python distributions, adding `--debian` inside a Debian image. To scan a saved inventory, use `python -B tools/supply_chain.py scan --bom path/to/inventory.json`. The tool sends only package names and versions to OSV. It reports an advisory match with exit 1 and an unavailable scan with exit 2. Primary package metadata and OSV coverage do not account for every vendored binary, OS feature, or host runtime. Keep license notices and the private archive separate from BOM transport.

## Vulnerability handling

The previously installed Windows pip **26.0.1** is affected by archive format confusion, an untrusted installation path, entry-point path handling, and double-encoded package URL handling. The fixed versions for the four reports are **26.1**, **26.1**, **26.1.2**, and **26.2**, respectively. These reports concern provisioning with pip. The new clean environments provision with uv and have no installed pip. The earlier development environment was left in place. If using the generated pip exports, use pip **26.2 or later** in a separately reviewed environment. [CVE-2026-3219](https://github.com/advisories/GHSA-58qw-9mgm-455v) · [CVE-2026-6357](https://github.com/advisories/GHSA-jp4c-xjxw-mgf9) · [CVE-2026-8643](https://github.com/advisories/GHSA-wf93-45jw-7689) · [CVE-2026-13346](https://github.com/advisories/GHSA-qwm4-qh6w-59xr)

The earlier uv-managed Windows build linked OpenSSL **3.5.9**. The checksum-pinned December rebuild reports **3.5.10**, which fixes the upstream issue set including CVE-2026-35190 and CVE-2026-121482. This is a runtime rebuild at the same Python patch version. Python dependency pins remain unchanged. Windows still reports bundled Expat **2.9.0**, with residual upstream issues. Use authored or trusted inputs for Windows compatibility checks. The selected benchmark controller and candidate worker are Linux. [CPython security release](https://blog.python.org/2026/10/python-3152-31410-31318-31216-31118/) · [OpenSSL 3.5 release notes](https://www.openssl-library.org/news/openssl-3.5-notes/) · [Expat releases](https://github.com/libexpat/libexpat/releases)

The initial pinned base had Debian advisory matches for system packages. The runtime build targets glibc **2.41-12+deb13u6**, OpenSSL **3.5.10-1~deb13u1**, zstd **1.5.7+dfsg-1+deb13u1**, and shadow **1:4.17.4-2+deb13u1** with signed and hash-checked Debian packages. These libraries can matter during controller-side TLS and compression or when executing code that uses system libraries. The offline worker's network and privilege controls limit several exposure paths. Residual distro advisories require triage before public distribution. An advisory match is not a finding that the application exposes its vulnerable operation. [glibc tracker](https://security-tracker.debian.org/tracker/source-package/glibc) · [OpenSSL DSA](https://security-tracker.debian.org/tracker/DSA-6682-1) · [zstd DSA](https://security-tracker.debian.org/tracker/DSA-6657-1) · [shadow DSA](https://security-tracker.debian.org/tracker/DSA-6661-1)

## Local validation record

Validated on 9 December 2026 using separately installed Python environments and authored inputs. The Windows dependency check accepted 83 installed distributions with all validation extras and 47 in the core-only environment. The core environment generated a 768-dimensional CPU embedding without MTEB or Gradio installed. The suites for CPython 3.13.18 and 3.13.13 each passed 95 tests with 3 platform skips. Both also passed synthetic retrieval using the provisioned E5 revision in offline mode. The 3.13.18 rerun used a source-only snapshot. The Linux suite in the locked CPython 3.11.18 image passed 80 tests with 18 platform skips from a source-only snapshot and passed the synthetic evaluation and cache check. Ruff, compilation of 89 distinct files, generated requirements, and Git whitespace checks passed with exit 0. The hosted workflow has yet to run.

The tested `uv.lock` SHA-256 was `5799328557959cbd5e056860626508733d9730e9ca20592b8191447bb8bf0e9a`. The Debian package lock SHA-256 was `6eff643befc440420c544e3517791389bcdc1d907229104e0aebbbec2b5926b5`.

The local worker built as `sha256:1d13c09e518d9d9344f978b392e2dac2f4c947df0fac45cc694ad6f5f4b5410c`. Its resource and isolation probes passed, and fresh and checkpoint-reused synthetic K50 verdicts produced identical rankings. The local demo built as `sha256:8a0d71f5017a86b28a3c3df05277d6f315f91c41b8ec585233d7f2c70c255db1` and served HTTP 200 with an authored document and a stub encoder on container loopback. Both final smoke checks exited 0. Image creation timestamps and attestations may change an image ID across equivalent builds.

Running the full checks alongside multi-gigabyte image exports produced Windows candidate timeouts in some test attempts. The worker launcher also hit its existing 15-second Docker creation limit, leaving never-started containers when the daemon created them before the client recorded an ID. The affected checks passed after the builds finished. Keep image export and timed verification separate. Provisioned Docker capacity and cleanup after a creation interruption remain operational prerequisites.

The OSV scans returned 0 matches for 83 Windows and 81 Linux Python package identities, both with exit 0. After updating the Debian packages, the demo went from 104 to 77 advisory records. The worker and demo share the same 77 residual Debian records across 19 source packages. Both image scans returned exit 1. Debian listed 49 as open without assigned urgency, 26 as open and unimportant, and 2 as undetermined, with no fixed trixie version recorded for those entries. Usual application paths can reach libc, compression and SQLite libraries. The offline worker also allows candidates to invoke installed utilities subject to its process, filesystem, network and privilege controls. Keep the inventory and advisory report for the specific reviewed image and review applicable residual issues before distribution. [Debian Security Tracker](https://security-tracker.debian.org/tracker/)

Strict archive verification passed all 137 recorded entries. Inspection reported historical NDCG@10 **19.96** and MRR@10 **19.05**, and archive-only replay reproduced the stored rankings for both 477-query training replicates. These checks exited 0. The mixed-partition query data stayed sealed.
