# CtrlFind provisional source distribution

CtrlFind uses CPU E5-base-v2 embeddings to retrieve Python snippets and can rerank them using a supplied example. The source uses Python 3.11–3.13 on Linux x86-64 and Windows AMD64. The Python environment is locked with uv 0.13.9. See `LICENSE-SCOPE.tsv` and `NOTICE` for the licensing scope, and [third-party notices](third-party-notices.md) for external assets. This local package is prepared for review before release.

## Install and check with synthetic inputs

From the distribution root, install the extras used by the regression suite and run the authored-input checks. On Windows, select the reviewed CPython 3.13.18 December build with OpenSSL 3.5.10 through `uv sync --python <interpreter-path>`. Verify its downloaded archive against the digest published with the release. [Reviewed interpreter release](https://github.com/astral-sh/python-build-standalone/releases/tag/20261201)

```sh
uv --no-config sync --locked --no-build --extra evaluation --extra demo --group research
uv run --no-sync python -B -X utf8 -m unittest discover -s tests -q
uv run --no-sync python -B -X utf8 tools/synthetic_smoke.py
```

Use the `demo` extra for the Gradio interface. Supply any required dataset and model assets separately under their applicable terms. The included Docker recipes support local use. Candidate execution is intended for a controlled offline worker and is outside the supported scope of public deployment.

Historical benchmark reproduction requires separately provisioned private evidence and its recorded environment. The synthetic checks use authored inputs. They do not access benchmark datasets or reproduce published scores. [System overview](system.md) · [Research findings](research.md)
