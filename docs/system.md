# System overview

![CtrlFind architecture](architecture.svg)

## Retrieval and indexing

`index.py` builds the CPU embedding index. `versions.py` manages the training version store and `src/versions.py` validates content-addressed objects and snapshot manifests. `src/encoder.py` uses E5-base-v2 to encode `query: ` and `passage: ` representations at a 512-token limit. Embeddings are normalized, and compatible cached vectors can be reused by formatted content. `src/evolution.py` exposes snapshot and version-union search. The union distinguishes logical document IDs and body hashes, so an unchanged body within one logical document can belong to several snapshots without occupying several rows.

`src/ranking.py` orders finite similarity scores deterministically and computes NDCG, reciprocal rank and recall. Evaluation sorts exact ties by document ID, with body hash for version-union entries. The version evaluator also reports a separate newest-version comparison using rounded similarity scores.

## Verification and evaluation

With verification enabled, K50 is the default. K200 is an explicit option. Experimental adaptive verification evaluates a completed top-50 wave and extends through rank 200 only when none passes. The statement stays intact for example extraction. The first supported stdin/stdout example supplies the fixture, and a pass requires exit status zero and matching normalized stdout. Eligible numeric outputs ignore trailing line padding. Passers rank first, and each group retains its original similarity order. An example pass gives evidence for the observed input, and it can cause a relevance regression.

`evaluate.py` supports historical aggregate inspection, archive-only replay and explicit live evaluation. `evaluate_versions.py` reads the training version store and evaluates version-aware policies. Live runs require an explicit output directory and use bound protocol, cache and checkpoint identities. Reuse requires compatible data ordering, fixtures, candidate bodies, worker and runtime settings. Exact pass/fail waves can be reused. Timeouts, output limits, and incomplete infrastructure outcomes are reported separately. Held-out access requires explicit preparation and authorization.

## Deployment boundaries

`demo.py` defaults to similarity-only operation. The containerized demo serves similarity only and should be bound to host loopback. A local host demonstration can use a reviewed worker image with explicit opt-in. The offline evaluation controller retains relevance and expected stdout. Its worker receives source, sample stdin and execution settings in a restricted Linux container with no external network or host mounts. Each candidate uses a fresh interpreter and temporary working directory with bounded I/O. The container shares a resource envelope and kernel across candidates. Public candidate execution and complete adversarial isolation are outside the supported scope.

## Repository layout

| Location | Purpose |
| --- | --- |
| `src/` | Retrieval, indexing, execution boundaries, caches and result state |
| Root Python files | Index, version and evaluation entry points and the local demo |
| `tests/` | Authored regression fixtures and platform containment checks |
| `tools/` | Integrity, reproduction, dependency inventory and source packaging utilities |
| `docs/` | Research, implementation, operational and licensing documentation |
| `release/` | Exact approved source-export membership and hashes |
| `artifacts/` | Original private evidence and historical implementations, with generated runs separate within `evaluation_runs/` |
| `.github/`, `Dockerfile`, `uv.lock` | Validation and build infrastructure |

The source export includes reviewed source, configuration, authored tests and research prose. Historical implementations and evidence keep their original paths so manifests and source fingerprints remain usable. Their disposition is independent of the public export. [Research findings](research.md) · [Source installation](source-distribution.md) · [Third-party notices](third-party-notices.md)
