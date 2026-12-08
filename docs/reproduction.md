# Historical evidence and fresh runs

The [research report](research.md) presents the scientific findings. The [private evidence map](research-evidence.md) connects its study references to the original archive and preserves their historical filenames.

The current tools distinguish historical score inspection, archive validation, archive-only ranking replay, and live evaluation. A fresh evaluation reserves an explicit run directory before loading benchmark data or initializing the model. It records the complete protocol and keeps the embedding cache, verdict checkpoint and results beside that protocol.

```sh
python -B -X utf8 evaluate.py --mode inspect --archive-root /private/ctrlfind/artifacts
python -B -X utf8 tools/research_archive.py verify --archive-root /private/ctrlfind/artifacts
python -B -X utf8 evaluate.py --mode replay --replicate 1 --archive-root /private/ctrlfind/artifacts
python -B -X utf8 evaluate.py --mode training --policy similarity --run-dir artifacts/evaluation_runs/training-01
```

The archive root is optional when the canonical private evidence is provisioned at the repository's `artifacts/` path. The first command authenticates the historical aggregate. Both replay replicates verify the plan, the ledger, and the stored ranking order before reconstructing metrics. They use training evidence and no model or candidate processes. The current verifier did not produce the frozen **19.96 NDCG@10 and 19.05 MRR@10**. Historical score inspection cannot substitute for a new evaluation.

Use `--resume` only with a previously bound incomplete run. The same protocol must match exactly, including dataset partition and revision, corpus and query ordering, judgments, E5 and tokenizer, implementation bytes, worker image, runtime dependencies, and verification policy. Candidate checkpoints additionally bind both sides of each fixture, candidate IDs and source bodies, output comparison, timeout and worker settings. Cache identity and checkpoint receipts detect incompatible or corrupted local state. They assume a trusted run directory and provide no signature against a writer controlling the directory.

Fresh directories use exclusive creation. An exclusive lock protects the whole attempt. A finished result blocks resume. Incomplete reported attempts are stored in separate `interrupted-N.json` files. A crash may leave a bound protocol without a final result, or a reserved directory without a protocol if it occurred earlier. Start a new run when no protocol was saved. Reports publish complete bytes without replacing an existing destination. Run files may contain corpus-linked ranks and IDs and belong in the private output area.

## Archive verification

`tools/research_archive.py verify` authenticates seven manifests and validates their 137 named entries. An absent manifest or entry is reported separately from a checksum mismatch. Strict validation returns exit 2 for unavailable private material. CI may explicitly allow unavailable inputs. Invalid receipts or mismatched bytes return exit 1. The optional `--checkout-eol` recognizes the Git LF checkout form of two frozen CRLF aggregate receipts after checking the byte-normalized copy against the original SHA-256. It reports those separately and writes nothing. Use the canonical stored bytes for historical replay and score inspection. The intentionally sealed mixed-partition query checksum remains outside this validator.

`python -B tools/check_sources.py` compiles each distinct materialized path once. The archived embedding validator counted its own tracked scripts twice, and its old footer remains preserved.

## Historical reproduction index

All training studies used the pinned CoIR revision `f22508f96b7a36c2415181ed8bb76f76e04ae2d5` where a source pin is recorded. E5 used `f52bf8ec8c7124536f0efb74aca902b2995e5bcd` in the pinned studies. Use the per-study receipt for exact packages, corpus ordering, CPU threads and files. These paths refer to the private research archive and original filenames.

| Study | Source and inputs | Verified method and limit |
| --- | --- | --- |
| Frozen AppsRetrieval | Evidence committed at `0586e97`. `baseline_frozen.json`, `appsretrieval_results.json`, `exec_results.jsonl`, `doc_ids.npy`, `emb_cache.npz`. MTEB 2.21.7 recorded. | Use the score-inspection command. All five canonical bytes match the frozen manifest. This review does not reproduce the historical held-out run or read its query and relevance records. |
| Execution correctness and contributor audits | `9a926ec` baseline and the archived training ledgers including `train_verification_audit.json`. Consult corresponding verifier receipts for interpreter and timeout configuration. | Historical context only. Preserve the earlier comparison modes and cache availability. Running historical collection again requires authorization and the original inputs in a fresh private directory. |
| Retrieval consistency and query representations | `f0c72b8` evidence, `dev_stdin_full_baseline.json`, `dev_stdin_query_repr_run/` and `dev_stdin_latency_amendment_run/`. Check the registered model, tokenizer, split and thread settings. | Read saved training ranks and latency receipts. The window method stopped before confirmation. Do not replay the historical token census as part of this workflow. |
| Shared verification depths | Collection machine receipt records `d331de4`. Archival scripts and corrected post-stop audit at `a617733`. Inputs under `verification_depth_v3_run/`. | Run both archive-only replay replicates through the current evaluator. The original closing script stopped. The independent replay checks exact stored rank order. Reconstructing the original validator needs its Windows runtime, identical verifier source bytes and the literal registration and stop headings. |
| Version retrieval | Verifier lineage `352cc1c`. Stored results at `0ec6b1e`, replay scripts at `1e542d9`, receipts under `step4_version_run/`. Windows CPython 3.13.13 with four Torch threads for indexing. | Archive integrity checked. Historical scripts require their source fingerprints, manifest and before-state inputs. The mixed-partition query shard was not opened to resolve a legacy checksum. |
| Standalone adaptive verification | Evidence at `380b09d`, `step5_adapt_run/`, `step5_adapt_final_replay/` and preflight receipts. | Archived run outputs match the release manifest. Exact intermediate source reconstruction remains limited by the fingerprints below. Reproduction cannot imply standalone policy acceptance. |
| Windows reliability and Linux execution performance | `5c7735c`, `bcd22ca`, `009ab9a`, and `phase_b/`. Linux CPython 3.11.18 and MTEB 2.21.0 in the image recorded at `phase_b/research_image_id.txt`. | Hash verification on retained evidence. The recorded image is a private historical artifact. The new build does not reproduce the old benchmark latency. |
| Behavioral evidence and alternate E5 experiments | `0016d0e` and `22c1d64`, with `behavioral_evidence/` and `embedding_research/`. The latter's `inputs.json` and registration pin all five model snapshots. | Hash verification on evidence. Historical rescorers and collectors retain working-directory and environment assumptions. The old embedding collection guide writes alongside evidence and must be used only in disposable staging with selectively provisioned inputs. |

Stage historical source without copying archived results:

```sh
python -B tools/research_archive.py stage-source --revision a617733 --run-dir /private/ctrlfind/repro-v3-01
python -B tools/research_archive.py source-fingerprints --archive-root /private/ctrlfind/artifacts
```

The staging command requires a new private path outside the repository. It writes the full commit identifier and the source bytes stored by Git. Reconstitute CRLF where a receipt requires it and verify the expected digest before executing any historical validator. Mount or copy only approved inputs into disposable staging, never old output ledgers when collecting independent results. The legacy finalist script does not authenticate verdict reuse comprehensively enough for fresh evaluation. Retain it for historical study, and use the current manifest-bound run directory for new policy measurements. Do not publish staged content.

The fingerprint query compares Git and reflog source revisions and LF/CRLF and BOM variants. Two standalone receipts repeat the same unresolved Windows runner and verifier digests, but record different reranker digests. The seven unresolved receipt references map to five unique digests. The archived data remains available for checksum validation, while byte-exact reconstruction of that intermediate implementation remains incomplete.
