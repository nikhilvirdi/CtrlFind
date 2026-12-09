# Evaluation protocol

See the [system overview](system.md) for the component boundaries and the [research report](research.md) for the populations and interpretation of historical measurements.

The [engineering freeze](evaluation-freeze.md) records the reviewed runtime and the unresolved shared-wave interference gate for a future benchmark registration.

The evaluator uses CPU E5-base-v2 at revision `f52bf8ec8c7124536f0efb74aca902b2995e5bcd` and CoIR AppsRetrieval at revision `f22508f96b7a36c2415181ed8bb76f76e04ae2d5`. The indexer reads candidate documents. The demo uses authored examples and may read a locally built training version store. Training evaluation reads training query rows using a Parquet partition filter and reads the separate training judgments file. The full candidate corpus is the default for flat retrieval. Version construction and version evaluation use training documents, queries, and judgments.

The upstream query shard contains both partitions. The training reader projects and filters the shard before returning rows. A local cache may therefore contain the mixed shard, which belongs outside the candidate worker. A live held-out run requires the explicit held-out mode and matching dataset, revision, and partition authorization. Treat user authorization and protected data provisioning as separate prerequisites.

## Entry points and migration

- `python evaluate.py --mode inspect` authenticates the frozen score receipt. `--mode cached` aliases this inspection. The values 19.96 NDCG@10 and 19.05 MRR@10 are historical.
- `python evaluate.py --mode replay --replicate 1` and `--replicate 2` validate the archived plan, verdict and ranking hashes, then reproduce the saved training rankings for K50, K100, K200 and ADAPT. For inspection and replay, use `--archive-root` if the private evidence is outside the repository.
- `python evaluate.py --mode training --policy similarity --run-dir artifacts/evaluation_runs/training-01` scores only retrieval. Omitting `--policy` selects K50. Select `k200` explicitly. `adapt` remains experimental and extends 50 to 200 only when a completed first wave has no pass.
- Live candidate verification requires `--worker-image` with the ID of a reviewed, locally available Linux image. Use a clean image without benchmark inputs, credentials, or unreviewed startup configuration. The worker has no host mounts or network, runs as a non-root user with resource limits, and receives code, sample stdin, and execution settings. The controller keeps expected stdout and judgments. These controls support offline evaluation. Public execution requires separate security validation.
- `python versions.py build --worker-image sha256:...` builds a separate training-only version store. `python evaluate_versions.py --run-dir artifacts/evaluation_runs/versions-01` reads it. Supply the worker image to include execution reranking. The archived historical store remains available with its original source revision and environment.

Each live evaluation requires a fresh `--run-dir` for its protocol, embeddings, verdicts, and reports. `--resume` reopens an incomplete run only when its entire protocol matches. The protocol identifies input and relevance digests, corpus order, partition, encoder, source, policies, worker image, timeout, runtime versions, ranking, and metrics. It also records the configured wave envelope and effective resource share for each isolated candidate. A run from the shared-container worker has a different protocol identity. Flat evaluation uses the shared metric implementation directly, so MTEB task and result caches are outside this path. See [historical evidence and fresh runs](reproduction.md) for the directory layout and archive commands.

Source digests cover complete file bytes, including comments and docstrings. Start a new run if the source digest differs from the saved protocol. Historical replay uses its original evidence identity.

The frozen receipt records MTEB **2.21.7**. The current environment is pinned and validated on **2.21.0**. Keep **2.21.0** for the final evaluation environment and record the actual installed version in the manifest. The new metrics and ordering are versioned in this repository. Recreating the old MTEB run requires the archived source, runtime, and data; inspecting and replaying archived evidence requires no MTEB run.

## Embeddings and ranking

The embedding namespace includes the exact model and tokenizer revisions, formatting prefixes, preprocessing, special-token-aware right truncation at 512 tokens, attention-masked mean pooling, L2 normalization, float32 width 768, and inference library versions. Cache loads validate identity, schema, keys, shape, dtype, finite values and normalization. Incremental indexing reuses unchanged formatted text. Use a fresh cache for the new schema. Preserve historical NPZ files and verdict ledgers with their original validators.

Cosine ranks decrease, with ascending lexical document ID for exact ties. Version union ties use logical ID and then the source body hash. A body shared by snapshots of the same document occupies one slot. Identical bodies with distinct document IDs occupy separate slots. Apply the tie order before selecting the verification prefix. Promotion preserves that order among both passers and remaining candidates.

Use every eligible relevance grade when computing ideal DCG. NDCG uses the grade as gain. MRR uses the first positive grade, and recall divides retrieved positives by all eligible positives. For a single snapshot, project each judged document onto its body in scope. In the cross-version comparison, project onto distinct bodies and exclude injected-bug entries from the positive set before retrieval, even when an eligible body is absent from the ranked prefix. Injected-bug metadata defines that study judgment. It cannot establish semantic correctness.

## Verification outcomes and denominators

- **Pass and fail.** A pass requires zero exit status and matching normalized stdout. Mismatch or nonzero exit is a definite nonpass on this fixture.
- **Timeout.** The one-second process budget is unchanged. A timeout is a nonpass for the measured run. A query with any timeout is rerun as a whole on resume, since the timeout can change which ADAPT wave executes.
- **Output limit.** Exceeding 64 KiB on either captured stream is a measured nonpass. The query is rerun on resume. Worker limits and deployment boundaries are documented in [Execution security and state integrity](execution-security.md).
- **Skipped.** Similarity-only and unparseable queries retain similarity order and count in the registered denominator.
- **Recoverable infrastructure error.** Report every observed outcome in the query, keep similarity order without partial promotion, and avoid a definitive checkpoint. The official aggregate is withheld. The flat evaluator publishes a labeled diagnostic aggregate over all queries using similarity fallback, with no complete-case exclusion.
- **Fatal failure.** Abort further verification, report observed outcomes and unresolved submitted IDs separately, and withhold aggregate scores. The command exits unsuccessfully after writing the audit.
- **Checkpoint replay.** Reuse only complete pass/fail waves with the same protocol, source, ordered candidate content, fixture and execution identity. Reports distinguish newly attempted and reused results. Legacy pass-only records remain historical and are not imported into live checkpoints.

## Output comparison

The first supported dashed example uses bare `Input` and `Output` labels. Strip exterior whitespace on both captured fields and abstain on empty input or expected output. Pass the preserved interior input plus a newline to the candidate. Subprocess capture decodes stdout and stderr and converts CRLF and CR in the capture to LF. Trim exterior whitespace from successful stdout, including outer blank lines. The extracted expected output retains its interior text, including any interior carriage returns. Compare these normalized strings.

When the problem explicitly declares separated numbers, contains no recognized layout requirement, and its expected output consists of integer rows, trim ASCII spaces and tabs from each line end. Preserve interior spacing, row order and interior blank lines. Other formats keep interior spacing after the general exterior trim. An empty stdout cannot match a normal parsed example because the parser rejects empty expected output. The direct verifier can accept an explicitly provided empty expectation on successful exit. Stderr is captured but does not affect a match when capture succeeds. Invalid encoding produces an infrastructure error. These rules describe one example match, with no inference about general program correctness.
