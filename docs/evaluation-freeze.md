# Evaluation candidate engineering freeze

## Decision

The architecture and reviewed runtime are pinned in [the engineering manifest](../release/evaluation-freeze.json). This is a provisional engineering freeze. The original cross-candidate state defect passed regression in the isolated worker. Registration still requires acceptance of the measured execution cost and per-candidate resource envelope, a final source identity, and separate held-out provisioning and authorization.

## Architecture and correctness

The candidate retains CPU E5-base-v2 at revision `f52bf8ec8c7124536f0efb74aca902b2995e5bcd`, matching tokenizer identity, the existing query and passage prefixes, normalized 768-dimensional float32 embeddings, and the 512-token limit. Dense cosine ordering resolves exact ties by lexical document ID. Verification defaults to K50, with optional K200 and experimental adaptive depth. It uses the first supported stdin/stdout example, requires successful exit and matching normalized stdout, and promotes passers in stable similarity order. Content-addressed indexing and snapshot membership remain unchanged. [System overview](system.md) · [Evaluation protocol](evaluation.md)

| Review area | Disposition |
| --- | --- |
| Ranking and metrics | Verified with exact ties, multiple relevance grades, eligible positives outside the prefix, version membership and hand-computed DCG. |
| Outcome accounting | Timeouts and output limits count as observed nonpasses. Recoverable infrastructure errors keep similarity order and withhold official metrics. Fatal and incomplete responses cannot promote partial results. |
| Cache and protocol identity | Source, dataset, model, runtime, candidate order, fixture, image and settings bind reuse. Complete pass/fail observations can resume. Timeouts, output limits and incomplete waves remain ineligible. |
| Output protection and safe state | Exclusive run directories and writers prevent replacement. Test coverage includes incompatible manifests, stale and concurrent cache writers, invalid schemas, unsafe object arrays, version-store interruptions and traversal. |
| Demonstration and supported operation | The containerized demo serves local similarity only. Offline execution requires a reviewed, local worker and remains outside public deployment scope. |
| Historical reproducibility and scientific presentation | Protected receipts and original research records are retained. The frozen aggregate and archive-only rankings are checked independently of live execution. Seven source-fingerprint references covering five distinct digests remain unreconstructed. |
| Redistribution and publication | The local source export is allowlisted and provisional. Rights to historical content and remote exposure remain unresolved. |

## Execution boundary and interference

Each candidate runs as UID/GID 65534 in a fresh container with private process and mount namespaces, no external network or host mounts, read-only root, dropped capabilities, and restricted writable storage. With 12 configured workers each candidate receives 1 CPU, 341 MiB RAM without additional swap, 21 PIDs and 42 MiB tmpfs. The combined upper bounds stay within the old wave envelope. The verifier still gives each candidate one second and allows 64 KiB on each output stream. The controller holds expected output, judgments, embeddings, checkpoints and reports. [Execution security](execution-security.md)

The old worker returned PASS and FAIL when a benign marker writer preceded the observer in a serial wave. The isolated worker returned PASS and PASS in either order for worker counts 1, 2 and 12. The observer passed in a later wave. Concurrent probes saw different mount, PID, IPC and network namespaces. One candidate exhausting its writable storage left the other candidate's verdict intact. Attached descendants timed out and container removal reclaimed detached descendants. No labelled containers remained after the completed validation.

Serial scheduling, separate working directories and marker deletion leave writable state addressable across candidates. Nested isolation inside the worker would need separate review of namespace privileges and cgroup administration. Fresh Docker containers use the established non-root boundary without adding candidate capabilities. A pilot that removed each container separately hit a 10-second Docker client timeout at 12 workers. The current worker uses daemon auto-removal, verifies absence by unique wave label and removes scoped leftovers. A cleanup or transport failure prevents the wave from supplying verdicts. The host kernel and scheduler remain shared.

### Operational cost

Three paired, alternating runs per cell used identical authored print-only candidates on the same Linux controller and Docker daemon. Startup for one candidate includes the entire transport and cleanup. These are operational measurements without retrieval, model loading or dataset access.

| Configured workers / candidates | Previous median (s) | Isolated median (s) |
| --- | ---: | ---: |
| 1 / 1 | 0.967 | 0.855 |
| 1 / 8 | 1.110 | 6.883 |
| 4 / 12 | 1.232 | 5.947 |
| 12 / 50 | 1.189 | 13.400 |

At 12 workers, the isolated measurements ranged from 11.569 to 26.653 seconds per K50 wave and delivered 3.73 candidates per second at the median. A cold workload requiring all 188,250 candidate executions projects to 14.0 verification hours at that median, or 12.1–27.9 hours when applying the observed minimum and maximum to every query. These are sizing scenarios, without retrieval time, timeout-heavy snippets or application I/O. The two isolated resource probes peaked near 27.5 MiB each and six to seven PIDs. The comparable old shared wave peaked near 33.4 MiB and six PIDs. Isolated peaks describe separate cgroups. Real code may hit the stricter individual budget even where the old shared wave would have completed. The measured costs do not establish full-corpus verdict equivalence.

## Runtime and vulnerability applicability

The default worker interpreter is the checksum-verified December CPython 3.11.18 build. Runtime probes reported OpenSSL **3.5.10**, Expat **2.11.0**, and SQLite **3.54.1**. This addresses the former default Expat 2.9.0 parser findings, including CVE-2026-113351, CVE-2026-115506, CVE-2026-117610 and CVE-2026-118370, as well as the applicable 2.11.0 fixes. The worker build removes installed package tools from the copied runtime. The Debian base still contains its native libraries and original interpreter, which may be callable explicitly. Windows compatibility retains Expat 2.9.0 and uses trusted inputs. The controller has no candidate XML endpoint. [CPython build release](https://github.com/astral-sh/python-build-standalone/releases/tag/20261201) · [Expat changelog](https://github.com/libexpat/libexpat/blob/master/expat/Changes)

The rebuilt worker uses Debian 13 with approved security package overlays. The fresh worker scan returned 77 records across 19 Debian source packages. Debian classified 49 as open with unassigned urgency, 26 as open and unimportant, and 2 as undetermined. The reviewed records did not identify a fixed trixie version. Native libc and SQLite paths can be reachable inside the worker. Examples include the glibc wide-character conversion and regex findings and SQLite native features. The controller does not open candidate-provided databases or parse candidate output as XML. Package-management findings chiefly concern provisioning or local utilities. The build uses signed APT metadata and exact package hashes. Offline networking, non-root execution and the container limits reduce exposure but leave shared-kernel and native dependency risk. No patch-level distribution substitution was justified on the evidence collected. [Debian Security Tracker](https://security-tracker.debian.org/tracker/) · [glibc](https://security-tracker.debian.org/tracker/source-package/glibc) · [SQLite](https://security-tracker.debian.org/tracker/source-package/sqlite3)

OSV returned zero Python package matches for the 61 locked Linux controller packages and 83 Windows packages. Both rebuilt images returned 77 Debian advisory records. OSV package inventory is independent of the above checks on bundled native libraries.

## Sealed provisioning

Corpus-only verification recorded the ordered identity of all 8,765 candidate documents. It did not open a query shard, judgments or test fixtures. Synthetic boundary tests assert query filters and column projection, reject out-of-scope judgments, cover corpus-only demo and indexing calls, and verify that authorization is checked before held-out access. Historical inspection and archive-only replay use authenticated receipts.

The upstream query shard is physically mixed. Partition projection and filtering at the application are application-level controls. For the eventual authorized run, provision the pinned corpus, query shard and held-out judgments into a dedicated controller-only read-only data area. Keep model assets separate and use an explicit new run directory with its own cache and checkpoints. Keep both data areas absent from worker mounts. Record physical provisioning and query and judgment identities only after authorization. Exclude historical version assets from the run. [Historical evidence and fresh runs](reproduction.md)

## Validation record

The Windows and Linux suites each discovered 100 tests. Windows passed 97 with 3 skips. Linux passed 82 with 18 skips. The Windows tree tests continue to use a separate fixture startup allowance. The one-second benchmark policy is unchanged.

CPU model inference passed on both reviewed controllers. On the rebuilt worker, authored candidates produced two passes, one ordinary failure, one timeout and one output-limit result. Independent arithmetic confirmed the ranking metrics with graded relevance and a similarity tie. A compatible recovered checkpoint reused all three definitive outcomes. Recoverable, fatal and short-batch fixtures withheld official metrics. The rebuilt loopback-only demo returned HTTP 200. The target workflow passed local structural checks. Hosted execution remains pending.
