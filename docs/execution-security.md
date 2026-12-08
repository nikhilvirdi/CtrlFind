# Execution security and state integrity

## Supported use

Retrieved Python may be defective or malicious. It may attempt to read host data, inherit credentials, write files, use the network, create descendants, exhaust resources, or influence another candidate. The evaluation controller owns relevance judgments, expected outputs, embeddings, checkpoints, and result publication. Version metadata and serialized caches must validate before use.

| Scenario | Boundary |
| --- | --- |
| Controlled local research | Use the offline worker for untrusted candidates. Direct subprocess APIs are for trusted code on a disposable system. |
| Restricted offline evaluation | Use a reviewed local Linux image and an isolated Docker daemon or host, with benchmark records provisioned only to the controller. A separately authorized and frozen run remains necessary. |
| Local demo | Similarity is available by default. A host operator may configure a reviewed image with `CTRLFIND_WORKER_IMAGE`. Each execution request must also opt in. The containerized demo serves similarity only. Publish its port to host loopback. |
| Publicly accessible execution | Unsupported. The worker shares its kernel and resource envelope across candidates, and the demo has no multi-tenant security boundary. |

## Offline worker

Each wave uses an explicit local Linux image ID. Images declaring writable volumes are rejected. The worker runs as UID/GID 65534 with a read-only root, no external network interface, no shared IPC, no host mounts, zero added capabilities, and privilege escalation disabled. The startup command clears the image environment and sets a fixed PATH, HOME, and locale. It accepts code, sample stdin, timeout, and worker count. The request pipe closes before candidate launch. The worker is non-dumpable, and candidates get fresh standard I/O pipes, a fresh interpreter, and separate temporary directories. The controller caps and validates the worker response before comparing it with expected output. Worker creation and attachment are separate so cancellation can remove the exact container owned by the request.

| Limit | Value |
| --- | --- |
| Candidate time | 1 second by default |
| Candidate stdout and stderr | 65,536 raw bytes each, measured before decoding |
| Wave size and workers | Up to 200 candidates and 12 workers. The demo uses four workers. |
| Container limits | 12 CPUs, 4 GiB memory with no additional swap allowance, 256 PIDs, and a 512 MiB writable tmpfs |
| Worker transport | 240-second wall-clock budget, 64 KiB stderr, and a stdout bound derived from the candidate count and worst-case JSON expansion |

The 474 runnable examples in the archived verification-depth training plan had expected outputs of at most 175 UTF-8 bytes. The 64 KiB cap leaves substantial headroom on that panel. That observation does not bound other examples or stderr volumes. Exceeding either cap terminates the candidate and produces `OUTPUT_LIMIT`, a measured nonpass distinct from mismatches, timeouts, and infrastructure errors. Partial output cannot pass. A query with a timeout or output-limit observation runs again on resume. The limits and implementation are included in evaluation and checkpoint identity.

Linux process groups clean up ordinary descendants. If group signaling fails, the verifier attempts to terminate and reap the owned leader, preserves the fatal containment result, and avoids signaling a recycled group ID. On Windows, the suspended process is assigned to a kill-on-close Job Object before it runs. Cleanup closes the job and reaps the process before releasing its handles and joining bounded I/O. Other POSIX systems have bounded capture and direct-child cleanup only. These lifecycle controls do not restrict standalone candidates' host authority.

Candidates in a wave still share a UID, temporary filesystem, and cgroup. Separate working directories do not prevent peer access, and one candidate can consume shared limits. Signals, scheduler interference, process-group escape within the container, and kernel vulnerabilities remain relevant. Docker provides the wave boundary. It does not establish independent adversarial isolation between candidates. Daemon or container cleanup failures invalidate the wave. If the daemon cannot confirm removal, inspect the worker host before continuing.

## Local application and storage

The demo accepts up to 64 KiB of UTF-8 query text and depths from 1 to 100 on supported scopes. One handler runs at a time. Its 128 query embeddings and 4,096 definitive verdicts use least-recently-used eviction. Query embeddings stay out of the persistent document cache. Verdict keys bind the immutable worker image, source, example, and comparison policy for the lifetime of the app process. Dynamic card metadata and source are HTML-escaped. Execution requires the host demo and an explicit worker configuration. Neither demo topology enables Gradio public sharing.

The version store verifies IDs, object hashes, manifests, parent order, and object existence. Each published version is immutable. The filesystem lock rejects competing writers and releases on process exit. Objects are flushed and replaced before the atomic history publication. An interruption before publication may retain unreferenced objects. Readers see only published references. Supported historical layouts can be read with validation but cannot be modified through the current writer. Use the pinned historical checkout for exact research reproduction. Keep state on a trusted local filesystem. Hashes detect content inconsistencies and are not signatures. The store does not promise multi-host locking or power-loss durability across every filesystem.

Embedding cache updates are serialized within a process. On disk, a writer uses an OS lock, rejects a stale generation, and atomically replaces the archive through a unique sibling file. Reopen and rerun an update after the competing writer finishes. Existing compatible vectors remain reusable. Current NumPy loading disables pickle and checks metadata, keys, shape, dtype, and values. Historical score inspection and training replay authenticate their input bytes before parsing. The historical Unicode identifier array is retained as evidence and has no production loading path.

## Verification

Test platform-native subprocess behavior and the restricted worker separately. The Windows suite checks descendants, blocked stdin, failed Job Object assignment, cleanup and cancellation. The Linux suite checks process groups, leader reaping on a synthetic signaling failure, and stdout/stderr boundaries. Offline Docker checks use authored fixtures. They verify effective UID, environment, loopback-only interfaces, read-only root, tmpfs size, cgroup limits, privilege flags, matching verdicts, and warm checkpoint replay. Full adversarial isolation and the final clean image certification require separate acceptance.
