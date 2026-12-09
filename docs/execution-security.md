# Execution security and state integrity

## Supported use

Retrieved Python may be defective or malicious. It may attempt to read host data, inherit credentials, write files, use the network, create descendants, exhaust resources, or influence another candidate. The evaluation controller owns relevance judgments, expected outputs, embeddings, checkpoints, and result publication. Version metadata and serialized caches must validate before use.

| Scenario | Boundary |
| --- | --- |
| Controlled local research | Use the offline worker for untrusted candidates. Direct subprocess APIs are for trusted code on a disposable system. |
| Restricted offline evaluation | Use a reviewed local Linux image and an isolated Docker daemon or host, with benchmark records provisioned only to the controller. A separately authorized and frozen run remains necessary. |
| Local demo | Similarity is available by default. A host operator may configure a reviewed image with `CTRLFIND_WORKER_IMAGE`. Each execution request must also opt in. The containerized demo serves similarity only. Publish its port to host loopback. |
| Publicly accessible execution | Unsupported. Candidate containers share the host kernel, and the demo has no multi-tenant security boundary. |

## Offline worker

Each candidate runs in a fresh container from an explicit local Linux image ID. Images declaring writable volumes are rejected. Each container has its own PID, mount, network and cgroup namespaces and private temporary storage. The worker runs as UID/GID 65534 with a read-only root, no external network, no shared IPC, no host mounts, dropped capabilities, and privilege escalation disabled. The startup command clears the image environment and sets a fixed hostname, PATH, HOME, and locale. It accepts one source body, sample stdin and timeout. The non-dumpable supervisor closes the request stream before starting the candidate with fresh pipes and a new interpreter. Docker removes exited containers, and the controller verifies that the wave's uniquely labelled containers are absent before using the replies. Expected output stays with the controller.

| Limit | Value |
| --- | --- |
| Candidate time | 1 second by default |
| Candidate stdout and stderr | 65,536 raw bytes each, measured before decoding |
| Wave size and workers | Up to 200 candidates and 12 workers. The demo uses four workers. |
| Aggregate wave envelope | 12 CPUs, 4 GiB memory with no additional swap, 256 PIDs, and 512 MiB of writable tmpfs |
| Candidate container at 12 workers | 1 CPU, 341 MiB memory, 21 PIDs, and 42 MiB tmpfs |
| Worker transport | 240 seconds per container, 64 KiB stderr, and a stdout bound for one candidate's worst-case JSON expansion |

The configured worker count divides the wave budget into fixed shares. The shares do not expand when fewer candidates remain or when checkpoints are reused. The controller serializes waves within each verifier instance. Use one evaluation controller on the reviewed Docker daemon. The limits do not reserve physical execution time or protect against load from other processes.

The 474 runnable examples in the archived verification-depth training plan had expected outputs of at most 175 UTF-8 bytes. The 64 KiB cap leaves substantial headroom on that panel. That observation does not bound other examples or stderr volumes. Exceeding either cap terminates the candidate and produces `OUTPUT_LIMIT`, a measured nonpass distinct from mismatches, timeouts, and infrastructure errors. Partial output cannot pass. A query with a timeout or output-limit observation runs again on resume. The limits and implementation are included in evaluation and checkpoint identity.

Linux process groups clean up ordinary descendants. If group signaling fails, the verifier attempts to terminate and reap the owned leader, preserves the fatal containment result, and avoids signaling a recycled group ID. On Windows, the suspended process is assigned to a kill-on-close Job Object before it runs. Cleanup closes the job and reaps the process before releasing its handles and joining bounded I/O. Other POSIX systems have bounded capture and direct-child cleanup only. These lifecycle controls do not restrict standalone candidates' host authority.

The previous shared container allowed an authored temporary marker to change a peer verdict, even with one worker. The per-candidate boundary prevents that mechanism both sequentially and concurrently. Removing a container terminates any remaining descendants in its PID namespace, including a detached process group. A candidate can still disrupt its own supervisor through signals or resource pressure. Missing or malformed responses and unconfirmed removal invalidate the wave. Queued work is cancelled on a fatal transport error, and already active transports complete cleanup. Inspect daemon state after an interrupted or failed teardown.

Containers share the host kernel and scheduler. Kernel vulnerabilities, hardware side channels, daemon compromise, shared host load, and resource-related variance near the timeout boundary remain relevant. Separate containers reduce the candidate's authority over peer state. They do not establish security for a public execution service.

## Local application and storage

The demo accepts up to 64 KiB of UTF-8 query text and depths from 1 to 100 on supported scopes. One handler runs at a time. Its 128 query embeddings and 4,096 definitive verdicts use least-recently-used eviction. Query embeddings stay out of the persistent document cache. Verdict keys bind the immutable worker image, source, example, and comparison policy for the lifetime of the app process. Dynamic card metadata and source are HTML-escaped. Execution requires the host demo and an explicit worker configuration. Neither demo topology enables Gradio public sharing.

The version store verifies IDs, object hashes, manifests, parent order, and object existence. Each published version is immutable. The filesystem lock rejects competing writers and releases on process exit. Objects are flushed and replaced before the atomic history publication. An interruption before publication may retain unreferenced objects. Readers see only published references. Supported historical layouts can be read with validation but cannot be modified through the current writer. Use the pinned historical checkout for exact research reproduction. Keep state on a trusted local filesystem. Hashes detect content inconsistencies and are not signatures. The store does not promise multi-host locking or power-loss durability across every filesystem.

Embedding cache updates are serialized within a process. On disk, a writer uses an OS lock, rejects a stale generation, and atomically replaces the archive through a unique sibling file. Reopen and rerun an update after the competing writer finishes. Existing compatible vectors remain reusable. Current NumPy loading disables pickle and checks metadata, keys, shape, dtype, and values. Historical score inspection and training replay authenticate their input bytes before parsing. The historical Unicode identifier array is retained as evidence and has no production loading path.

## Verification

Test platform-native subprocess behavior and the restricted worker separately. The Windows suite checks descendants, blocked stdin, failed Job Object assignment, cleanup and cancellation. The Linux suite checks process groups, leader reaping on a synthetic signaling failure, and stdout/stderr boundaries. Offline Docker checks use authored fixtures. They verify effective UID, environment, loopback-only interfaces, read-only root, tmpfs size, cgroup limits, privilege flags, matching verdicts, and warm checkpoint replay. Full adversarial isolation and the final clean image certification require separate acceptance.
