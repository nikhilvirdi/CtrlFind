# Execution-guided code retrieval on a CPU

## Abstract

CtrlFind retrieves Python snippets for a natural-language programming task. It combines CPU E5-base-v2 retrieval, example-based reranking, and a content-addressed index that can search individual snapshots or their union. Training experiments tested query representations, alternative encoders, execution depth, stronger behavioral evidence, and versioned retrieval. Deeper verification improved ranking on a fixed Codeforces panel, but standalone adaptive verification failed its reliability and tail-latency criteria. Extra examples rejected several independently established incorrect candidates and also rejected a valid alternative output. Incremental indexing reduced measured update time, and fixed-depth verification improved ordering of example-passing siblings in a mutation study. The current design retains fixed K50 as the default verification policy. The historical benchmark remains archived and has a different protocol from the current evaluator.

## Problem and research questions

Semantic similarity is a candidate-generation signal. It can recognize a shared algorithm or problem statement while missing a behavioral difference such as a changed boundary condition. Execution supplies direct evidence on a concrete input. The value of this evidence depends on retrieving the relevant body, extracting an applicable fixture, completing execution, and comparing an output that the task actually requires. CPU limits place a cost on searching deeper and launching more interpreters. In a versioned corpus, a comparison across closely related implementations can be useful even when their embedding similarity is almost indistinguishable.

The studies asked whether example-based execution improves ranking, how depth changes quality and cost, whether adaptive depth improves that trade-off, and whether extra fixtures prevent incorrect promotions. Other studies tested alternative query representations and encoders, the cost of content-addressed updates, the ranking of passing versions above injected defects, and execution reliability and resource use across platforms. Early diagnostics were exploratory. Confirmatory stages used registered decisions where the evidence record identifies them.

## Related work

E5 learns general-purpose text embeddings from weakly supervised contrastive pairs. CodeBERT and UniXcoder learn code-oriented representations and motivate the comparison between text-oriented and code-oriented encoders. CoIR supplies a common task format for code retrieval. APPS was introduced for code generation with execution-based assessment, and its task material also underlies CoIR AppsRetrieval. [Wang et al., E5](https://arxiv.org/abs/2212.03533) · [Feng et al., CodeBERT](https://arxiv.org/abs/2002.08155) · [Guo et al., UniXcoder](https://arxiv.org/abs/2203.03850) · [Li et al., CoIR](https://arxiv.org/abs/2407.02883) · [Hendrycks et al., APPS](https://arxiv.org/abs/2105.09938)

CodeT uses generated tests and execution agreement to select generated programs. CtrlFind studies retrieving existing programs with a published sample available in the query. The analogy supports studying executable evidence, while the fixture source and the relevance objective differ. Snapshot manifests refer to immutable bodies by content hash, following the general content-addressed design also used by Git. This representation allows indexing work to follow changes in content while keeping historical snapshot membership available. [Chen et al., CodeT](https://arxiv.org/abs/2207.10397) · [Git object model](https://git-scm.com/book/en/v2/Git-Internals-Git-Objects)

## Data and evaluation design

The pinned CoIR AppsRetrieval revision is `f22508f96b7a36c2415181ed8bb76f76e04ae2d5`. The configured encoder and tokenizer share revision `f52bf8ec8c7124536f0efb74aca902b2995e5bcd`. The dataset provides statements, submitted Python snippets and relevance judgments. The main training protocols used a single designated positive per query. A match to this judgment measures labeled retrieval relevance. Non-gold snippets can also implement a valid solution. Dataset, statement, submission and fixture redistribution rights require separate review. [CoIR AppsRetrieval](https://huggingface.co/datasets/CoIR-Retrieval/apps) · [Pinned E5 model](https://huggingface.co/intfloat/e5-base-v2/tree/f52bf8ec8c7124536f0efb74aca902b2995e5bcd) · [Third-party notices](third-party-notices.md)

| Population | Candidate corpus | Interpretation |
| --- | --- | --- |
| Historical stage-one notebook, 3,765 held-out queries | 3,765 held-out documents | Recall@50 31.29%. The notebook selected one judgment per query and placed ties at the better score rank. |
| Frozen AppsRetrieval aggregate, 3,765 held-out queries | Full 8,765 documents | Historical MTEB result of **19.96 NDCG@10 and 19.05 MRR@10**. The current implementation has not produced a fresh held-out result. |
| Fixed 500 training queries, seed `20261125` | Full 8,765 or training-only 5,000 documents | Recall@50 was 311/500 and 345/500 respectively. With scores fixed, removing 3,765 distractors reproduced all 34 additions and zero losses. |
| `dev-stdin`, 1,746 stream-oriented training queries | Both corpus sizes studied separately | Full-corpus Recall@50 was 461/1,746 (26.40%) and NDCG@10 was 12.30. Training-only Recall@50 was 611/1,746 (34.99%). |
| Codeforces subsets for depth and model comparisons | Full 8,765 documents | 477 training queries split into 238 development and 239 confirmation queries. Standalone timing used a separate fixed 120-query subset. |
| Version retrieval and indexing | 5,000 training documents, with separately defined augmented corpus | Mutation labels and snapshot membership govern version metrics. |

The archive distinguishes each population, document order, source revision and scoring rule (E01–E08). The 1,746-query set supports directional paired comparisons. Its source mix and 511/1,746 parser successes differ substantially from the historical 2,936/3,765 example count, limiting absolute comparisons. The audited 5,000-query training population had 511 production-parser successes (10.22%). Those counts use different populations and recorded extraction conditions. Exact source-stratified retrieval and token counts are in E02.

For the registered comparisons, query IDs were fixed before observing results. Where applicable, development and confirmation halves were assigned by source and seed, and selection used development results. Cosine ties in current evaluation use lexical document ID, with body hash resolving a version-union tie within the same document ID. Current NDCG uses linear grades and the ideal ranking over all eligible positives. MRR uses the first positive rank. Recall divides positives retrieved by eligible positives. Tables report ranking metrics on a 0–100 scale. Where studies report paired 95% intervals, resampling preserves the pair within a query or source problem and uses 10,000 draws for the registered depth, version, and behavioral comparisons. Historical scripts and their exact gates remain part of the evidence record.

## System architecture

The encoder prefixes queries with `query: ` and documents with `passage: `, applies the 512-token limit including special tokens, and produces normalized float32 vectors with attention-masked pooling. Similarity is the dot product of normalized vectors. Compatible cached vectors bind the formatted content and encoder identity. Snapshot manifests map document IDs to content hashes. The union shares an entry when the same document ID has the same body in multiple snapshots.

Verification takes the first supported dashed stdin/stdout example from the original statement. Fixed K50 is the default policy when verification is enabled. K200 is opt-in. Experimental adaptive depth extends the same ordered list through rank 200 only after a completed top-50 wave produces zero passes. The trusted controller compares stdout following exit 0 against expected output. It trims exterior whitespace and removes per-line ASCII trailing padding only for eligible separated-integer outputs without recognized layout requirements. It distinguishes a mismatch or failed exit, timeout, output limit, skipped query, and infrastructure failure. Passers are promoted while both groups retain their original similarity order. This invariant permits relevance regressions when a candidate passes coincidentally.

The evaluation controller holds expected outputs, judgments, embedding caches and result state. A reviewed restricted offline worker receives candidate code, stdin and execution settings. Protocol and checkpoint identities bind data, candidate order, fixtures, verifier configuration, code and runtime. The version store, demonstration, evaluation and worker boundaries are described in the system overview. [System overview](system.md)

## Query representation and encoder selection

Removing example blocks before encoding reduced Recall@50 from 69.00% to 68.40% on the 500-query training-corpus panel and from 29.50% to 29.00% on a separate 200-query panel. Neither panel gained a top-50 gold. For the 1,746-query full-corpus experiment, the source-stratified halves had 873 queries each. Of the full panel, 818 queries exceeded the formatted length limit. On the truncated development subset, head-plus-tail gained 0.24 points of Recall@50 (95% CI −1.70 to +2.18) and failed the gain criterion. Window max-pooling gained 5.10 points. The latency ceiling was amended after development scoring and before confirmation scoring. Added query-side latency under the amended measurement was 0.784 s/query versus a 0.300 s limit. Neither variant reached confirmation. The separate historical token-only census was a length measurement and supplied no relevance scores (E02, E03).

The model comparison screened E5-small, BGE-small, MiniLM, and UniXcoder against E5-base-v2. MiniLM was the closest registered alternative. Development warm retrieval means were 125.6 ms/query for MiniLM and 368.8 ms/query for E5. On confirmation, MiniLM Recall@50 was 11.30% versus 16.32%, and its paired post-K50 NDCG@10 difference was −4.89 points (95% CI −9.32 to −0.46). No alternative qualified on the development gates. The locked MiniLM comparison also failed the confirmation recall and post-verification ranking gates. E5 remains the selected encoder (E08).

## Example extraction, output comparison and verification depth

Adding colon-labelled dashed examples raised training coverage from 511 to 845 of 5,000 queries and admitted two independently confirmed incorrect passes on the newly parsed cohort. Broader source-specific extraction showed additional opportunities, particularly for supported stream interfaces, but matching a label did not establish that the fixture was runnable or that its output was unique. The typed callable study found that compatible signatures accounted for nearly all its ranking gain. Invocation added 0.15 NDCG points over signatures on the training-corpus comparison at 0.637–0.657 s per eligible query. These parser and callable changes were not integrated (E04).

A successful exit became mandatory after a snippet matched stdout and then failed. Scoped trailing padding normalization was retained after fixed-panel checks. In the later original/current replay the current verifier passed 393/511 gold pairs versus 390/511 for the original on the same inputs. Repeated exact-output runs varied near the one-second boundary, explaining why a saved 392/511 result and a later 390/511 result cannot be interpreted as an isolated policy effect. Layout-sensitive, ambiguous, fixed-width and art-like output cases retain interior spacing. See E04 for individual outcomes, non-gold denominators, and timeout transitions.

The depth study retained independent K50 controls. The first registration was voided before collection. The next arm runs stopped after independent executions produced different verdicts near the timeout boundary. The final design derived every policy from shared K200 verdicts in two cold replicates. Qualification required a pooled NDCG@10 gain of at least 1.0 point, a paired 95% interval excluding zero, and a gain in both halves. The non-gold pass cap became 1.5 times the control rate of 79/23,700, because the control itself exceeded the earlier 0.2% cap. Non-gold pass counts are a risk indicator. Semantic adjudication was incomplete (E05).

| Policy | Pooled NDCG@10 | Change vs K50 (paired 95% CI) | MRR@10 | Non-gold passes / attempts |
| --- | ---: | --- | ---: | ---: |
| K50 | 14.36 | 0.00 | 14.06 | 79 / 23,700 |
| K100 | 20.39 | +6.03 [4.03, 8.19] | 19.95 | 155 / 47,400 |
| K200 | 26.24 | +11.88 [9.10, 14.78] | 25.65 | 274 / 94,800 |
| Adaptive | 25.74 | +11.38 [8.65, 14.23] | 25.31 | 133 / 79,650 |

The qualifying adaptive simulation retained 95.8% of K200’s NDCG gain with 84.0% of its attempts. The original reporting program stopped because its textual test-output counter misread two lines of a successful 39-test run. A separately documented post-stop audit reproduced the archived ranks and verified both cold receipts. It did not resume or complete the original registered procedure. The shared-batch times omit a standalone adaptive decision barrier. Standalone verification subsequently produced two incomplete queries, leaving 118/120 for matched scoring. On those queries NDCG@10 was 11.55 for K50, 22.32 for K200 and 21.72 for adaptive depth. Adaptive depth failed the preregistered standalone reliability and tail-latency gates, with pipe-capture aborts and two P95 misses. The implementation remains experimental (E05, E06).

## Behavioral evidence quality

An early stratified 240-query replay found that requiring two published examples reduced gold promotions from 40 to 17 out of 111 eligible gold candidates and reduced non-gold promotions from 13 to zero out of 11,889 candidates. Of the 23 lost gold promotions, 22 lacked a second example. Weighted NDCG@10 declined 1.93 points (95% CI −2.93 to −1.06) (E04).

The later paired experiment separately evaluated published follow-up cases, independently derived fixtures and additional APPS inputs with expected outputs. APPS inputs were oracle-assisted. The development, confirmation and targeted challenge panels contained 120, 60 and 3 queries. In the confirmation panel, 24 queries had a usable published extra example, zero had one in the preselected independent catalog, and 27 had an additional oracle fixture. All variants reproduced first-example ranking metrics on both large panels. On development, first-example promotions included 10 confirmed incorrect cases. Published and independent follow-ups withheld all nine historical targeted wrong pairs. Oracle assistance withheld six (E07).

On confirmation, both the published and oracle arms retained seven of eight gold promotions. A separate structural judge accepted the excluded candidate’s cycle covers on all three observed inputs. An exact comparison had rejected valid alternative covers. Independent follow-up retained all eight via fallback but had zero coverage against the 20% gate. All arms lacked the required external correctness panel. Ranking equality did not justify deployment. Passing the available example remains evidence about that input, and literal output comparison can reject valid solutions to constructive tasks (E07).

## Execution reliability and measurement boundaries

The first cold Windows optimization reference was 1.234 s/query on 200 training queries at K50. Process-startup changes failed the 0.617 s/query target under the required correctness and isolation controls. Windows Job Objects corrected observed descendant survival. Later capture and cleanup work addressed pipe errors and process lifecycle faults. One archived job-member deadline was a genuine nonsignaled native wait. Subsequent checks found no persistent survivor, and the exact process lifecycle could not be reconstructed from the saved handles (E06).

Historical Windows and Linux verification measurements used a Core i5-13420H, 12 workers and one second per candidate. The Linux environment used CPython 3.11.18 under WSL2, with a 4 GiB limit, no swap and a 256-PID limit. On the fixed 120-query panel, Windows K50 mean verification time was 1.391 and 1.608 s/query across two runs, and Linux K50 was 0.691 and 0.682. K200 means were 4.554 and 5.709 on Windows, and 1.554 and 1.586 on Linux. Linux peak container memory was 1,101–1,269 MiB for K50 and 1,344–1,383 MiB for K200. These are measurements of the recorded historical configuration. Later worker hardening and transport behavior require their own performance validation. Retrieval time and verification time measured separately do not constitute observed end-to-end latency. Timeout counts can change across repeats without changing pass/fail verdicts (E06).

## Incremental indexing and version retrieval

An incremental update and fresh rebuild agreed on all 5,000 ordered IDs and body hashes. Embeddings matched at `rtol=1e-4` and `atol=2e-6`, with maximum absolute difference `1.64e-7`. In the separate 500-document timing grid, median full and incremental times were 109.946/0.782 s at 1% changed, 74.729/9.626 s at 10%, and 74.191/39.130 s at 50%. The model stayed loaded across three repetitions. Cache operations were timed, and the OS page cache was unmanaged. On 200 queries in each of three scopes, no incorrect version membership was observed in 30,000 returned slots (E09).

The three snapshots used an AST-equivalent reformatted original, a blindly mutated body, and its deterministic partial repair. Mutations changed arithmetic operators, comparisons, boundaries and constants. All 453 compiling proposals were kept before execution. The primary ranking panel comprised 326 problems with an example-passing original and an example-failing mutant, above the minimum of 100. A survivor passed the available example and could still contain a defect. In the 5,899-entry version union, an example-passing sibling ranked above every failing gold sibling for 122/326 queries with similarity alone and 173/326 with K50. The paired gain was +15.64 points (95% CI +11.66 to +19.63). NDCG@10 rose from 5.19 to 24.52 when example-passing gold siblings counted as relevant. This establishes an effect on the registered synthetic version task. The study does not estimate correctness across naturally occurring version histories (E09).

## Threats to validity and supported deployment

**Internal validity.** Some candidate outcomes are sensitive to scheduling and timeout thresholds, and the adaptive standalone study had incomplete queries. Corpus ordering and relevance mappings must be held fixed. Several protocols used the same Codeforces population, so apparently separate comparisons may share dependencies.

**Construct validity.** A designated positive is a benchmark label. An example match establishes behavior only for observed inputs. Selective semantic adjudication cannot estimate population-level false-pass rates. A mutated example-failing version operationalizes one class of defect, and a survivor may remain defective. Oracle-assisted inputs are unavailable from a typical search query.

**External validity.** The benchmarks emphasize English competitive-programming tasks and Python snippets, with uneven source coverage and unknown model pretraining overlap. Training results and historical held-out records do not establish the current out-of-sample result. Historical exposure further limits claims of a pristine benchmark. The cost results describe particular hardware, runtimes and isolation controls.

**Conclusion validity.** Confidence intervals quantify paired variation for their respective panels and comparison rules. They do not address source selection, dataset redistribution, or unknown alternate solutions. Seven historical source fingerprint references covering five distinct digests remain unreconstructed.

Controlled local research and restricted offline evaluation use the documented worker arrangement. The local demo defaults to similarity and requires explicit worker configuration for execution. In the historical shared-container arrangement, a benign marker changed a peer verdict. Current offline execution uses a fresh container and fixed resource share per candidate. The host kernel and scheduler remain shared, and publicly accessible candidate execution is outside the supported deployment scope. [System overview](system.md)

## Architectural decisions

| Decision | Basis |
| --- | --- |
| Retain CPU E5-base-v2 and the original query representation | Query stripping reduced recall, windowing exceeded the latency ceiling, and the faster encoder finalist lost confirmation recall and post-verification ranking quality. |
| Keep K50 as the verification default and K200 as opt-in | Deeper verification improved the fixed training panel but increased candidate cost. K50 passed the preserved default-policy checks. |
| Leave adaptive depth experimental | Shared-verdict ranking results supported standalone evaluation. Standalone execution failed its reliability and tail-latency gates. |
| Keep first-example comparison and stable promotion | Additional evidence improved some adjudicated cases but coverage and alternative outputs blocked adoption. Collecting eligible passers and preserving both groups’ similarity order avoids stopping at the first output match. |
| Use content-addressed indexing and version-aware retrieval | The rebuild and update matched structurally and numerically. Controlled timings and scoped retrieval passed the registered gates. |
| Prefer Linux for controlled offline execution | Historical Linux verification used less time on the measured panel. The current restricted worker is a separate Linux configuration, and its end-to-end cost remains unmeasured. |

## Final evaluation under the current protocol

Results are reserved for a separately authorized, registered run. The historical held-out benchmark was used previously. The final evaluation will report its own dataset, isolation, worker configuration, failures, and metrics, and will retain the historical results separately.

## Reproducibility and conclusion

The source installation uses the locked CPU runtime. Reproduction additionally requires the pinned tokenizer and model, separate authorized dataset provisioning, a recorded candidate pool, compatible checkpoints, and explicit fresh output directories. Historical inspection reads authenticated aggregate receipts. Archive-only replay reproduces saved training ranking orders without candidate execution. Historical Windows and Linux capture settings, protocol amendments, and negative outcomes remain in the private record at their original paths. Evidence labels E01–E09 identify the corresponding private study and receipt groups. [Source installation and synthetic checks](source-distribution.md)

CtrlFind’s retained architecture uses E5-base-v2, K50 by default when verification is enabled, opt-in K200, an experimental adaptive policy, and content-addressed version indexing. Fixed-depth execution improved ranking in controlled settings and was particularly useful against example-failing sibling versions. The evidence also identifies limits imposed by fixture availability, coincidental matches, alternate valid outputs and execution variability. The frozen score remains historical. A new held-out run under the current isolation and evaluation protocol requires separate authorization and registration.
