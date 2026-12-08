### Results

The registered development screen used 238 training queries. The fixed finalist and control were evaluated on 239 separate training queries. All five encoders used the same 8,765 documents and lexical document-ID tie breaking.

#### Half A

| Model | NDCG@10 | MRR@10 | R@10 | R@50 | R@100 | R@200 | ΔR@50 [95% CI], pp | Gold rank better / worse / tied |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| e5 | 4.20 | 3.56 | 6.30 | 16.81 | 24.79 | 33.61 | +0.00 [+0.00, +0.00] | 0 / 0 / 238 |
| small | 1.87 | 1.66 | 2.52 | 8.40 | 10.08 | 15.13 | -8.40 [-13.45, -3.36] | 87 / 148 / 3 |
| bge | 4.44 | 3.62 | 7.14 | 11.34 | 14.29 | 19.33 | -5.46 [-10.08, -0.84] | 79 / 158 / 1 |
| mini | 5.71 | 4.87 | 8.40 | 13.03 | 17.23 | 25.63 | -3.78 [-8.40, +0.42] | 93 / 143 / 2 |
| unix | 1.77 | 1.41 | 2.94 | 7.14 | 9.66 | 16.39 | -9.66 [-14.71, -5.04] | 81 / 156 / 1 |

#### Half B

| Model | NDCG@10 | MRR@10 | R@10 | R@50 | R@100 | R@200 | ΔR@50 [95% CI], pp | Gold rank better / worse / tied |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| e5 | 6.42 | 5.67 | 8.79 | 16.32 | 25.94 | 33.47 | +0.00 [+0.00, +0.00] | 0 / 0 / 239 |
| mini | 3.43 | 2.56 | 6.28 | 11.30 | 16.74 | 25.10 | -5.02 [-10.04, +0.00] | 85 / 152 / 2 |

Development costs use seconds for model load and full indexing, milliseconds for single-query timing, and MiB for memory and storage. Each sampled working set covers the entire process. The query phase follows indexing on A, so it can retain allocator memory. Timing excludes download and Docker startup.

| Model | Load s | Index s / docs per s | Index CPU core-equivalents | Encode mean / P50 / P95 ms | Search mean ms | Retrieval mean ms | Peak index / query MiB | Matrix MiB | Truncated docs / A queries |
| --- | ---: | --- | ---: | --- | ---: | ---: | --- | ---: | --- |
| e5 | 8.65 | 2600.7 / 3.37 | 3.37 | 366.7 / 376.0 / 448.0 | 2.09 | 368.8 | 1135.9 / 789.5 | 25.7 | 587 / 155 |
| small | 5.58 | 1237.2 / 7.08 | 3.16 | 458.8 / 458.7 / 603.8 | 2.72 | 461.5 | 886.6 / 776.2 | 12.8 | 587 / 155 |
| bge | 4.84 | 1248.5 / 7.02 | 3.25 | 409.2 / 435.3 / 639.5 | 2.36 | 411.5 | 911.9 / 785.9 | 12.8 | 587 / 158 |
| mini | 5.53 | 460.8 / 19.02 | 3.41 | 123.0 / 117.2 / 161.3 | 2.65 | 125.6 | 800.3 / 678.8 | 12.8 | 2061 / 233 |
| unix | 2.88 | 3449.1 / 2.54 | 3.69 | 1128.9 / 1197.5 / 1304.4 | 3.33 | 1132.3 | 1115.9 / 828.1 | 25.7 | 624 / 158 |

The development Recall@50 versus warm retrieval latency Pareto frontier contains e5, mini. This descriptive comparison uses point estimates. The registered gates also constrain uncertainty, indexing time and memory.

Qualifying development alternatives: none. Locked finalist: mini. The development file includes the six individual gate outcomes and the three warm timing repeats.

| Model | Post-K50 NDCG / MRR | Gold passed / improved | Known incorrect passes | Attempts / timeouts / infrastructure errors | Mean / P95 verification s | Composed mean / P95 s | Container peak MiB |
| --- | --- | --- | ---: | --- | --- | --- | ---: |
| e5 | 15.19 / 14.85 | 35 / 25 | 2 | 11950 / 119 / 0 | 0.624 / 1.192 | 1.753 / 2.469 | 810.1 |
| mini | 10.31 / 10.25 | 24 / 21 | 0 | 11950 / 44 / 0 | 0.417 / 1.116 | 0.517 / 1.210 | 414.5 |

Post-K50 paired NDCG@10 difference was -4.89 pp, 95% interval [-9.32, -0.46]. Passed gates: combined_cost, known_wrong, infrastructure. Failed gates: development, confirmation_recall, confirmation_post_ndcg.

Confirmation examples with the largest upward and downward rank changes (query, E5 rank, finalist rank): [['q2024', 6551, 1087], ['q37', 326, 6553]]. The complete paired score files preserve every transition and confidence interval. Known-incorrect counts use the existing independent witnesses. Other non-gold passes have unresolved behavioral correctness.

