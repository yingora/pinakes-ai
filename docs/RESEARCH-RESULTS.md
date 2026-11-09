# Historical synthetic research results

The maintainer has confirmed that the historical Vault and evaluation suite were constructed as Fake Vault / Synthetic Data; no confidential real laboratory Vault was used. Fictional people and experiments in those fixtures are test content. This source confirmation supersedes earlier uncertainty notes about those fictional records.

These are saved results of the research implementation, not a new quality evaluation of the current showcase runtime. The frozen suite had 72 cases: 62 answerable cases and 10 exact-field traps. A previous audit parsed 128 JSON artifacts and recomputed 56 aggregate checks; that establishes arithmetic consistency, not semantic correctness. Only aggregate metrics are supplied here; original research branches retain the full experimental record.

| Experiment | Recorded result | Decision |
| --- | --- | --- |
| Sprint 21.6 chunk size | 2000/250: MRR 0.8696; Hit@1/3/5 77.42/95.16/100%; macro final proxy recall 44.19%; mean pre-generation 0.665s | Keep the smallest tested ceiling preserving this corpus; larger settings emitted the same 1074 chunks |
| Sprint 21.7 retrieval capacity | Selected Hybrid/Hierarchy/Combined final proxy recall 57.32/56.05/57.32%; Combined cost more | No established aggregate Combined advantage |
| Sprint 21.8 fusion | F0/F1/F2 chunk proxy recall 57.96/56.05/54.14%; F1 net -3 targets, F2 net -6 | Keep F0 within this frozen comparison |
| Sprint 21.9 actual context | 66/157 targets survived the rendered context, 42.04% | Candidate recall overstates evidence actually shown to the generator |
| Sprint 21.10 reranking | Global/need-aware/protected variants retained 66/64/63 targets; zero recoveries over Global | Do not promote the interventions |

21.6 macro averages, later target-weighted chunk proxies, and actual rendered-context checks have different denominators/observation stages. Thus 57.96% chunk proxy recall and 42.04% rendered-context target recall are compatible, not alternative reports of the same metric. The ten exact-field traps are a small curated control, not a universal hallucination claim. Latencies are observed historical single-run values and cannot be compared as controlled cross-hardware speed measurements.

The showcase has corrected parsing/line mapping, schema 3 and a generic historical-causal query path. It does not inherit the research branch's narrow numeric/physical-cause rule. Historical metrics must not be assigned to this changed runtime without a new frozen/held-out evaluation. Tests validate engineering behavior; model answer quality still needs source-based human review.

Aggregate snapshot: [historical-summary.json](../benchmarks/historical-summary.json). New work should compare local rerankers on frozen candidates and budgets, measuring rendered evidence retention, semantic support, regressions and warm/cold latency.
