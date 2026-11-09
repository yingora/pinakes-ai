# Feature selection

This is a new-root candidate exported from the reviewed final code file tree. No old Git objects or parent history are imported. Examples in code/tests use neutral fictional aliases.

| Component | Disposition | Reason |
| --- | --- | --- |
| Markdown structure, 2000/250 chunks, source spans | Retain and repair | Stable ingestion; explicit schema-3 rebuild for front matter and line mapping |
| Local MiniLM + Chroma, BM25, RRF | Retain | Complementary dense/lexical retrieval with application-owned interfaces |
| Global-query local CrossEncoder | Retain | Historical need-aware reranking regressions do not justify replacement |
| Adaptive budgets, bounded complements | Retain | Existing tested application pipeline; budgets stay bounded |
| Wikilink document graph | Retain as bounded option | Useful link navigation; no claim of ontology reasoning |
| Integrated hierarchy | Retain as opt-in | Case-level complementarity, no established aggregate Combined advantage |
| Citation checks, abstention, structured fact interpretation | Retain | Provenance and exact-field safeguards; not semantic proof |
| Post-generation coverage repair | Default off | Additional latency; no claim of general quality benefit |
| Minimal logging and feedback | Adapt | Opt-in, cross-platform SQLite counts/ratings; no raw content or export |
| Minimal Query Rewrite / second index | Exclude | No controlled benefit; extra LLM call and duplicate pipeline |
| Sprint 21.4/21.5 experimental interventions | Exclude from runtime | Not ready; selected stable remote source predates these modifications |
| F1/F2 fusion, need-aware CE/protected evidence | Exclude | Negative final-evidence results |
| Ontology/YAGO | Separate research, not shipped here | No verified runtime KG/RAG gain; no dump, curated internal mapping or service dependency |
| Raw Vault-derived evaluation outputs | Exclude from current tree | Data rights not established; remain in original research/history |
| Generic evaluation/benchmark engines | Retain | Reusable algorithms and CLI; synthetic unit tests and tiny fictional demo cases |

Original raw fixtures remain in the original project and existing private history, outside this candidate. Four tests requiring repository-specific historical datasets are excluded, while the remaining evaluator, role/scope and generation-benchmark unit tests are retained. Historical-only test modules are not shipped as runtime validation. Historical audit reports and aggregate scores stay in the separate private research archive and are not part of this candidate.

The clean-root planner also excludes a narrow numeric-setting/physical-cause rule copied from one historical research scenario. Historical-causal questions use the existing generic cause/observed-evidence/current-practice decomposition instead. Associated tests now use newly authored fictional timing examples; no old quality score is transferred to this changed behavior.
