# Versions, modules and metric ownership

The documentation proposal is based on draft PR #1 at `a3cf54bd917a2f5a7c76f4658331fce632021a58`, whose base is public `main` commit `2fccfdd5cd578ab309470396398312b330d56501`. The PR was observed open/draft and unmerged; P3 made no GitHub changes. The completed Unified implementation remains frozen at `e6ca9da0cae38cf1a79324f34f5fef218e219200`.

![Project evolution and deliverable boundaries](../figures/01_project_evolution.png)

| Version / configuration | Implemented or selected behavior | Correct evidence attribution |
|---|---|---|
| Original Minimal | Recorded native rewrite → dense Top5; original question for generation | Historical/native teacher-case records; saved historical context is a proxy. |
| Original Full | Dense/BM25, fusion, document graph/hierarchy/reranking and bounded formatting; recorded replay configuration differs from Minimal | Confounded native-system comparison, not a single-module causal effect. |
| Existing runnable public showcase | Hybrid/RRF, bounded document-link expansion, CrossEncoder, local Ollama, corrected original-line citations, incremental indexing and optional content-free metadata feedback | Its own dated public validation/CI. No Unified module in the inspected public tree; Unified/F5 scores are not assigned to it. |
| Completed local Unified | Typed original-query dense core, shared private JSONL service, metadata/structure/entity and optional U8–U11 experiments | Completed research implementation and its own development/F5/F6 records; unpublished code not added here. |
| Explicit final U7 | metadata_dense, deterministic adaptive_intent5/10, combined section/actor-time selection, query identity, original presentation and compact_on_overflow | R63/90 and E74/90 are development references; F5 final evaluation failed. KG/rewrite/guard/verification/correction/planner/controller off. |
| Ordinary Unified default | dense_baseline/fixed5/native; structural/entity layers off; legacy capacity policy | Different configuration from U7; not automatically promoted by final reporting. |
| Partial public-safe evidence package | Sanitized aggregates, documentation, fictional examples and integrity checks | No installable Unified application, protected benchmark or new RAG runtime validation. |

The public and frozen source trees had 106 common paths, 60 byte-identical and 46 changed, with 444 local-only and 16 public-only paths. This establishes file differences, not Git ancestry. A shared package version 0.1.0 or shared names do not transfer features, licenses or measured quality.

Document Wikilinks are not the U8 semantic graph. Public deterministic query planning is not U9 or ongoing Adaptive RAG. Public answer/citation sanitation is not accepted U10 semantic verification. Implemented experimental switches are not retained/active features merely because files exist.

The preserved source records identify Minimal revision `68fe3117bab9f11c60a5384836f5ff04df2b92d6` and Full preservation tag commit `413f4be7786d695c43471c7fab8f67a1014ce240`; P3 did not re-audit other original repositories. No hosted public application was exercised during P3.

Primary public sources: [pinned README](https://github.com/yingora/pinakes-ai/blob/2fccfdd5cd578ab309470396398312b330d56501/README.md), [public application](https://github.com/yingora/pinakes-ai/blob/2fccfdd5cd578ab309470396398312b330d56501/src/pinakes/application.py), [configuration](https://github.com/yingora/pinakes-ai/blob/2fccfdd5cd578ab309470396398312b330d56501/src/pinakes/config.py), [documentation PR](https://github.com/yingora/pinakes-ai/pull/1).
