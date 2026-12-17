# Engineering validation and deployment limitations

This page describes **historical Unified F6/F7 evidence**, not the existing public application's separate validation and not tests executed by P3. [Public application validation](VALIDATION.md) has its own source/date/platform scope.

## What F6 established

| Engineering boundary | Recorded evidence | Limit |
|---|---|---|
| Separate package | Actual Linux ARM 64 Unified image, non-root runtime, host Ollama, read-only knowledge/cache mounts and dedicated writable state | Not a new model server, source overlay or scientific reliability certificate. |
| Actual inference smoke | One default dense/fixed5/native request;1875 input and 85 output tokens | Non-benchmark question; not an extra U7 or held-out run. |
| Timing | Pipeline 23.306897 seconds; service/persistence23.324449 seconds | One observation, distinct boundaries, no general latency or optimization claim. |
| Persistence | Linked synthetic engineering feedback, valid export and stop/restart hash preservation | Synthetic event is not teacher/human-quality approval. |
| Focused suite |56/56 historical tests passed | Synthetic/mocked fixtures; targeted retests are a repeated subset. |
| Negative paths | Eight expected engineering failure checks passed | Explicit metadata-only fixtures for some missing-model/state paths; no scientific inference in those checks. |
| Failure repair | First image built but startup failed; copied image-source permissions repaired before healthy startup | Failure and focused repair remain part of the record. |

**F6 engineering acceptance: PASS WITH LIMITATIONS.** F6.3 did not perform a visual-browser run, real Windows runtime validation or additional U7 container generation. Explicit U7 configuration/digest preflight is not U7 generation acceptance. The historical full-repository suite retained 32 failures/errors; no entirely-green repository claim is made.

The later Safari exploration supplies its own recorded UI observations but does not rewrite F6.3's historical scope or establish Windows/quality acceptance. [A/B discussion](UNIFIED_EXPERIMENTS.md#post-delivery-ab-a-separate-exploratory-protocol)

F7's PASS is **document closeout**, preserving the scientific/reliability failures. P3 neither rebuilds the image nor operates host services, containers or the ongoing research session.

## Deployment and reproducibility boundaries

Unified has separate Dockerfile/Compose/readiness/launcher files in its unpublished source. Knowledge, index/sidecars and a complete embedding hub are required; new state must remain separate from sources and evaluation assets. Its JSONL can retain full context and raw/delivered text, unlike the public application's optional content-free SQLite metadata store. No such content is bundled here.

The constraints file was not a complete transitive hashed wheel lock. ARM 64 evidence does not certify AMD64, native Windows, fresh-machine installation or a different dependency/model stack. Model tags alone do not identify historical bytes. Temperature zero without a pinned seed and full environment does not guarantee byte-identical future answers.

No blocked application source, private configuration, model/cache/index assets, image or raw runtime logs are exported by this documentation change. See [specific remaining actions](UNIFIED_RELEASE_BOUNDARIES.md) before considering a future application package.

Aggregate references: Q313–Q322 and Q398 in [the public-safe CSV](research-evidence/aggregate_results.csv). Existing public application setup and historical claims remain in [PUBLIC_RUNTIME_GUIDE.md](PUBLIC_RUNTIME_GUIDE.md), not reassigned to Unified.
