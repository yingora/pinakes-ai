# Pinakes AI

**Local RAG engineering and evidence-centered research for Markdown laboratory knowledge.**

Research notes are useful only when an answer preserves the right evidence, person, time and scientific scope. Pinakes explores that problem through a runnable public application and a separately completed Unified research prototype.

**Led by Ying Chen as an AI-assisted research and engineering project.** Ying contributed to research decisions, system design, experiments, result review, failure analysis and engineering validation; ChatGPT/Codex assisted analysis, implementation, testing and documentation.

### Research at a glance

| Historical Unified evidence | Finding | Scope |
|---|---|---|
| Metadata retrieval | Required recall **32/90 → 46/90 (+15.56 pp)** | Nine known development cases; provisional annotations |
| Structural selection | Required recall **54/90 → 63/90 (+10.00 pp)** | Contemporary, same-rubric development comparison |
| Final internal held-out evaluation | Required recall **61/102**; evidence recall **76/102** | **All seven quality gates FAIL; seven critical issue groups** |

These are **historical research results, not measurements of the current public runtime**. F6 engineering acceptance was **PASS WITH LIMITATIONS**; F7 document closeout was PASS. Neither overrides F5 scientific/reliability failure. [Definitions and controls](docs/UNIFIED_METHODS.md) · [Results and negative experiments](docs/UNIFIED_EXPERIMENTS.md)

## Three distinct deliverables

- **Runnable public showcase:** Dense + BM25 fusion, bounded document-link expansion, local CrossEncoder/Ollama, original-line citations and incremental indexing. It has its own [dated validation](docs/VALIDATION.md).
- **Completed Unified research:** Minimal-first typed pipeline, explicit metadata scope, structural/entity selection and inspectable evidence transport. Its unpublished source and disabled experimental modules **are not included in this application**.
- **Public-safe research evidence:** This documentation, aggregate data and reproducible figures. It contains no protected benchmark, raw interactions, model weights or blocked application source.

![Project evolution and version boundaries](figures/01_project_evolution.png)

Minimal and Full were preserved as native baselines; Unified tested controlled alternatives and retained an explicit U7 profile. The public showcase is a separate tree. [Version mapping](docs/UNIFIED_VERSIONS.md)

## My contributions

- Led project direction and delivery; participated in architecture, technical choices, experiment design, metrics and acceptance criteria.
- Reviewed results and critical cases, contributed to failure analysis, and used positive and negative findings to guide research decisions.
- Coordinated environment configuration, engineering validation and handover with AI-assisted implementation and automation.

These statements describe leadership and participation, not sole code authorship, upstream-model invention or independent third-party evaluation. [Contribution detail](docs/UNIFIED_CONTRIBUTIONS.md)

## Architecture, methods and lessons

The **public application** uses hybrid retrieval → bounded evidence → local generation, exposing source spans through a shared application service. The **historical U7 profile** uses original-query metadata scope → dense ranking → bounded structure/identity selection → complete evidence → one native 4B generation. Ordinary Unified defaults differ from U7. [Architecture figure](figures/02_unified_architecture.png) · [Public technical guide](docs/PUBLIC_RUNTIME_GUIDE.md)

Research separated required facts, transmitted evidence, precision, faithfulness, constraints, uncertainty and critical errors. Native comparisons were followed by controlled budget, selection, presentation and model experiments. Additional KG, planning, verification, correction and rewriting did not establish reliable replacements for U7.

In F5, **41** incompletely answered facts partitioned into **26** lacking complete evidence and **15** with complete evidence but incomplete answers. Availability and citations alone did not establish reliable use or current applicability. [Failure analysis](docs/UNIFIED_FAILURE_ANALYSIS.md) · [Engineering limits](docs/UNIFIED_ENGINEERING.md)

## Run the public demo; reproduce the figures

Follow the [fictional Aurora demo](docs/DEMO.md) and [public setup guide](docs/PUBLIC_RUNTIME_GUIDE.md#quick-start): prepare Python, cached model assets and host Ollama, then launch `streamlit run streamlit_app.py`. This starts the public application, **not Unified**. No application or model was run during this documentation preparation.

The [figure workflow](docs/FIGURE_GUIDE.md) uses public-safe aggregate data and a separate plotting environment. Protected evaluation assets are absent, so the historical benchmark scores are not end-to-end reproducible from this repository.

## Publication status, license and attribution

Unified application publication remains blocked pending applicable licensing/redistribution authorization, a complete installation dependency closure and clean-environment runtime validation. [Concrete actions and boundaries](docs/UNIFIED_RELEASE_BOUNDARIES.md)

The existing public distribution retains its [MIT license](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md). They do not automatically license unpublished Unified extensions or model weights. This is a research prototype, not autonomous scientific approval or current equipment authorization. Ongoing Adaptive RAG and provisional AR3.1 results are outside this completed-project evidence package.
