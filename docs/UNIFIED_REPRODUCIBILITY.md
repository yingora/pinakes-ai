# Public demo, evidence inspection and reproducibility

## Run the existing public application

The runnable repository is the Full-derived public showcase, not the completed Unified implementation. Follow [PUBLIC_RUNTIME_GUIDE.md](PUBLIC_RUNTIME_GUIDE.md#quick-start) for the existing Python 3.12 reference setup, constrained developer/web installation and explicit model preparation. Run commands from the repository root.

With dependencies and cached embedding/reranker assets prepared, and host Ollama providing `qwen3.5:4b`:

```sh
streamlit run streamlit_app.py
```

Select the bundled fictional `deployment/demo-vault` and **Demo** mode in Admin, choose a separate writable runtime, and explicitly build the index. The [three-minute demo](DEMO.md) walks through owner evidence, a documented negative result and an unsupported serial-number question. These fictional fixtures are illustrative, not protected historical cases or a model-quality benchmark.

Initial model/dependency preparation may need network access; normal offline use requires the assets already cached. This documentation task did not install the application, load models, build an index, ask demo questions or start a service. Public dated validation remains [separate](VALIDATION.md).

## Inspect research evidence without running RAG

The [aggregate CSV](research-evidence/aggregate_results.csv) is an exact289-row public-safe projection of P2: no individual protected cases, questions, reference answers, source passages or private provenance paths. Result IDs bind plots/captions to rows; the original supporting records remain privately retained. [Profile parameters](research-evidence/profile_parameters.json) are a path-free documentation reference, **not an executable `--config` file**.

Read phase, condition, unit, numerator/denominator, rubric, validation status and unresolved bounds together. Missing or N/A is not semantic zero. `change_pp` is a rate difference where comparable;0–3 ratings are not percentage accuracy. Frozen F5 targets are criteria, not another experimental arm.

Historical benchmark scores cannot be reproduced end to end from this repository because the protected corpus/reference/model/index assets are not supplied. The public Aurora demo creates its own index and cannot stand in for the 209-document research corpus. Ongoing Adaptive RAG materials are excluded.

## Reproduce the six figures

Use the separate [figure workflow](FIGURE_GUIDE.md), its pinned plotting dependencies and the supplied public-safe CSV. It executes no application, retrieval, generation or benchmark. This is the only computation performed by P3 apart from document/static integrity checks.

## Later application validation is still blocked

A future source release requires applicable licensing/redistribution authorization, a complete package/import/dependency closure and new clean-environment runtime evidence. See [specific actions and completion evidence](UNIFIED_RELEASE_BOUNDARIES.md). Those actions are not executed or declared complete here; P3 stops at documentation and figures.
