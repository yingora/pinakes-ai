# Reproducible research figures

Six figures use consistent DejaVu Sans typography, navy/teal evidence colors, orange intervention/capacity cues and red failed-acceptance cues. PNG is used by GitHub Markdown; SVG and PDF provide standalone vector exports. Labels and captions are in English.

All plotted numbers come from the P2 public-safe [aggregate CSV](research-evidence/aggregate_results.csv). [figure_manifest.json](../figures/figure_manifest.json) records exact result IDs, plotted values, input hash and output hashes. Qualitative diagrams summarize the documented architecture/version boundaries, not measured algorithmic gains.

| Figure | Purpose and interpretation | Exports |
|---|---|---|
| 01 Project evolution | Separates Minimal/Full research, completed Unified, the existing runnable public tree and the documentation proposal. Arrows do not establish Git ancestry or transferable scores. | [PNG](../figures/01_project_evolution.png) · [SVG](../figures/01_project_evolution.svg) · [PDF](../figures/01_project_evolution.pdf) |
| 02 Unified architecture | Explicit retained U7 path, default-profile distinction, private diagnostic boundary and disabled experiments. It is not application source included in this repository. | [PNG](../figures/02_unified_architecture.png) · [SVG](../figures/02_unified_architecture.svg) · [PDF](../figures/02_unified_architecture.pdf) |
| 03 U0–U7 development | R/E with 90-fact denominators; U1 has no new score; U5 delivered guard output is separated from native records. U4's E63→reviewed65 is relabeling. No cross-rubric precision chart. | [PNG](../figures/03_development_results.png) · [SVG](../figures/03_development_results.svg) · [PDF](../figures/03_development_results.pdf) |
| 04 Retention decisions | Retained components versus rejected/disabled promotions. Each finding keeps its own protocol; implemented interfaces were not deleted or automatically promoted. | [PNG](../figures/04_intervention_decisions.png) · [SVG](../figures/04_intervention_decisions.svg) · [PDF](../figures/04_intervention_decisions.pdf) |
| 05 F5 failure partition |102 required facts =61 complete answers +15 complete-evidence/incomplete-answer +26 without complete evidence. Seven critical groups are a separate failed gate, not extra fact counts or injury events. | [PNG](../figures/05_f5_failure_analysis.png) · [SVG](../figures/05_f5_failure_analysis.svg) · [PDF](../figures/05_f5_failure_analysis.pdf) |
| 06 Exploratory A/B | Runtime success uses14 attempts/profile; provisional ordinal ratings use13 common-success pairs; pair outcomes include the budget block. No significance, formal precision/recall or causal speedup. | [PNG](../figures/06_exploratory_ab.png) · [SVG](../figures/06_exploratory_ab.svg) · [PDF](../figures/06_exploratory_ab.pdf) |

## Generate

From a checkout containing this proposal, use a separate plotting environment:

```sh
python3.14 -m venv .figure-env
# Activate the new environment using your shell's venv activation command.
python -m pip install -r tools/figure-requirements.txt
python tools/generate_research_figures.py
```

The script resolves paths relative to itself, reads only the supplied aggregate CSV/profile reference, and writes `figures/`. It imports Matplotlib, not Pinakes or a model provider. A temporary Matplotlib cache is used unless `MPLCONFIGDIR` is set. Do not mix this plotting environment with the public application's Python 3.12 reference environment.

P3 reference rendering used CPython 3.14 on macOS ARM 64, Matplotlib 3.10.8 and the versions in [figure-requirements.txt](../tools/figure-requirements.txt). These dependencies were installed into an isolated plotting environment; no application/model dependencies or weights were prepared. Font, colors, SVG hash salt and export metadata are fixed. Same-environment deterministic reproduction is checked; cross-platform byte-identical rendering is not certified.

## Scientific display rules

Count/percentage axes start at zero. Exact fractions are annotated. Annotation bounds are not confidence intervals and are left in the CSV rather than drawn as estimated statistical uncertainty. No standard errors, p-values or repeated-run variance are fabricated. Ordinal0–3 ratings are not normalized into “accuracy improvement.” Latency is not plotted as an optimization result because order/cache/output-length confounds remain.

The source data and figures are historical research evidence. Generating them does not rerun or independently validate any RAG experiment. F5 FAIL and F6 PASS WITH LIMITATIONS remain unchanged.
