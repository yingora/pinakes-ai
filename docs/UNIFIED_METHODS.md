# Research methodology and evaluation definitions

The completed Unified study examined where required information is lost between source documents, candidate admission, selection, transmitted context and answers. Its retrospective research questions are not presented as preregistered hypotheses. F4's later quality ratios and critical-error rules were frozen before opening the final evaluation questions.

## Data and experiment boundaries

| Evidence | Design | Interpretation |
|---|---|---|
| Native Minimal / Full | Preserved systems, historical records and native replay | Models, prompts, chunks, indexes and budgets differed; historical Minimal context is a Top-5 proxy. No single-module causal ranking. |
| Unified development | Nine known teacher-feedback cases, 90 required facts; twelve additional known diagnostics in later stages | Repeated inspection and shared evidence groups limit generalization. Diagnostics are not independent held-out data. |
| F1 model comparison | Same captured evidence/prompt; verified saved 4B arm versus new 9B requests | More controlled than native-system comparison; output populations, run timing and unresolved judgments still differ. |
| F5 final evaluation | Eight internally AI-constructed questions, source-only reference frozen before serial single-attempt generation | Internal researcher-led, AI-assisted review; explicit deviation from the original independent-review prerequisite. |
| Safari post-delivery A/B | Fourteen familiar-topic questions; fixed A-before-B, whole configurations | Exploratory, provisional holistic ratings; neither component ablation nor independent held-out evaluation. |

The frozen synthetic corpus had 209 documents and 435 chunks. Protected questions, reference answers, passages, reviewer ledgers and raw interactions are not distributed. Public aggregates support inspection, not complete benchmark reproduction.

## Definitions

| Measure | Numerator / denominator |
|---|---|
| Required-fact recall (R) | Completely answered required facts / required facts, preserving necessary qualifiers; partial receives zero. |
| Transmitted-evidence recall (E) | Required facts completely supported by actual transmitted context / required facts. Selected/prepared/capacity-admissible support is labeled separately. |
| Factual precision (P) | Corpus-supported verifiable claims / extracted verifiable claims. |
| Faithfulness (F) | Claims supported by supplied evidence / extracted verifiable claims. Corpus truth is not the same as actual-context support. |
| Constraint satisfaction (C) | Satisfied explicit question constraints / applicable constraint opportunities. |
| Appropriate uncertainty (U) | Appropriate source-grounded uncertainty / designated uncertainty opportunities. |
| Relevance | Relevant verifiable claims / extracted claims; F5 allocation partly reconstructed with AI assistance. |
| Critical groups | Reviewed material issue groups under a separate zero-tolerance acceptance rule. Not a prevalence estimate, injury count or sum of all ordinary errors. |

Optional details are not penalized as required omissions. Unsupported is not automatically false. Unresolved annotations retain lower/upper bounds, which are **not confidence intervals**. Early claim segmentation and atomic-v2 are not pooled; source-appended delivered answers are distinguished from raw-model answers.

Percentage-point change is `100 × (comparison ratio − baseline ratio)`. Relative rate change divides that difference by the baseline ratio and is N/A for a zero baseline. Neither implies significance or general superiority. Timing boundaries, fixed order, caching and output length are recorded separately.

## Final criteria and review qualification

F4 required R≥63/90, E≥74/90, P≥171/177, F≥170/177, C≥25/27, U≥3/4 and relevance≥9/10, using exact ratio comparisons against the actual F5 denominators. Critical errors and unresolved critical concerns each had to be zero. All seven quality dimensions and critical reliability failed.

F5 fact labels received actual researcher confirmation. Some exact atomic claim wording and relevance allocation were AI-reconstructed; precision remains provisional. Internal confirmation does not create independent external or domain-expert validation. Mechanical preservation of raw text does not cancel semantic failure.

Sources: [public-safe aggregate CSV](research-evidence/aggregate_results.csv), especially Q019–Q121, Q256–Q302 and Q399. [Experiments](UNIFIED_EXPERIMENTS.md) · [Failure analysis](UNIFIED_FAILURE_ANALYSIS.md)
