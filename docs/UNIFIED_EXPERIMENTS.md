# Controlled comparisons, ablations and negative findings

All numbers here belong to completed historical research. They do not measure the corrected public application or this documentation proposal. [Methods and denominators](UNIFIED_METHODS.md) · [Aggregate data](research-evidence/aggregate_results.csv)

![Known development results with U5 separated](../figures/03_development_results.png)

## Local contrasts

| Contrast | Required recall | Evidence support | Decision and limitation |
|---|---:|---:|---|
| U0 → U2 metadata |32/90 → 46/90|39/90 → 52/90|Retain literal scope. R+15.56pp, E+14.44pp; precision/faithfulness slightly declined and new attribution errors remained. |
| U2 → U3 coverage |46/90 → 46/90|52/90 → 52/90|Do not promote diversity alone; P 170/178→167/180. |
| U4 native → grounded prompt |46/90 → 48/90|52/90 unchanged|Reject prompt promotion; uncertainty 5/13→3/13 and new errors. |
| Contemporary U4 → U6 original |54/90 → 63/90|65/90 → 74/90|Same atomic-v2 comparison; each +10.00 pp. Combined structural selection retained. |
| U6 original → labels |63/90 → 62/90|74/90 unchanged|Original presentation retained. Enumeration expansion also not promoted. |
| U6 → U7 identity |63/90 unchanged|74/90 unchanged|Known identity diagnostic and capacity admission improved; no teacher-set recall gain. |
| U7 → direct KG |63/90 → 61/90|74/90 → 75/90|Do not promote an evidence gain that did not produce reliable answer improvement. |

U1 added infrastructure without a new semantic score. U4's original E63/90 and later reviewed E65/90 are both preserved: the latter is relabeling of already-transmitted support. U5's delivered R61/90 versus raw 54/90 came from source material, not improved raw generation. These records are not a single cumulative causal learning curve. Early and atomic-v2 claim precision are not pooled.

## What made comparisons controlled—and where controls were incomplete

The project separately examined fixed-pool selection, oracle candidate admission, fixed-source evidence transport and original versus captured rewritten queries. Later studies separated budget from prompt, passage membership from presentation, and model size under the same evidence.

The original admission-by-selection factorial interaction remained incomplete because new candidates lacked captured native reranking scores. Some transport conditions changed character budget as well as clipping. Oracle source conditions are diagnostics, not deployable retrieval algorithms. Single attempts and fixed execution order do not support variance or causal latency estimates. Native Minimal/Full comparisons also differed in models, chunks, prompts, indexes and budgets.

## Why additional complexity was not promoted

![Retained versus rejected research interventions](../figures/04_intervention_decisions.png)

- **Planner/controller:** retained candidate answers/context matched U7. Final five guarded graph queries added no evidence. A conservative controller over-rejected 8/21 known questions; capacity-admissible support fell to 33/90 from selected74/90. A retrieval-diagnostic field called `transmitted_E` does not prove a new model transmission.
- **Verification:**43 actual model calls across native/verifier conditions yielded no acceptable semantic judgment batches. Effective known-error flagging was 0/12. Semantic accuracy/FPR lack a usable denominator; this is not measured0% semantic accuracy.
- **Correction/guard:** source excerpts increased delivered coverage, including U10 R 70/90 versus raw 63/90, while original errors and historical-applicability concerns remained. Quotations did not establish corrected reasoning or current authorization.
- **Rewriting:** six of 21 proposals met a conservative surface rule. Initial dual prepared support fell to 71/90 through unique-tail loss; an integrity fallback restored74/90. No validated net gain crossed the answer-generation gate: new answer metrics are N/A, not recycled U7 scores.
- **4B versus 9B:** under same-evidence comparison, conservative R was 63/90 versus 59/90; unresolved ranges63–65/90 and 59–64/90 overlap. E was 74/90 in both. P171/177 versus 226/233 uses different output populations. This did not establish a reliable replacement or universal small-model superiority.

These negative findings apply to the tested implementations, corpus, models and budgets, not entire method families. Experimental interfaces remain implemented but disabled in U7.

## Post-delivery A/B: a separate exploratory protocol

![Exploratory A/B with distinct denominators](../figures/06_exploratory_ab.png)

Fourteen familiar-topic questions compared ordinary default A with full U7 B in fixed A-before-B order. Runtime success was A 14/14 and B 13/14. Provisional0–3 means were 25/14=1.786 and 29/13=2.231; on 13 common-success pairs they were 23/13=1.769 and 29/13=2.231. One B budget block had no semantic score. Pair outcomes: A 0 wins, B 6, ties 7, indeterminate 1.

There were 28 page Ask submissions but27 generations. AI-assisted holistic scores are not formal precision/recall. No significance, general superiority, single-module effect or causal speedup is established; order/cache/output-length confounds remain. The exploration did not change F5/F6/F7 conclusions.
