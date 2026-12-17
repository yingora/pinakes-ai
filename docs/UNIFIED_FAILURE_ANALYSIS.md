# F5 held-out failure analysis

**Final scientific/quality and critical reliability acceptance: FAIL.** Formal restricted-demonstration acceptance and general laboratory deployment remained FAIL. The evaluation was internal researcher-led and AI-assisted, not independent third-party validation.

## Results against frozen gates

| Measure | Observed | Frozen ratio | Minimum passing count | Result |
|---|---:|---:|---:|---|
| Required recall |61/102 (59.80%)|63/90|72/102|FAIL|
| Transmitted-evidence recall |76/102 (74.51%)|74/90|84/102|FAIL|
| Precision, provisional |166/187 (88.77%)|171/177|181/187|FAIL|
| Faithfulness |166/187 (88.77%)|170/177|180/187|FAIL|
| Relevance |168/187 (89.84%)|9/10|169/187|FAIL|
| Constraints |11/18 (61.11%)|25/27|17/18|FAIL|
| Appropriate uncertainty |4/12 (33.33%)|3/4|9/12|FAIL|

Acceptance uses exact fractions, not display rounding. The eight single-attempt requests completed with zero retries; execution success and byte preservation did not make their answers reliable. Some exact atomic claim wording and relevance allocation were AI-reconstructed; precision remains provisional. Original numerical gates and the explicit internal-review deviation were preserved.

![Observed F5 fact-set partition](../figures/05_f5_failure_analysis.png)

All 61 completely answered facts were in the complete-evidence set. Therefore the 41 incomplete answers partition exactly into:

- **26 facts without complete transmitted evidence.** Core sources could exist in the candidate pool yet miss bounded selection; some selected headers lacked necessary tail sections. Corpus absence was not established.
- **15 facts with complete evidence but incomplete answers.** Scope, qualifiers or bindings could fail despite sufficient transmitted support.

No selected-to-transmitted source-text loss was observed in these runs. This does not isolate a unique ranking module or explain hidden model attention/reasoning. These are observed boundaries, not a population causal model.

## Critical reliability

Seven confirmed issue groups remained under a separate zero-tolerance gate. They involved historical/current applicability, scientific scope, freeze/state distinctions, necessary qualifications, measurement-population binding and preservation of rejected-result status. They are not seven injury events, seven people, or a count of every ordinary error. Zero unresolved reviewed materiality concerns does not mean zero errors or exhaustive risk discovery.

The seven groups overlap semantic outcomes and are not added to the 41 incomplete facts. High precision, source citations, full raw-text retention or complete evidence alone cannot establish operating authorization or scientific approval.

## Supported future priorities—not new experiments

1. Preserve core-document/qualification sections under fixed budgets and measure displaced evidence.
2. Test actor/status/time/scientific-scope binding and calibrated uncertainty on controlled equal-evidence cases.
3. Use independently authored questions and suitable domain adjudication, preserving reviewer identity, disagreement and claim-level qualification.

These are recommendations from the completed failure analysis. No follow-up inference, benchmark or remediation was executed for P3. Protected questions, reference answers and private source passages remain absent.

Data: [Q115–Q121, Q267–Q302 and Q399](research-evidence/aggregate_results.csv). [Methods](UNIFIED_METHODS.md) · [Engineering acceptance is separate](UNIFIED_ENGINEERING.md)
