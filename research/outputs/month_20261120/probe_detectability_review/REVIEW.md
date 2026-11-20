# Independent Stage A review

Result: **numerical audit PASS; scientific decision INCONCLUSIVE_STOP; Stage B is not allowed by the frozen gate.**

The independent script imports no producer modules. It rebuilt the eight ECDF pools from fit probe rows, all 64 screen cells, per-class and macro rank correlations, four binary AUC strata, all 2,000 stratified source-image bootstrap draws, percentile intervals and every gate. Its Spearman implementation uses pairwise average ranks, AUC uses positive-negative comparisons, and ECDF uses independent left/right insertion bounds.

- 4,658 integrity/structural/arithmetic checks passed.
- All 803 files listed in the inference receipt were locally available and their hashes matched.
- Maximum absolute numeric discrepancy against the producer: 2.7755575615628914e-16.
- The original failure receipt records `Historical parity cache absent` after 34 forwards. The recovery records 900 forwards; the disclosed cumulative total is 934.
- No GPU, source images, real test data or GT were accessed by this review. Array bytes were hashed, not used for a fresh feature/map computation.

## What the observations support

Probe visibility and held-out synthetic challenge response have a positive continuous rank association in this fixed normal-only screen: class rho values are 0.427209 (candle) and 0.613678 (capsules); macro rho is 0.520444, source-cluster 95% CI [0.280873, 0.676164]. The gain over the strongest fixed control is 0.383808 at the point estimate, but its bootstrap interval [-0.072419, 0.440026] crosses zero. The latter interval was diagnostic, not an additional preregistered continuous gate; it still prevents a confident claim of demonstrated superiority to the controls.

The binary target is not estimable with adequate outcome diversity: hit counts across candle 0.5/1.0 and capsules 0.5/1.0 are 0, 0, 0, 1 out of 32 each. No baseline-positive edits were censored. Three of four AUCs and the macro AUC are undefined. The one defined stratum's AUC 0.709677 compares 31 misses against a single hit and cannot establish useful miss prediction. Every macro-AUC bootstrap draw remains undefined.

`candidate_nonconstant=false` is a composite producer field: it requires both defined macro rho and defined macro AUC. It **does not mean V is constant**. Each class has 28 distinct V values among 32 anchors: candle range [0, 0.7421875], capsules range [0, 0.8359375]. Continuous bootstrap metrics have all 2,000 valid draws. The actual support failures are binary outcome diversity and consequently undefined macro AUC/its bootstrap.

## Interpretation traps

1. Neither “the mechanism passed” nor “the mechanism is disproved” follows. There is a continuous synthetic-response association, while the registered detectability/miss-prediction decision cannot be identified at the original thresholds.
2. There are 16 screen source images, not 128 independent experiments. Anchors and strengths share sources. The interval conditions on the frozen fit ECDFs and does not include fit-sample or physical acquisition-group uncertainty.
3. Nonzero edit energy is not sufficient binary outcome support. All challenge edits were informative by the energy criterion, yet only one met the joint detection criterion. This does not establish that a real defect of equivalent energy would be missed.
4. Positive continuous correlation can reflect shared local image properties, energy normalization, the same detector representation, and nonlocal feature responses. It does not isolate a physical or uniquely local causal mechanism. No new control or exploratory result was allowed to rescue the registered gate.
5. The reported outside-ROI absolute response mass is large, but is integrated over a much larger area than the ROI. It should not be called proof of a locality failure without an area-aware analysis; equally, the current result cannot certify an isolated local blind spot.
6. Do not remove the localization condition, discard empty AUC strata, change thresholds/strengths, reverse the score, or pool the classes after seeing this result. Any follow-up would require a distinct preregistered experiment and would not retroactively pass this Stage A.

Descriptive decomposition of the existing joint target (not a new gate):

| Class / strength | Image threshold positive | Local support positive | Joint positive |
|---|---:|---:|---:|
| candle / 0.5 | 4 / 32 | 0 / 32 | 0 / 32 |
| candle / 1.0 | 4 / 32 | 0 / 32 | 0 / 32 |
| capsules / 0.5 | 0 / 32 | 0 / 32 | 0 / 32 |
| capsules / 1.0 | 1 / 32 | 1 / 32 | 1 / 32 |

Artifacts: `independent_receipt.json`, `independent_cells.json`, `independent_bootstrap.json`, and `independent_audit.py` in this directory.
