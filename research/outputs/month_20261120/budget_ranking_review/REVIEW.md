# Independent budget-ranking audit

**Numerical audit PASS. Frozen decision: INCONCLUSIVE_STOP. No follow-up experiment is authorized by the gate.**

The independent script uses only the standard library and NumPy, with no producer imports. It computes exact subset probabilities from integer `math.comb` counts over greater/equal/less categories, including smoothed tie handling. It independently regenerates all 500 nested calibration permutations and deployments, the macro/class/reference-seed summaries, 10,000 paired test-image bootstrap draws, simultaneous intervals and the stop decision.

- 12,650 integrity and identity checks passed.
- All compared arrays, statistics, intervals and decisions matched; maximum absolute numerical discrepancy was 1.3322676295501878e-15.
- The audit accessed archived score metadata and frozen manifest labels only; no GPU, source images or pixel GT masks.
- The result is conditional on the fixed calibration pool, reference sets and development classes. Calibration subsets and reference slots do not create independent test datasets.

## Observed ordering

The AD-minus-AC expected macro TPR gaps, in percentage points, were:

| Readout | Free calibration | B20 | B40 | B60 |
|---|---:|---:|---:|---:|
| Deterministic | +13.833 | +7.384 | +12.670 | +13.364 |
| Smoothed expectation | +13.861 | +13.071 | +14.190 | +14.151 |

All eight simultaneous TPR-gap intervals are strictly positive. The expected macro ordering did not reverse when calibration images were charged. This is not a failure to determine the sign of the TPR gaps.

The frozen risk-comparability rules nevertheless fail. In the deterministic free-calibration comparator, AD FPR is 10.685% and AC FPR is 13.111%; AC exceeds the 12% macro cap, and their absolute difference is 2.426 percentage points, exceeding the 2-point matching tolerance. Every deterministic regime fails risk matching. Only the smoothed B20 regime passes its own risk checks; its free-calibration comparator does not.

Consequently, the protocol cannot assign its formal no-stable-reversal status, which requires risk-qualified free-calibration and budget comparisons. It must retain **INCONCLUSIVE_STOP**, despite the observed expected TPR gaps all having the original sign.

## Wording and limits

Recommended conclusion: “In this fixed development screen, the overall ordering averaged over calibration subsets did not reverse when calibration samples were charged. The prespecified risk-comparable comparison was not established, so the formal result remains inconclusive.”

Do not claim that there were no individual deployment reversals. At B20, 49 of 500 paired deterministic calibration deployments reversed the free-calibration sign (9.8%); under smoothed expectation this occurred once (0.2%). Neither approaches the required 80% stability. B40 and B60 had zero such reversals. These are conditional simulation frequencies, not new independent datasets.

The smaller deterministic B20 TPR gap is sensitive to the finite-rank readout, but the experiment does not support a stable aggregate reversal. Do not turn smoothed expectation into a new proposed deployment method, loosen the FPR cap after seeing AC at 13.111%, redefine the stop status as NO_SIGNAL, or extrapolate from these two pipelines and six exposed classes to the general value or failure of budget-aware evaluation.

Artifacts in this directory: `independent_audit.py`, `independent_receipt.json`, and `independent_bootstrap.npz`.
