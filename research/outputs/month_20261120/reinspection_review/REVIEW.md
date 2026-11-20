# Independent selective-reinspection review

**Numerical audit PASS. Frozen scientific decision: TRADEOFF_STOP.**

The independent implementation imports no producer modules. It rebuilt the fit scalers, rank49 thresholds, all quota/hash routes, all 100 random-policy realizations, seven stored prediction events and sixteen evaluation events. It then recomputed every policy metric, fixed-old-decision oracle, all 5,000 paired bootstrap draws, eight simultaneous intervals and every decision gate.

- 22,130 integrity/identity checks passed.
- All 1,738 numerical comparisons passed; maximum absolute discrepancy was 1.4210854715202004e-14.
- No GPU, new encoder, source image or pixel GT mask was used by the audit. Existing image labels and map-only component summaries were used for evaluation.

## Serialization recovery

The original evaluation computed and saved the arrays, per-cell metrics and oracle records, then failed because a NumPy boolean could not be serialized to JSON. Its exit code 1 and log remain preserved. The separate recovery code reconstructed the summary from those saved artifacts and converted NumPy scalars to native JSON types; it did not rerun scoring, routing or bootstrap sampling. Independent verification confirms the recovery's 13 pre-existing input files remained byte-identical and the recovered summary hash matches its receipt. The independent reconstruction agrees with the recovered decision.

## Primary result

Clean macro performance, in percent:

| Policy | Recall | FPR | Joint small-component hit rate |
|---|---:|---:|---:|
| No reinspection | 79.611 | 5.407 | 42.069 |
| Discrepancy, 25% quota | 80.056 | 6.722 | 42.200 |
| Random, same quota | 80.007 | 5.331 | 43.189 |
| Near-threshold margin, same quota | 84.833 | 6.296 | 44.553 |
| Full second branch | 85.278 | 5.870 | 49.526 |

The fixed-old-decision oracle has enough opportunity: 110 distinct clean source images were base-FN/second-TP under at least one reference seed; its separate recall objective has an optimistic macro gain of 8.389 percentage points. This is a development-only fixed-decision switch diagnostic, not a bound on recalibrated policies or a deployable router.

The actual candidate gains only 0.444 percentage points of clean recall and 0.131 points of joint small-component hit rate over the base. Their simultaneous intervals cross zero. Relative to the near-threshold control, candidate recall is lower by 4.778 points, with simultaneous interval [-6.722, -2.944] points. No benefit gate passed except the two-of-three-seed sign criterion; the class support criterion failed.

The stop is not merely low statistical power. The candidate violates explicit tradeoff protections: pipe_fryum clean recall falls by 8.667 points, beyond the -5-point class limit. Brightness and shift conditions increase macro FPR over the base by 6.093 and 3.204 points, beyond the +2-point tolerance. Class recall protection fails in all four conditions.

## Attribution and claims to avoid

Across the three repeated reference seeds, the candidate has 63 rescue events and 55 newly missed anomaly events on clean data. Of the 63 rescues, 40 occur on images that were not reinspected. Among selected images, there are 23 rescues and 46 newly missed events relative to the old base decisions.

At the candidate's final threshold, the counterfactual that keeps the base branch everywhere has recall 82.556%; actual switching lowers this to 80.056%. Under this same-threshold comparison, second-branch switching creates 12 rescue events and 57 loss events. Thus the small net gain over the old baseline must not be presented as evidence that the proposed discrepancy identifies valuable second measurements. Threshold changes and branch switching have different contributions.

All those counts are sums of image-seed events, not counts of unique independent images. Map-only small-component counts permit count-level comparisons but cannot certify which individual components were retained or exchanged. The 25% quota yields about 24.778% mean routing after integer flooring; it is a second-pass request fraction, not measured latency or FLOPs savings.

The near-threshold control performed better on the observed clean comparison, but this screen did not register a separate promotion test for that control. Do not promote it post hoc or use 10%/50% diagnostics to rescue the failed primary candidate. The result applies to this frozen discrepancy router, branch mixing and empirical batch calibration on six exposed classes; it does not disprove all selective reinspection.

Artifacts: `freeze_review.json`, `independent_audit.py`, `independent_primitives.py`, `independent_receipt.json`, `independent_reconstruction.json`, `independent_bootstrap.npz`, and `recovery_review.json`.
