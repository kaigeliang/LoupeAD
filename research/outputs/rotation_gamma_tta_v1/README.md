# Rotation × digital brightness TTA: fixed development comparison

Four image-score arms use the same 12 encoded query views: original, four rotations, three fixed gamma brightness views, and all 4×3 combinations. Each arm gets its own same-size normal calibration; per-view scores are retained and the original foreground mask is aligned back for every view. The selected gamma values passed a normal-only saturation/contrast probe; earlier linear-gain values did not. Gamma changes tonal contrast and is not a physical change of lighting angle.

Simple TTA and averaging are established methods, including [Better Aggregation in Test-Time Augmentation](https://openaccess.thecvf.com/content/ICCV2021/html/Shanmugam_Better_Aggregation_in_Test-Time_Augmentation_ICCV_2021_paper.html); this screen is a baseline comparison, not an innovation claim. Combined requires three times as many query forwards as rotation only. There is no distinct 12-view rotation-only comparator, so compute and brightness diversity cannot be cleanly separated. The four arms change image scores; this screen makes no localization claim. Existing VisA data are historically exposed development, not independent confirmation.

A further related source, [TTA-AD](https://arxiv.org/abs/2206.02345), studies test-time augmentation consistency for out-of-distribution image detection rather than this industrial K4 score-average comparison. Its use of test-time augmented views is another reason not to claim the mere combination of transformations as new. The frozen screen evaluates the practical tradeoff only.

## Attempt 01: COMBINATION_SCREEN_CRITERIA_NOT_MET

The four-arm run completed 3,064 shared forwards in 506.65 s on kliang-server's shared RTX A6000, with 1,562,794,496 bytes peak PyTorch allocated GPU memory and no training. Scores were sealed before analysis; no GT mask was decoded. The same 48 normal and 48 anomalous development queries were scored for each seed, and the three seeds share those images. Each arm's threshold was the maximum of its own 32 normal calibration scores per class and seed.

| Arm | FP / 48 | FN / 48 | FPR | Recall | Macro image AUROC | Macro image AP | Query forwards |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 3.00 | 16.33 | 6.25% | 65.97% | 0.908565 | 0.910124 | 1 |
| Rotation | 3.00 | 13.67 | 6.25% | 71.53% | 0.923611 | 0.924050 | 4 |
| Brightness gamma | 3.00 | 16.33 | 6.25% | 65.97% | 0.906829 | 0.909072 | 3 |
| Rotation × gamma | 3.00 | 13.67 | 6.25% | 71.53% | 0.926505 | 0.925696 | 12 |

The combination minus rotation increased macro image AUROC by 0.002894 and image AP by 0.001646. It changed **zero of the 288 paired query/seed binary decisions** and did not achieve the predeclared reduction of at least one FN per 48. Two of seven fixed qualification gates failed; this combination stops at its original gate. Against brightness-only, it reduced mean FN by 2.67/48 with unchanged aggregate FP, but that comparison also includes the rotation contribution and reference seeds are not independent test sets. Per-class/seed [metrics](attempt01/analysis/metrics.json), [paired differences and transitions](attempt01/analysis/paired.json), and all [per-view scores](attempt01/view_scores.json) are retained.

The original and rotation arms exactly replayed all 672 respective prior scores. In 144 FAISS/GPU distance checks, the largest absolute difference was 1.163e-6; one nearest-index disagreement occurred for capsules, seed 43, 180° and gamma 1.1, with distance error 9.54e-7. Independent saved-score replay checked 8,064 views, 2,688 fused scores, 48 metric groups, 36 paired groups and seven gates; it did not independently re-encode views, compute masks or rerun FAISS. Ten local files matched remote SHA-256. The 506.65 s run includes shared-resource contention and parity checks, and is not a per-arm latency benchmark.

With one reference-bank build per comparison, the expected forward counts for these 224 query/calibration images are 600 original, 1,272 rotation, 1,048 brightness and 3,064 combination. The actual run reused 3,064 total forwards across all four arms. Twelve versus four query views is 3× query encoding work, not a measured 3× latency. No distinct equal-budget twelve-view rotation control was run; no causal separation from extra computation, pixel-localization result, novelty or independent-confirmation result is established.
