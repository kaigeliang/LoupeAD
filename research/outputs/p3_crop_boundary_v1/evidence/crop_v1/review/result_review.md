# Independent result review — crop v1

Status: PASS; bounded development pilot meets the prespecified joint detection/localization gate. No further experiment, tuning, GPU use, commit, or push performed by this reviewer.

- Independent local sklearn recomputation agrees with all 12 remote image-metric rows; maximum numerical difference 1.11e-16. Input score artifact hashes and every downloaded result file hash verified.
- HiFusion versus AD_P macro Recall 78.5% → 82.5%, FPR 3.5% → 0.8333%, AUROC 95.545% → 97.175%. Across 200 anomaly and 110 normal images, FN43 → 35 and FP4 → 1. The readout-matched W control is also improved: Recall79.5%, FPR2.6667%, AUROC95.8467%.
- HiFusion PixelAP 53.1989% → 58.1276%, AUPRO@.05 85.7305% → 90.4701%; both selected classes improve on these two localization measures. The two histogram resolutions differ by at most 7.8950592e-06, below frozen .001 tolerance.
- Tradeoffs remain: anomalous-background pixel FPR .23285% → .29689%; normal-pixel FPR .001091% → .001505%. Capsules pixel AUROC changes from 98.11894% to 98.02925%. These do not invalidate the frozen gate but preclude claiming every metric improves.
- Original-detail attribution flag FAILS. HiFusion has lower PixelAP58.1276% than detail-deprived LoFusion58.5706%. Low-detail fusion itself also improves the baseline. Therefore the experiment supports this crop-plus-whole method on this pilot; it does not prove that preserved original high-frequency detail causes all the gains.
- Scope is two old development classes, one seed, clean condition only. Bootstrap intervals are conditional on these images and calibration choices. They are not selection-adjusted or independent confirmation. No current twelve-class/robustness/seed-stability claim is justified.

Evidence: ../results/summary.json, ../results/image_metrics.csv, ../results/pixel_metrics.csv, image_metric_check.json.
