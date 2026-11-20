# GATE-AD VisA12, seed 0

TAI run: `/mnt/data/kaigeliang/strong_baselines_20261118/gate_course/course_eval_seed0_v1/`; log: `gate_course_eval_seed0_v1.log` in the parent experiment root. Tmux session: `cv_gate_eval_seed0_20261118`.

The run reuses the 48 sealed checkpoints for K=1,2,4,8 and seed 0. Training identities are checked directly against the frozen course manifest. The exporter uses the author DINOv3-B backbone, the author's aspect-preserving resize and patch extraction, a shared query graph across K, and the restored per-K GAT. It preserves the official image score (top 1% of patch scores after cropping a three-patch border) and the native pixel map (bilinear resize to the original image extent, then Gaussian smoothing with sigma 4 at that extent). The pixel map is subsequently projected to the common 448 grid by bilinear interpolation. Test time masking follows the trained configuration (off).

A two-normal-image smoke test intercepts the official evaluator's arrays immediately before metrics and checks the native score and map against the exporter. Formal scoring reads only the course image identities and checkpoint data. Scoring is sealed before masks and labels are loaded for the evaluation. The evaluator uses 448 nearest-neighbor GT, image AUROC/AP, per-class thresholds from the held-out 20-normal q95 with strict comparison, and the same pixel AUROC, AP, and AUPRO@0.30 histogram implementation as the other course baselines with a two-resolution check. Aggregate over classes for each K. Seed 0 gives no estimate of variability across seeds.

Query timings in native score files combine shared feature extraction and all four scores, and are not per-method latency measurements.

All 48 VisA12 cells are complete. The score seal covers 2,402 query identities, including 240 calibration normals, scored under all four K settings. The two pixel histogram resolutions agreed within 0.000256 on all reported pixel metrics. The full results and provenance are in [results.json](results.json), [per_class.csv](per_class.csv), [scores_sealed.json](scores_sealed.json), and [smoke.json](smoke.json).

| K | Image AUROC (%) | Pixel AUROC (%) | Pixel AP (%) | AUPRO@0.30 (%) | Recall (%) | FPR (%) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 94.71 | 97.47 | 34.97 | 93.42 | 78.33 | 7.38 |
| 2 | 95.33 | 97.83 | 36.98 | 94.28 | 80.25 | 8.36 |
| 4 | 96.21 | 98.11 | 38.98 | 94.91 | 79.92 | 6.53 |
| 8 | 96.37 | 98.19 | 39.74 | 95.01 | 78.58 | 5.69 |
