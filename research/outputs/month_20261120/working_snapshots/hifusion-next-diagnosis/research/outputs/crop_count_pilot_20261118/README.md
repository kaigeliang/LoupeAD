# Four vs nine crops: development pilot

User-requested comparison; clean VisA candle and pipe_fryum, K=4 reference images, seeds 17/29/43, historical 50 fit and separate 50 threshold normal images per class. Each arm uses its own fitted scales and threshold. Dataset is previously exposed development data, not independent confirmation or the final course protocol.

Four corner crops and nine crops have the same 4/7 source width and height. The nine crop positions add edge centers and center to the original corners. Changed spatial overlap and reference-bank capacity confound crop number. Both use the original whole-image mask, overlapping-region mean, normal-scaled equal whole/local fusion and scoring. See [protocol](PROTOCOL.md).

Results are class means across three reference selections, in percent:

| Class | Crops | Image AUROC | Recall | FPR | Recall at descriptive <=5% test FPR | Pixel AP | Pixel AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|
| candle | 4 | 95.34 | 83.33 | 8.00 | 77.67 | 36.21 | 98.57 |
| candle | 9 | 95.62 | 85.00 | 9.00 | 75.33 | 36.59 | 98.55 |
| pipe_fryum | 4 | 99.49 | 96.33 | 6.00 | 96.33 | 54.64 | 99.41 |
| pipe_fryum | 9 | 99.66 | 98.67 | 7.33 | 98.33 | 53.05 | 99.38 |

Recall and FPR use each arm's own normal-calibrated threshold. Test-normal 5% thresholds are descriptive, not deployable; actual FPR is 5% candle and 4% pipe_fryum. Pixel metrics use 448 nearest masks and 131072-bin approximation, including normal images; two bin resolutions differ by at most 0.0000369 in metric fraction. Full per-seed TP/FP and metrics: [evaluation](evaluation.json).

Nine crops improve mean image AUROC slightly in both categories but reduce pipe_fryum pixel AP and increase mean calibrated FPR in both. These are descriptive small-scope comparisons, not evidence either is globally best or statistically superior. Five added views increase theoretical feature extraction and matching workload; no matched end-to-end single-arm latency was measured.

Four-crop scores and thresholds passed full historical parity for all rows and seeds: max absolute errors candle 5.23e-5 and pipe_fryum 1.004e-4 under 2e-4 + 1e-5*|score|. A separate reviewer independently recomputed 12 image AUROCs and threshold counts; maximum AUROC difference 1.11e-16. Pixel bin sensitivity checked, not independently recomputed. Frozen producer ran on shared RTX A6000, 7420 views, about 746.7 s and 4.05 GiB peak allocated; joint 4/9 run time is not a per-arm benchmark. Raw artifacts remain at `kliang-server:~/runs/crop_count_4v9_20261118/`; [seal](seal.json), [input hashes](input_seal.json), [producer](produce.py), and [evaluator](evaluate.py) are copied here. No training.
