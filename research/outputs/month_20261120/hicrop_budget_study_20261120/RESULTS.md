# Four-shot input resolution and field of view

The frozen 4-shot study is complete. The MVTec AD nearest-neighbor run passed both historical anchors before the cross-scorer runs began. All comparisons use the baseline DINOv2-S/14 HiCrop, fixed whole-query foreground support and three paired reference draws. Whole-840 was selected on normal VisA images in the earlier HiFusion timing study, then transferred to MVTec AD at the same resolution.

| Dataset and geometry | Image AUROC | Pixel AP | AUPRO | Tiny coverage at 1% pixel FPR | Median latency (ms) |
|---|---:|---:|---:|---:|---:|
| VisA Whole-840 | 92.44 | 47.88 | 95.18 | 74.24 | 131.2 |
| VisA HiCrop | 93.80 | 48.78 | 95.32 | 75.65 | 122.8 |
| MVTec AD Whole-448 | 97.29 | 49.22 | 72.48 | 65.33 | 118.5 |
| MVTec AD Whole-840 | 97.39 | 53.27 | 73.46 | 72.23 | 253.2 |
| MVTec AD HiCrop | 96.40 | 54.03 | 72.81 | 70.35 | 256.9 |

On VisA, the paired class-bootstrap interval for the HiCrop image AUROC advantage over Whole-840 is +0.24 to +3.03 points. On MVTec AD it is −2.21 to −0.008 points, with an average difference of −0.99. Pixel AP and tiny-coverage intervals span zero on both datasets. The VisA timings are from distinct sweeps. All three MVTec AD geometries were timed on the same shared RTX A6000 using the same 300 normals. These times apply to their respective implementations, weights, reference count and hardware conditions.

The MVTec run used all 1,725 test images and all 15 categories. The two archived Whole-448 and HiCrop image AUROC values were reproduced to floating-point precision; the largest pixel AP anchor discrepancy was 0.0014 percentage point. Category bootstrap intervals condition on these previously studied datasets and three reference draws.

## Does the anomaly score change the window effect?

Each entry is the four-window value minus Whole-840, in percentage points. Both views use the same four reference identities in each draw. Each scoring rule receives the same descriptors for a given view. The last column is a paired difference of differences across categories.

| Dataset | Metric | Nearest neighbor | Subspace residual | Change in window effect [95% interval] |
|---|---|---:|---:|---:|
| VisA | Image AUROC | +1.35 | +0.54 | −0.81 [−2.54, +0.74] |
| MVTec AD | Image AUROC | −0.99 | −1.49 | −0.49 [−2.02, +0.75] |
| VisA | Pixel AP | +0.90 | −2.22 | −3.12 [−4.69, −1.58] |
| MVTec AD | Pixel AP | +0.76 | −2.06 | −2.82 [−4.15, −1.64] |

Switching from cosine nearest-neighbor distance to a 99%-variance normal-subspace residual shifts relative pixel AP toward the whole image on both datasets. The scorer interactions for image AUROC and tiny-component coverage have intervals spanning zero on both. With the residual, median latency for Whole-840 and windows is respectively 133.0/166.9 ms on VisA and 223.0/229.1 ms on MVTec AD. All new normal-query timing sweeps used the same physical A6000. The controlled residual uses DINOv2-S/14 and the HiCrop readout. The paper reports the independently reproduced native SubspaceAD benchmark separately.

[All scorer interactions](scorer_interactions.csv) · [VisA subspace receipt](scores/visa/pca/evaluation.json) · [MVTec subspace receipt](scores/mvtec/pca/evaluation.json) · [Matched VisA analysis](paired_visa.csv) · [Matched transfer effects](transfer_effects.csv) · [Timing and metrics](transfer_summary.csv) · [MVTec NN receipt](scores/mvtec/nn/evaluation.json) · [Frozen phased protocol](protocol.md)
