# HiCrop across three feature extractors

The study compares the same 1-shot and 4-shot reference draws (seeds 0, 1 and 2) on 2,162 VisA test images across 12 categories and 1,725 MVTec AD test images across 15. Numbers are category-macro percentages averaged across the three draws. Standard deviations across draws and pixel AUROC are in [support_summary.csv](support_summary.csv).

## Findings

Using the same two-depth rule, eight reference rotations, normalized cosine retrieval and half-weight background raised pixel AP over the original configuration in all twelve backbone/dataset/shot combinations. Paired improvements range from 1.51 to 12.23 percentage points. On VisA DINOv3 at four shots, image AUROC rose from 89.63 to 94.59 and pixel AP from 55.66 to 59.78.

Within the shared WideResNet pipeline on VisA, keeping the original depth gives 41.82 / 46.90 pixel AP at 1 / 4 shots. Adding the earlier depth with the same hard mask gives 41.15 / 46.54. The gain over the native configuration therefore depends on the retrieval and foreground changes. Removing the mask from the shared two-depth MVTec WideResNet gives 90.98 / 92.48 AUPRO. Halving background distances gives 81.25 / 83.91, below the native 85.81 / 90.12. A common localization rule can raise pixel AP while hurting region coverage.

The original DINOv2 runs reproduced the archived seed-level anchors to within 0.01 percentage point. Pixel metrics use two histogram resolutions for a numerical sensitivity check. The largest per-cell difference across pixel metrics was 0.114 point for the depth runs and 0.009 point for the full/half support controls.

## Design

The original DINO pipeline uses normalized cosine retrieval, eight reference rotations and a DINOv2 whole-query PCA foreground mask. The original WideResNet pipeline uses unnormalized Euclidean retrieval, unrotated references and full-image support. 'Shared retrieval' uses cosine distance on normalized local descriptors and eight rotations for all three. 'PCA' always uses the same DINOv2 foreground extractor. 'Full image' scores the entire image after stitching the same four source windows. It uses crop descriptors for retrieval.

The two-depth rule performs nearest-neighbor matching within each depth, then averages the two anomaly maps. For DINO the taps are the last and third-last transformer blocks. For WideResNet each descriptor concatenates layer2 and layer3 features, taken either at the stage endpoints or two residual units before each endpoint. These are different network architectures, and the DINOv2 and DINOv3 models also differ in size, input resolution and pretraining.

The depth rule was fixed before the cross-encoder runs, following the VisA DINOv3 observation. The shared WideResNet retrieval experiment followed the native WideResNet VisA result. The full-image support experiment followed examination of MVTec DINOv2 AUPRO. The half-weight background comparison followed inspection of the hard and full-support results. Its foreground weight is 1 and background weight is 0.5, fixed across all groups. These are development comparisons on previously examined benchmarks. No test label or anomaly mask is an input to prediction.

## VisA

| Encoder | Setting | 1-shot pixel AP | Image AUROC | AUPRO | 4-shot pixel AP | Image AUROC | AUPRO |
|---|---|---:|---:|---:|---:|---:|---:|
| DINOv2-S/14 | Original | 44.79 | 91.15 | 94.03 | 48.78 | 93.80 | 95.32 |
| DINOv2-S/14 | Two depths, shared retrieval, PCA | 47.28 | 92.39 | 94.91 | 51.10 | 94.74 | 96.00 |
| DINOv2-S/14 | Two depths, shared retrieval, full image | 42.23 | 90.23 | 94.04 | 46.75 | 92.33 | 95.42 |
| DINOv2-S/14 | Two depths, shared retrieval, half-weight background | 47.23 | 92.28 | 95.03 | 51.09 | 94.56 | 96.13 |
| DINOv3-B/16 | Original | 51.18 | 85.14 | 86.88 | 55.66 | 89.63 | 90.23 |
| DINOv3-B/16 | Two depths, shared retrieval, PCA | 55.81 | 91.99 | 94.64 | 59.64 | 94.63 | 95.88 |
| DINOv3-B/16 | Two depths, shared retrieval, full image | 53.19 | 91.46 | 94.49 | 57.64 | 94.08 | 95.86 |
| DINOv3-B/16 | Two depths, shared retrieval, half-weight background | 55.91 | 91.98 | 94.81 | 59.78 | 94.59 | 96.05 |
| WideResNet-50-2 | Original | 33.45 | 84.71 | 87.23 | 42.19 | 89.85 | 90.98 |
| WideResNet-50-2 | Original depth, shared retrieval, PCA | 41.82 | 86.62 | 90.78 | 46.90 | 90.94 | 93.34 |
| WideResNet-50-2 | Two depths, shared retrieval, PCA | 41.15 | 85.87 | 90.27 | 46.54 | 90.69 | 93.04 |
| WideResNet-50-2 | Two depths, shared retrieval, full image | 38.16 | 85.22 | 86.09 | 42.80 | 89.70 | 88.67 |
| WideResNet-50-2 | Two depths, shared retrieval, half-weight background | 41.21 | 85.82 | 90.21 | 46.59 | 90.65 | 93.07 |

## MVTec AD

| Encoder | Setting | 1-shot pixel AP | Image AUROC | AUPRO | 4-shot pixel AP | Image AUROC | AUPRO |
|---|---|---:|---:|---:|---:|---:|---:|
| DINOv2-S/14 | Original | 51.66 | 94.19 | 72.05 | 54.03 | 96.40 | 72.81 |
| DINOv2-S/14 | Two depths, shared retrieval, PCA | 51.63 | 94.05 | 72.15 | 54.66 | 96.39 | 73.01 |
| DINOv2-S/14 | Two depths, shared retrieval, full image | 63.77 | 96.14 | 94.37 | 66.84 | 98.01 | 95.23 |
| DINOv2-S/14 | Two depths, shared retrieval, half-weight background | 59.23 | 95.69 | 90.04 | 62.71 | 97.78 | 91.44 |
| DINOv3-B/16 | Original | 50.12 | 91.13 | 69.16 | 54.08 | 95.07 | 71.26 |
| DINOv3-B/16 | Two depths, shared retrieval, PCA | 53.66 | 93.87 | 71.88 | 57.22 | 96.82 | 72.95 |
| DINOv3-B/16 | Two depths, shared retrieval, full image | 67.65 | 95.63 | 94.85 | 71.21 | 98.18 | 95.94 |
| DINOv3-B/16 | Two depths, shared retrieval, half-weight background | 62.35 | 94.94 | 90.52 | 66.27 | 97.74 | 92.16 |
| WideResNet-50-2 | Original | 48.94 | 85.82 | 85.81 | 54.98 | 91.58 | 90.12 |
| WideResNet-50-2 | Original depth, shared retrieval, PCA | 47.30 | 86.18 | 69.37 | 50.74 | 88.92 | 70.59 |
| WideResNet-50-2 | Two depths, shared retrieval, PCA | 47.05 | 85.89 | 69.16 | 50.69 | 88.70 | 70.50 |
| WideResNet-50-2 | Two depths, shared retrieval, full image | 59.55 | 92.22 | 90.98 | 63.55 | 95.31 | 92.48 |
| WideResNet-50-2 | Two depths, shared retrieval, half-weight background | 52.20 | 88.42 | 81.25 | 56.49 | 91.33 | 83.91 |

## Interpreting the foreground mask

The mask retained 99.1% of VisA and 74.1% of MVTec AD defect pixels, averaging first within anomalous images and then across categories. [Per-category coverage](mask_coverage.csv) and [single-draw examples](support_examples.jpg) give the distribution and spatial context. Each example is the median-coverage anomalous image in its named category, with identical color limits for the two heatmaps within a row.

## Reproduce

On the experiment host, run from `/mnt/data/kaigeliang/hicrop_cross_encoder_20261119` using the existing project weights and runtime. The RGB entry point accepts normal reference images from one category and one or more test images. Use a fresh output directory.

```bash
./predict.sh --encoder v3 --arm equal_mean --reference normal.png --query test.png --output prediction --full-support
```

Use `--half-background` for fixed half-weight background or omit both flags for the original support policy. Select `v2`, `v3` or `wrn_common` for the shared retrieval protocol, or `wrn` for the native Euclidean comparison. [RGB parity](predict_parity.json) tests a real normal and anomalous image for each supported setting. The maximum absolute heatmap difference against the archived grids across these checks was 3.6e-06.

[Depth-only results](summary.csv) · [Depth-only paired effects](changes.csv) · [Seed-level depth results](per_draw.csv) · [Full- and half-support per-class, per-seed results](support_per_class_seed.csv) · [DINOv2 anchor checks](anchor_check.csv).
