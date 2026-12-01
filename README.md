# LoupeAD: View-Compatible Four-Window Retrieval for Training-Free Few-Shot Industrial Anomaly Detection

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Training-Free](https://img.shields.io/badge/Method-Training--Free-1F7A8C)](#4-training--evaluation-commands-part-1--part-2--part-3)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**AIAA3201 Project 2** — **Kaige Liang**, **Zhongqi Zhang**  
The Hong Kong University of Science and Technology (Guangzhou)

**LoupeAD** is a single, training-free, dataset-agnostic pipeline for few-shot industrial visual anomaly detection ($K \in \{1, 2, 4, 8\}$ normal references). On frozen DINOv2-S/14, we measured how local framing changes retrieval.

1. Downsampling before cropping retains **94.3% of the four-window pixel AP gain on VisA and 94.0% on MVTec AD**. In a separate equal-capacity experiment, cropped queries benefit most from cropped reference images.
2. The number of PCA components needed to retain 99% of reference variance rises in **all 27 categories**. Across four shot budgets, four-window retrieval improves pixel AP for cosine 1-NN and lowers it for 99%-variance PCA relative to whole-image input at 840 pixels.

The DINOv3-B/16 model (Part 3b) extracts four overlapping $4/7$ corner windows in a single frozen ViT pass, matches against a compact $32K$-view rotated normal bank via cosine 1-NN, stitches distances onto a shared $56\times56$ canvas, and reads out both **20-normal $q_{95}$-calibrated OK/NG decisions** ($s(I) = \mathrm{TopMean}_{31}(M^{(10)})$) and **$448\times448$ RGB-guided pixel heatmaps** ($M_{\mathrm{pix}} = \frac{1}{2}(M^{(10)} + M^{(12)})$, Guided Image Filter $r=8, \epsilon=0.04^2$)—with **zero training**, **zero routing hyperparameters**, and **zero dataset-specific heuristics**.

<p align="center">
  <img src="assets/fig3_loupead_method.png" width="96%" alt="LoupeAD pipeline diagram"/>
</p>

## Benchmark Results

All numbers below are macro-averaged across all shot budgets $K \in \{1, 2, 4, 8\} \times 3$ shared reference seeds (`0, 1, 2`) on identical split manifests (`benchmarks/splits/`). Official VisA and MVTec test results informed the windowing, spatial weighting and pixel refinement comparisons during development. Alarm calibration uses only the 20 reserved training normals per category. Image AUROC uses raw scores before thresholding.

| Benchmark | Method / Stage | Backbone / Mode | Image AUROC | Pixel AUROC | Pixel AP | AUPRO@0.30 |
|---|---|---|---:|---:|---:|---:|
| **VisA Core-6 (required)** | Template Difference (Part 1) | Pixel L1 (Free) | 62.81 | 78.41 | 9.89 | 48.35 |
| **VisA Core-6 (required)** | AnomalyDINO (Part 2) | DINOv2-S/14 (`agnostic`) | 96.06 | 97.98 | 46.00 | 95.43 |
| **VisA Core-6 (required)** | LoupeAD (Part 3a) | DINOv2-S/14 (`agnostic`, 32K) | 96.74 | 98.52 | 54.27 | 96.72 |
| **VisA Core-6 (required)** | **LoupeAD (Part 3b + RGB)** | **DINOv3-B/16 (mask-free, 32K)** | **97.43** | **99.19** | **69.58** | **97.24** |
| **VisA All-12** | AnomalyDINO (Part 2) | DINOv2-S/14 (`agnostic`) | 91.35 | 97.77 | 39.14 | 92.38 |
| **VisA All-12** | **LoupeAD (Part 3b + RGB)** | **DINOv3-B/16 (mask-free, 32K)** | **95.09** | **98.95** | **61.02** | **95.84** |
| **MVTec AD-15** | AnomalyDINO (Part 2) | DINOv2-S/14 (`agnostic`) | 96.98 | 81.08 | 47.47 | 71.60 |
| **MVTec AD-15** | **LoupeAD (Part 3b + RGB)** | **DINOv3-B/16 (mask-free, 32K)** | **97.42** | **97.99** | **71.04** | **95.75** |

- **Same-device efficiency (RTX A6000):** `134.2 ms` mean GPU latency (`126.1 ms` P50; `190.2 ms` end-to-end with 1-thread CPU RGB guided filtering), `1.71 GiB` peak VRAM, and `3.45 s` reference bank build.
- **20-normal $q_{95}$ calibration (VisA Core-6):** `10.8%` FPR / `90.0%` Recall vs. AnomalyDINO's `15.3%` FPR / `89.7%` Recall.

### Representative Visual Results

<p align="center">
  <img src="assets/fig1_teaser.png" width="48%" alt="Why local windowing favors 1-NN over PCA"/>
  <img src="assets/fig4_failure_analysis.png" width="48%" alt="Representative difficult and failure cases on VisA"/>
</p>

## Repository Structure

```text
├── loupead/                          # Core LoupeAD package (default mode="direct") + optional routed ablations
│   ├── __init__.py                   # Public exports: LoupeADDetector, geometry, guided filter, spectral, metrics
│   ├── backbone.py                   # DINOv3-B/16 wrapper (timm or Meta dinov3 hub repo + layers 10/12 hooks)
│   ├── detector.py                   # LoupeADDetector (32K bank, 4-window stitching, q95 calibration, OK/NG)
│   ├── geometry.py                   # 4/7 corner boxes, 8-view rotations, 56x56 overlap stitching, TopMean
│   ├── guided_filter.py              # Parameter-free O(HW) RGB Guided Image Filter (r=8, eps=0.04^2)
│   ├── metrics.py                    # Image/Pixel AUROC, Pixel AP, and 8-connected AUPRO@0.30
│   ├── routing.py                    # Optional multi-stage routing utilities for ablation (--mode hicrop_route)
│   └── spectral.py                   # Effective rank (erank) & 99%-variance spectrum (d99) diagnostics
├── scripts/
│   ├── predict_loupead.py            # Live OK/NG inference & 448^2 heatmap/overlay CLI
│   ├── eval_benchmark.py             # End-to-end VisA / MVTec benchmark evaluator (--mode direct | hicrop_route)
│   ├── eval_course_dinov2.py         # Official AnomalyDINO (Part 2) and DINOv2 four-window retrieval (Part 3a)
│   ├── eval_part1_template.py        # Part 1 Classical Template Difference (+ optional --ecc) evaluator
│   └── eval_spectral_mechanism.py    # Controlled eigenspectrum (erank / d99) mechanism audit on DINOv2-S/14
├── demo/
│   └── loupead_demo_walkthrough.mp4  # 35s 1080p animated walkthrough video
├── benchmarks/
│   ├── README.md                     # Protocol, backbone weights, and split documentation
│   └── splits/{visa,mvtec,realiad}.json  # Frozen K={1,2,4,8} x 3 seeds + 20-normal calibration manifests
├── assets/                           # Representative figures for README visualization
├── tests/
│   └── test_loupead.py               # CPU unit & end-to-end CLI verification suite (pytest)
├── LICENSE                           # MIT License
└── requirements.txt / pyproject.toml
```

## 1. Environment & Dependencies

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e '.[dev,timm]'
python -m pytest tests -q
```

Core dependencies: `torch>=2.1.0`, `torchvision>=0.16.0`, `numpy>=1.24.0`, `scipy>=1.10.0`, `pillow>=10.0.0`, `opencv-python-headless>=4.8.0`, and `timm>=1.0.20` (or Meta's local `dinov3` repository + weights).

## 2. Dataset Preparation & Model Weights

1. **VisA (official 1cls split; Core-6 required + All-12):** Download the VisA archive and prepare the official 1cls directory layout using [spot-diff](https://github.com/amazon-science/spot-diff):
   ```bash
   python utils/prepare_data.py \
       --split-type 1cls \
       --data-folder ./VisA \
       --save-folder ./VisA_pytorch \
       --split-file ./split_csv/1cls.csv
   ```
   Frozen reference selections (`K ∈ {1,2,4,8}`, seeds `0/1/2`) and the reserved 20 sorted normal calibration images per category are pinned in [`benchmarks/splits/visa.json`](benchmarks/splits/visa.json). See [`benchmarks/README.md`](benchmarks/README.md) for MVTec AD-15 (`benchmarks/splits/mvtec.json`) and Real-IAD (`benchmarks/splits/realiad.json`).
2. **Pretrained Backbones (Frozen):**
   - **Part 2 & Part 3a (`v2-S`):** `dinov2_vits14` with agnostic PCA query masking. Part 2 resizes the whole image to a 448-pixel short edge while preserving aspect ratio. Part 3a uses four square $448\times448$ crops (auto-downloaded via `torch.hub` from `facebookresearch/dinov2`).
   - **Part 3b (`LoupeAD v3-B`, primary):** `vit_base_patch16_dinov3.lvd1689m` (86M parameters, mask-free) loaded automatically via `--timm-name vit_base_patch16_dinov3.lvd1689m`, or locally via Meta's [`dinov3`](https://github.com/facebookresearch/dinov3) repository (`--dinov3-repo /path/to/dinov3 --weights /path/to/dinov3_vitb16_pretrain_lvd1689m-*.pth`; SHA-256 `c0089e8b5c02c67223cf517cb80fe8459d4382b82b44b9edf6f5d01ab48b4998`).

## 3. Demo Video & Live OK/NG Inference

- **Walkthrough Video:** Watch [`demo/loupead_demo_walkthrough.mp4`](demo/loupead_demo_walkthrough.mp4) (1920×1080, 35s animated walkthrough) demonstrating image scoring $s(I)$, 20-normal $q_{95}$ threshold calibration, `OK`/`NG` verdicts, and $448^2$ RGB-guided anomaly heatmaps.
- **Live Inference CLI:** Score arbitrary query images against $K$ normal references and 20 normal calibration images:
  ```bash
  python scripts/predict_loupead.py \
      --references ref1.png ref2.png ref3.png ref4.png \
      --calibration-normals cal_01.png ... cal_20.png \
      --queries test_ok.png test_ng.png \
      --timm-name vit_base_patch16_dinov3.lvd1689m \
      --save-maps \
      --output-dir outputs/loupead_live
  ```
  Outputs `predictions.json` (raw $s(I)$, $q_{95}$ threshold, `OK`/`NG` verdict), `*_heatmap.png`, and `*_overlay.png`.

## 4. Training & Evaluation Commands (`Part 1 -> Part 2 -> Part 3`)

> **Training:** None — all compared methods in this repository (Template Difference, AnomalyDINO, and LoupeAD) are **100% training-free** (no gradient updates or per-budget training script required).

- **Part 1 — Classical Template Difference.** The baseline resizes the shorter edge to 448, trims to a multiple of 14 and picks a template by 56×56 RGB mean squared error. It scores the top 1% of the smoothed 448×448 absolute RGB residual map before converting the map to FP16 for pixel evaluation. The optional `--ecc` runs the separate square-448 registration experiment.
  ```bash
  python scripts/eval_part1_template.py \
      --dataset visa --categories candle capsules cashew chewinggum fryum pipe_fryum \
      --data-root /path/to/VisA_pytorch/1cls \
      --shots 1 2 4 8 --seeds 0 1 2 \
      --eval-pixel \
      --output-csv outputs/part1_template_visa.csv
  ```
- **Part 2 — AnomalyDINO on the fixed VisA Core-6 draws.** Run from the LoupeAD repository root. The pinned AnomalyDINO source supplies the native short-edge 448 preprocessing, eight reference rotations, query foreground mask and original-resolution map rendering. The image score averages the top 1% of the masked native patch grid.
  ```bash
  python -m pip install scikit-learn matplotlib faiss-cpu
  git clone https://github.com/dammsi/AnomalyDINO.git outputs/AnomalyDINO
  git -C outputs/AnomalyDINO checkout bd7501c3923453021a14c2b0f41df51aeaf6311c
  python scripts/eval_course_dinov2.py --part 2 \
      --anomalydino-repo outputs/AnomalyDINO --data-root /path/to/VisA_pytorch/1cls \
      --shots 1 2 4 8 --seeds 0 1 2 --output-csv outputs/part2_visa.csv
  ```
- **Part 3a — Four-window DINOv2-S/14 on the same draws.** Each crop spans 4/7 of the source width and height. The four 32 × 32 distance grids are resized onto a common 448 × 448 canvas and averaged in overlapping regions. The whole-image foreground mask and Gaussian smoothing precede top-1% image scoring.
  ```bash
  python scripts/eval_course_dinov2.py --part 3a \
      --anomalydino-repo outputs/AnomalyDINO --data-root /path/to/VisA_pytorch/1cls \
      --shots 1 2 4 8 --seeds 0 1 2 --output-csv outputs/part3a_visa.csv
  ```
  Both commands default to the six required categories, verify calibration files, reference draws and test membership, and produce one row per category, shot and seed. The CSV gives image and pixel AUROC, pixel AP, AUPRO@0.30 and the 20-normal q95 operating point. Percentages are reported on a 0–100 scale. For an offline run, add `--dinov2-repo /path/to/dinov2 --weights /path/to/dinov2_vits14_pretrain.pth` to either command. The model checkpoint SHA-256 is `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`. The archived per-draw results use fractions and the filters `dataset=visa, method=anomalydino` and `dataset=visa, geometry=crop, rule=nn`, respectively. [Part 2 reference CSV](https://github.com/kaigeliang/LoupeAD/blob/2188ba4c9d95581577be93b1b25f80ebfc48d805/research/outputs/baseline_metrics_20261120/anomalydino/metrics/per_class_seed.csv) · [Part 3a reference CSV](https://github.com/kaigeliang/LoupeAD/blob/a402d8acb8be87d0f9774caf28aa2267d240eeee/research/outputs/hicrop_current/hicrop_budget_allshots_20261120/class_seed_metrics.csv)
- **Part 3b — DINOv3 LoupeAD Evaluation (`mode="direct"`, default; add `--mode hicrop_route` for routed ablation):**
  ```bash
  python scripts/eval_benchmark.py \
      --mode direct --precision fp32 --rotation-border opencv_reflect \
      --dataset visa --categories candle capsules cashew chewinggum fryum pipe_fryum \
      --data-root /path/to/VisA_pytorch/1cls \
      --shots 1 2 4 8 --seeds 0 1 2 \
      --eval-pixel \
      --timm-name vit_base_patch16_dinov3.lvd1689m \
      --output-csv outputs/loupead_visa.csv
  ```
  The VisA accuracy run uses FP32 feature extraction, reference banks and cosine matching, with OpenCV reflected borders for rotated references. To reproduce the MVTec AD accuracy configuration, run:

  ```bash
  python scripts/eval_benchmark.py \
      --data-root /path/to/mvtec_ad --dataset mvtec --mode direct \
      --precision mixed --rotation-border pillow_black --shots 1 2 4 8 --seeds 0 1 2 \
      --eval-pixel --output-csv outputs/loupead_mvtec.csv
  ```

  The reported DINOv3 efficiency benchmark uses mixed precision, Pillow black borders and batches of 16 reference views. To reproduce the two recorded 4-shot examples (cashew/000 and pcb2/032), run the Section 3 live command with `--precision mixed --rotation-border pillow_black --bank-batch-size 4` and the corresponding references and calibration normals. On CUDA, `mixed` uses BF16 encoder autocast and FP16 reference banks and matching. On CPU, it uses FP32. The direct benchmark defaults to the VisA accuracy settings on every dataset; routed benchmarks default to the deployment settings. The CSV records the precision, rotation mode and reference batch size. Pixel metrics use Pillow nearest-neighbor masks at 448×448 and 65,536 bins over [0, 2.0001] for AUROC, AP and 8-connected AUPRO@0.30.
  For both Part 1 and the DINOv3 Part 3 benchmark, each shot/seed pair uses the exact filenames in the published split and verifies the 20 reserved calibration normals. The commands above select the six course categories. Omit `--categories` for VisA-12. By default the evaluator recognizes published categories automatically. Use `--dataset custom` for new random draws or private data with overlapping category names.
- **Independent DINOv2-S/14 spectral diagnostic.** This command estimates effective rank and the 99%-variance dimension with its own reference draws. The report gives the archived 27-category study in its supplementary tables.
  ```bash
  python scripts/eval_spectral_mechanism.py \
      --data-root /path/to/VisA_pytorch/1cls \
      --dataset-name visa \
      --output-dir outputs/spectral_visa
  ```

## 5. Citation, Acknowledgements & License

```bibtex
@misc{liang2026loupead,
  title  = {LoupeAD: View-Compatible Four-Window Retrieval for Training-Free Few-Shot Industrial Anomaly Detection},
  author = {Kaige Liang and Zhongqi Zhang},
  year   = {2026},
  note   = {AIAA3201 Course Project, HKUST(GZ)},
  url    = {https://github.com/kaigeliang/LoupeAD}
}
```

Built upon open-source contributions from [DINOv2](https://github.com/facebookresearch/dinov2), [DINOv3](https://github.com/facebookresearch/dinov3), [AnomalyDINO](https://github.com/dammsi/AnomalyDINO), [VisA (`spot-diff`)](https://github.com/amazon-science/spot-diff), MVTec AD, and Real-IAD. Released under the [MIT License](LICENSE).
