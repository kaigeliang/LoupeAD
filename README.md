# LoupeAD: View-Compatible Four-Window Retrieval for Training-Free Few-Shot Industrial Anomaly Detection

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Training-Free](https://img.shields.io/badge/Method-Training--Free-1F7A8C)](#4-training--evaluation-commands-part-1--part-2--part-3)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**AIAA3201 Project 2** — **Kaige Liang**, **Zhongqi Zhang**  
The Hong Kong University of Science and Technology (Guangzhou)

**LoupeAD** is a single, training-free, dataset-agnostic pipeline for few-shot industrial visual anomaly detection ($K \in \{1, 2, 4, 8\}$ normal references). Controlled experiments establish two mechanistic laws behind local window retrieval:

1. **View-compatible local framing**—not raw pixel retention alone—drives **>94%** of the localization gain over whole-image matching.
2. **Local cropping inflates reference covariance spectra** ($d_{99}$ rises across all **27/27** VisA and MVTec AD categories), degrading linear 99%-PCA subspaces while nonparametric cosine 1-NN remains immune.

Inspired by an optical inspection loupe, LoupeAD extracts four overlapping $4/7$ corner windows in a single frozen ViT pass, matches against a compact $32K$-view rotated normal bank via cosine 1-NN, stitches distances onto a shared $56\times56$ canvas, and reads out both **20-normal $q_{95}$-calibrated OK/NG decisions** ($s(I) = \mathrm{TopMean}_{31}(M^{(10)})$) and **$448\times448$ RGB-guided pixel heatmaps** ($M_{\mathrm{pix}} = \frac{1}{2}(M^{(10)} + M^{(12)})$, Guided Image Filter $r=8, \epsilon=0.04^2$)—with **zero training**, **zero routing hyperparameters**, and **zero dataset-specific heuristics**.

<p align="center">
  <img src="assets/fig3_loupead_method.png" width="96%" alt="LoupeAD pipeline diagram"/>
</p>

## Benchmark Results

All numbers below are macro-averaged across all shot budgets $K \in \{1, 2, 4, 8\} \times 3$ shared reference seeds (`0, 1, 2`) on identical split manifests (`benchmarks/splits/`).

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

- **Same-device efficiency (RTX A6000):** `134.2 ms` mean GPU latency (`126.1 ms` P50; `190.2 ms` end-to-end with 1-thread CPU RGB guided filtering), `1.71 GB` peak VRAM, and `3.45 s` reference bank build.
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
pytest tests/test_loupead.py -v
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
   - **Part 2 & Part 3a (`v2-S`):** `dinov2_vits14` at $448\times448$ with `agnostic` foreground PCA masking (auto-downloaded via `torch.hub` from `facebookresearch/dinov2`).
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

- **Part 1 — Classical Template Difference Baseline (`+ --ecc` optional):**
  ```bash
  python scripts/eval_part1_template.py \
      --data-root /path/to/VisA_pytorch/1cls \
      --shots 1 2 4 8 --seeds 0 1 2 \
      --eval-pixel \
      --output-csv outputs/part1_template_visa.csv
  ```
- **Part 2 — Official AnomalyDINO Baseline ([`AnomalyDINO`](https://github.com/dammsi/AnomalyDINO), unchanged `dinov2_vits14`, $448^2$, `agnostic`):**
  ```bash
  # Inside the official AnomalyDINO repo with src/utils.py scoped to the 6 VisA Core categories:
  python run_anomalydino.py \
      --dataset VisA \
      --data_root /path/to/VisA_pytorch/1cls \
      --shots 1 2 4 8 --num_seeds 3 \
      --preprocess agnostic --eval_segm --faiss_on_cpu
  ```
- **Part 3 — LoupeAD Evaluation (`mode="direct"`, default; add `--mode hicrop_route` for routed ablation):**
  ```bash
  python scripts/eval_benchmark.py \
      --mode direct \
      --data-root /path/to/VisA_pytorch/1cls \
      --shots 1 2 4 8 --seeds 0 1 2 \
      --eval-pixel \
      --timm-name vit_base_patch16_dinov3.lvd1689m \
      --output-csv outputs/loupead_visa.csv
  ```
- **Controlled Spectral Mechanism Audit (`erank` / `d99` on DINOv2-S/14):**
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
