# LoupeAD: View-Compatible Four-Window Retrieval for Training-Free Few-Shot Industrial Anomaly Detection

**AIAA3201 Project 2** — Kaige Liang, Zhongqi Zhang  
The Hong Kong University of Science and Technology (Guangzhou)

LoupeAD is a training-free, dataset-agnostic few-shot anomaly detector and localizer ($K \in \{1,2,4,8\}$ normal references). Guided by our controlled finding that cropping preserves view-compatible framing ($>$94\% window gain retained) while inflating reference covariance spectra ($d_{99}$ increases across all 27/27 VisA and MVTec AD categories, favoring nonparametric 1-NN over 99\%-PCA), LoupeAD encodes four overlapping $4/7$ corner windows in a single frozen ViT forward pass, matches against a compact $32K$-view rotated normal bank via cosine 1-NN, stitches distances onto a shared $56\times56$ canvas, and reads out both calibrated image OK/NG verdicts ($s(I)=\mathrm{TopMean}_{31}(M^{(10)})$ with 20-normal $q_{95}$) and $448\times448$ RGB-guided pixel heatmaps ($M_{\mathrm{pix}}=\frac{1}{2}(M^{(10)}+M^{(12)})$, Guided Image Filter $r=8, \epsilon=0.04^2$).

<p align="center">
  <img src="assets/fig3_loupead_method.png" width="96%" alt="LoupeAD pipeline diagram"/>
</p>

## Headline Quantitative & Qualitative Results

| Benchmark (All-Shot Mean, $K\in\{1,2,4,8\}\times 3$ seeds) | Backbone / Mode | Image AUROC | Pixel AUROC | Pixel AP | AUPRO@0.30 |
|---|---|---:|---:|---:|---:|
| **VisA Core-6 (required)** | DINOv3-B/16 (mask-free, 32K) | **97.43** | **99.19** | **69.58** | **97.24** |
| **VisA All-12** | DINOv3-B/16 (mask-free, 32K) | **95.09** | **98.95** | **61.02** | **95.84** |
| **MVTec AD-15** | DINOv3-B/16 (mask-free, 32K) | **97.42** | **97.99** | **71.04** | **95.75** |

<p align="center">
  <img src="assets/fig1_teaser.png" width="48%" alt="Why local windowing requires 1-NN over PCA"/>
  <img src="assets/fig4_failure_analysis.png" width="48%" alt="Representative difficult and failure cases on VisA"/>
</p>

## Repository Structure

```text
├── hicrop_route/                 # Core LoupeAD package (default mode="direct") + optional routed ablations
├── scripts/
│   ├── predict_loupead.py        # Standalone LoupeAD CLI (fit + 20-normal q95 calibration + OK/NG + 448^2 maps)
│   ├── eval_benchmark.py         # End-to-end benchmark evaluation
│   ├── eval_spectral_mechanism.py# Controlled eigenspectrum (erank / d99) & 1-NN vs. 99%-PCA audit
│   ├── p1/ & course/             # Part 1 (Template Difference, ECC, Conv-AE) & Part 2 (AnomalyDINO) scripts
│   ├── visa12/ & mvtec_ad/       # Official 1cls VisA & MVTec AD data preparation scripts
├── demo/                         # Runnable offline/live OK/NG demo, interactive HTML viewer & MP4 walkthrough
├── anomaly_demo.zip              # Self-contained deliverable demo bundle
├── benchmarks/                   # Frozen K={1,2,4,8} x seeds 0/1/2 split manifests & protocol notes
├── report/loupead/               # CVPR LaTeX source, figures, ledger builder, and compiled main.pdf (14 pp.)
├── tests/                        # Unit & end-to-end tests (pytest)
└── requirements.txt / pyproject.toml
```

## 1. Environment & Dependencies

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e '.[dev,timm]'
pytest tests/test_loupead.py -q
```

- Core packages: `torch`, `torchvision`, `numpy`, `scipy`, `scikit-learn`, `opencv-python`, `Pillow`, `timm` (or Meta's `dinov3` local hub repo + LVD-1689M `dinov3_vitb16` weights).

## 2. Dataset & Model Preparation

1. **VisA (official 1cls split; required Core-6 + All-12):** Download VisA and prepare the deterministic 1-class splits/manifests using `scripts/p1/prepare_data.py` or `scripts/visa12/prepare.py`, matching the frozen manifests in `benchmarks/splits/visa.json`.
2. **MVTec AD (15 categories):** Extract to `<MVTEC_ROOT>` and verify splits against `benchmarks/splits/mvtec.json` (`scripts/mvtec_ad/prepare_dataset.py`).
3. **Frozen Backbones:**
   - **Part 2 & Part 3a (`v2-S`):** `dinov2_vits14` loaded at $448^2$ in `agnostic` foreground mode.
   - **Part 3b (`LoupeAD v3-B`):** `vit_base_patch16_dinov3.lvd1689m` via `--timm-name` or Meta DINOv3 checkpoint via `--dinov3-repo ... --weights ...` (see `benchmarks/README.md`).

## 3. Instant Runnable & Recorded Demo (`anomaly_demo.zip`)

Run the zero-download verified VisA OK/NG replay (computes $s(I)$, 20-normal $q_{95}$, `OK`/`NG` verdicts, and $448^2$ RGB-guided overlays):

```bash
python demo/run_loupead_demo.py --sample-bundle demo/sample_visa_cases.npz --output-dir demo/out
```

Live inference on custom images with $K$ normal references + 20 calibration normals:

```bash
python demo/run_loupead_demo.py \
    --references ref1.png ref2.png ref3.png ref4.png \
    --calibration-normals cal_01.png ... cal_20.png \
    --queries test_ok.png test_ng.png \
    --timm-name vit_base_patch16_dinov3.lvd1689m \
    --output-dir demo/out_live
```

Visual demo deliverables in `demo/`: `demo/loupead_demo_walkthrough.mp4` (recorded walkthrough), `demo/loupead_demo_viewer.html` (browser interactive viewer), and `anomaly_demo.zip`.

## 4. Reproduction Commands (Part 1 $\to$ Part 2 $\to$ Part 3)

- **LoupeAD CLI inference (`mode="direct"`, default):**
  ```bash
  python scripts/predict_loupead.py \
      --references ref1.png ref2.png ref3.png ref4.png \
      --calibration-normals cal_01.png ... cal_20.png \
      --queries test1.png test2.png \
      --timm-name vit_base_patch16_dinov3.lvd1689m \
      --save-maps --output-dir outputs/loupead_eval
  ```
- **Dataset benchmark evaluation (`LoupeAD` + optional Sec. 5.3 `--mode hicrop_route` ablation):**
  ```bash
  python scripts/eval_benchmark.py --mode direct --dataset visa --data-root /path/to/VisA
  ```
- **Part 1 (Template Difference) & Part 2 (official AnomalyDINO) frozen course audit:**
  ```bash
  python scripts/course/prepare.py && python scripts/course/evaluate.py && python scripts/course/benchmark.py
  ```
- **Mechanistic covariance & 1-NN vs. 99\%-PCA audit:**
  ```bash
  python scripts/eval_spectral_mechanism.py --dataset visa --data-root /path/to/VisA
  ```
- **Rebuild paper numerical ledger & compile report (`report/loupead/main.pdf`):**
  ```bash
  python report/loupead/scripts/build_loupead_ledger.py
  (cd report/loupead && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex)
  ```
