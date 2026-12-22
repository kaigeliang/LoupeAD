# LoupeAD: Training-Free Matched-Window Retrieval for Few-Shot Industrial Anomaly Detection

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Training-Free](https://img.shields.io/badge/Method-Training--Free-1F7A8C)](#course-evaluation)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-2612.35470-b31b1b.svg)](https://arxiv.org/abs/2612.35470)

**AIAA3201 Project 2** — **Kaige Liang**, **Zhongqi Zhang**  
The Hong Kong University of Science and Technology (Guangzhou)

The course comparison starts with Template Difference (Part 1), official AnomalyDINO (Part 2), and **AnomalyDINO + windows (Part 3a)** on the same DINOv2-S/14 backbone. The paper also studies a DINOv3-B/16 implementation (Part 3b). [Reference draws, results and metric definitions](benchmarks/README.md)

**LoupeAD** uses frozen DINOv3-B/16 for few-shot industrial anomaly detection with $`K \in \{1, 2, 4, 8\}`$ normal references. Both operating points retrieve cosine nearest neighbors for four overlapping $4/7$ corner windows and stitch block-10 and block-12 patch distances into $56\times56$ canvases.

- **LoupeAD-Fast (`--mode fast` or `--mode direct`).** Scores a query from the top 1% of the block-10 canvas, $`b_{10} = T_{1\%}(M^{(10)})`$, in a single four-window pass. The bank has $32K$ rotated views and occupies 384 MiB in FP16 at $K=4$. In the 120-image VisA Core-6 benchmark on an RTX A6000 with mixed precision, the four-shot bank builds in 3.32 s per class with 1.34 GiB peak setup GPU allocation. End-to-end queries average 211.7 ms (212.6 ms P50) at 0.96 GiB peak GPU allocation. Alarm-only queries average 166.9 ms.
- **LoupeAD (Foveated, `--mode foveated`).** Adds one 40% query crop at the anchor nearest the block-10 peak. A $3\times3$ grid of 40%-span anchors and eight rotations adds $72K$ block-10 reference views, for $104K$ total and an 816 MiB FP16 token bank at $K=4$. On the same RTX A6000 benchmark, the four-shot bank builds in 10.04 s per class with 1.75 GiB peak setup GPU allocation. End-to-end queries average 226.1 ms (226.7 ms P50), 14.4 ms longer than Fast, at 1.38 GiB peak GPU allocation. Alarm-only queries average 186.0 ms. The foveal score $f$ takes the top 1% of distances retrieved from the four most similar foveal views per reference. Spatial concentration $`g = 1 - T_{4\%}(M^{(10)})/T_{0.1\%}(M^{(10)})`$ sets the balance in the nested geometric mean $`s(I) = \sqrt{b_{10}\,(f^g\,\bar{b}^{1-g})}`$, with $\bar{b} = \sqrt{b_{10}b_{12}}$ and $`b_{12} = T_{1\%}(M^{(12)})`$. Equation (3) fixes the fusion exponents. The term “w/o crop” in the report refers to Fast: both modes retain the four corner windows, and only the full mode adds the fifth inspection.

Both modes use the same $448\times448$ pixel map. The detector upsamples the mean of the block-10 and block-12 canvases by nearest neighbor and applies RGB-guided filtering ($r=8$, $\epsilon=0.04^2$). For OK/NG decisions, each mode calibrates its own $q_{95}$ threshold from 20 held-out normal scores.

The frozen DINOv2-S/14 controls measure how local framing changes retrieval.

1. Downsampling before cropping retains **94.3% of the four-window pixel AP gain on VisA and 94.0% on MVTec AD**. In a separate equal-capacity experiment, cropped queries benefit most from cropped reference images.
2. The number of PCA components needed to retain 99% of reference variance rises in **all 27 categories**. Across four shot budgets, four-window retrieval improves pixel AP for cosine 1-NN and lowers it for 99%-variance PCA relative to whole-image input at 840 pixels.

<p align="center">
  <img src="assets/fig3_loupead_method.png" width="96%" alt="LoupeAD pipeline diagram"/>
</p>

## Benchmark Results

We ran the baselines and computed the reported metrics from their predictions. The table below gives category macro-averages (%) across the four shot budgets $`K \in \{1, 2, 4, 8\}`$ and three shared reference seeds (`0, 1, 2`) on the published split manifests. The historical window geometry, spatial weighting and pixel refinement were informed by official VisA and MVTec AD test results (§5.1). Treat these benchmarks as development results. The report separately evaluates a fixed configuration on six single-view Real-IAD classes at one and four shots (seed 0). Image AUROC and Image AP use raw scores before thresholding. Image AP integrates precision over the recall increases at distinct score thresholds.

| Benchmark | Method / Stage | Backbone / Mode | Image AUROC | Image AP | Pixel AUROC | Pixel AP | AUPRO@0.30 |
|---|---|---|---:|---:|---:|---:|---:|
| **VisA Core-6 (required)** | Template Difference (Part 1) | Pixel L1 (Free) | 62.81 | 75.19 | 78.41 | 9.89 | 48.35 |
| **VisA Core-6 (required)** | AnomalyDINO (Part 2) | DINOv2-S/14 (`agnostic`) | 96.06 | 97.59 | 97.98 | 46.00 | 95.43 |
| **VisA Core-6 (required)** | AnomalyDINO + windows (Part 3a) | DINOv2-S/14 (`agnostic`, 32K) | 96.74 | 98.14 | 98.52 | 54.27 | 96.72 |
| **VisA Core-6 (required)** | LoupeAD-Fast | DINOv3-B/16 (mask-free, 32K) | 97.43 | 98.38 | 99.19 | 69.58 | 97.24 |
| **VisA Core-6 (required)** | **LoupeAD (Foveated)** | DINOv3-B/16 (mask-free, 104K) | **98.30** | **98.87** | **99.19** | **69.58** | **97.24** |
| **VisA All-12** | AnomalyDINO (Part 2) | DINOv2-S/14 (`agnostic`) | 91.35 | 92.30 | 97.77 | 39.14 | 92.38 |
| **VisA All-12** | LoupeAD-Fast | DINOv3-B/16 (mask-free, 32K) | 95.09 | 95.27 | 98.95 | 61.02 | 95.84 |
| **VisA All-12** | **LoupeAD (Foveated)** | DINOv3-B/16 (mask-free, 104K) | **95.95** | **95.87** | **98.95** | **61.02** | **95.84** |
| **MVTec AD-15** | AnomalyDINO (Part 2) | DINOv2-S/14 (`agnostic`) | 96.98 | **98.72** | 81.08 | 47.47 | 71.60 |
| **MVTec AD-15** | LoupeAD-Fast | DINOv3-B/16 (mask-free, 32K) | 97.42 | 98.52 | 97.99 | 71.04 | 95.75 |
| **MVTec AD-15** | **LoupeAD (Foveated)** | DINOv3-B/16 (mask-free, 104K) | **97.65** | 98.65 | **97.99** | **71.04** | **95.75** |

- **20-normal $q_{95}$ calibration.** On VisA Core-6, LoupeAD-Fast records 10.8% FPR / 90.0% recall, LoupeAD (Foveated) records **10.5% FPR / 90.8% recall**, and AnomalyDINO records 15.3% FPR / 89.7% recall. On VisA All-12, LoupeAD (Foveated) records **8.5% FPR / 80.1% recall**.

### Supplementary course baselines

The historical VisA audit reserved 100 normal images per category for alarm calibration. Conv-AE also held out 64 normal images for checkpoint selection. AnomalyCLIP ranked images with zero target references and a frozen MVTec-trained prompt. The values below are category means (%). Each template uses four normal references from seed 17. Historical square-448 AnomalyDINO uses four references at seeds 17/29/43. The normal-only Conv-AE uses 286–741 training photos and 64 separate validation normals per product. Report Table 1 can be reconstructed from these [historical per-category rows](benchmarks/results/table1_visa12_historical.csv). Table 3 uses the separate [20-normal manifests](benchmarks/splits/visa.json).

| VisA All-12 | Input | Image AUROC | Image AP | Pixel AUROC | Pixel AP | AUPRO@0.30 |
|---|---:|---:|---:|---:|---:|---:|
| Conv-AE | 448² | 78.22 | 80.38 | 81.97 | 8.01 | 68.77 |
| AnomalyCLIP | 448² | 82.10 | 84.59 | 95.47 | 21.31 | 85.33 |
| AnomalyCLIP | 518² | 81.97 | 85.34 | 95.47 | 21.27 | 86.37 |

On the six required VisA categories, the historical Conv-AE run reached 84.86% Image AUROC and 9.68% Pixel AP.

### Representative Visual Results

<p align="center">
  <img src="assets/fig1_teaser.png" width="48%" alt="Why local windowing favors 1-NN over PCA"/>
  <img src="assets/fig4_failure_analysis.png" width="48%" alt="Representative difficult and failure cases on VisA"/>
</p>

## Repository Structure

```text
├── loupead/                          # Foveated LoupeAD, LoupeAD-Fast and legacy routing ablations
│   ├── __init__.py                   # Public exports: LoupeADDetector, geometry, guided filter, spectral, metrics
│   ├── backbone.py                   # DINOv3-B/16 wrapper (timm or Meta dinov3 hub repo + layers 10/12 hooks)
│   ├── detector.py                   # 104K foveated or 32K single-pass bank, q95 calibration and OK/NG
│   ├── geometry.py                   # 4/7 corner boxes, 8-view rotations, 56x56 overlap stitching, TopMean
│   ├── guided_filter.py              # Parameter-free O(HW) RGB Guided Image Filter (r=8, eps=0.04^2)
│   ├── metrics.py                    # Image and pixel AUROC and AP, plus calibrated image alarm rates
│   ├── pixel_metrics.py              # Streaming pixel metrics and 8-connected AUPRO@0.30
│   ├── routing.py                    # Spatial concentration, nested geometric score and legacy routing
│   └── spectral.py                   # Effective rank (erank) & 99%-variance spectrum (d99) diagnostics
├── scripts/
│   ├── benchmark_splits.py           # Published split loading and validation helpers
│   ├── predict_loupead.py            # Live OK/NG inference and 448^2 heatmaps (--mode foveated or fast)
│   ├── eval_benchmark.py             # VisA / MVTec evaluator for both modes and the legacy routing sweep
│   ├── eval_course_dinov2.py         # Official AnomalyDINO (Part 2) and AnomalyDINO + windows (Part 3a)
│   ├── eval_part1_template.py        # Part 1 Classical Template Difference (+ optional --ecc) evaluator
│   ├── eval_part1_convae.py          # Part 1.2 normal-only autoencoder training and evaluation
│   ├── eval_part2_anomalyclip.py     # Part 2.2 zero-reference AnomalyCLIP evaluation
│   └── eval_spectral_mechanism.py    # Controlled eigenspectrum (erank / d99) mechanism audit on DINOv2-S/14
├── demo/
│   ├── loupead_demo_walkthrough.mp4  # Recorded walkthrough
│   └── run_loupead_demo.py           # Offline replay of the bundled four cases
├── benchmarks/
│   ├── README.md                     # Protocol, backbone weights, and split documentation
│   ├── splits/                       # VisA/MVTec shared draws and the separate Real-IAD transfer split
│   └── results/                      # Core-6 Table 3 and historical VisA-12 Table 1 CSVs
├── assets/                           # Representative figures for README visualization
├── tests/
│   ├── test_loupead.py               # CPU score, localization, calibration and CLI tests
│   ├── test_benchmark_precision.py   # Precision, rotation border and streaming pixel-metric tests
│   ├── test_benchmark_splits.py      # Published split integrity and draw reproducibility tests
│   ├── test_course_extensions.py     # Conv-AE training and both AnomalyCLIP scoring resolutions
│   └── test_reference_rotations.py   # Reference-bank rotation alignment parity tests
├── LICENSE                           # MIT License
└── requirements.txt / pyproject.toml
```

## 1. Environment & Dependencies

```bash
git clone https://github.com/kaigeliang/LoupeAD.git
cd LoupeAD
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e '.[dev,timm]'
python -m pytest tests -q
```

Core dependencies: `torch>=2.1.0`, `torchvision>=0.16.0`, `numpy>=1.24.0`, `scipy>=1.10.0`, `pillow>=10.0.0`, `opencv-python-headless>=4.8.0,<5`, and `timm>=1.0.20` (or Meta's local `dinov3` repository + weights).

<a id="data-and-weights"></a>

## 2. Dataset Preparation & Model Weights

1. **VisA (official 1cls split; Core-6 required + All-12):** Extract the [official VisA archive](https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar). In the command below, `/path/to/VisA` is the extracted directory containing `candle/` and `capsules/`. From the LoupeAD repository root:
   ```bash
   git clone https://github.com/amazon-science/spot-diff.git outputs/spot-diff
   python outputs/spot-diff/utils/prepare_data.py \
       --split-type 1cls \
       --data-folder /path/to/VisA \
       --save-folder /path/to/VisA_pytorch \
       --split-file outputs/spot-diff/split_csv/1cls.csv
   ```
   Frozen reference selections (`K ∈ {1,2,4,8}`, seeds `0/1/2`) and the reserved 20 sorted normal calibration images per category are pinned in [`benchmarks/splits/visa.json`](benchmarks/splits/visa.json). See [`benchmarks/README.md`](benchmarks/README.md) for MVTec AD-15 (`benchmarks/splits/mvtec.json`) and Real-IAD (`benchmarks/splits/realiad.json`).
2. **Pretrained Backbones (Frozen):**
   - **Part 2.1 & Part 3a (`v2-S`):** `dinov2_vits14` with agnostic PCA query masking. Part 2 resizes the whole image to a 448-pixel short edge while preserving aspect ratio. Part 3a uses four square $448\times448$ crops (auto-downloaded via `torch.hub` from `facebookresearch/dinov2`).
   - **Part 3b (`LoupeAD v3-B`, primary):** `vit_base_patch16_dinov3.lvd1689m` (86M parameters, mask-free) loaded automatically via `--timm-name vit_base_patch16_dinov3.lvd1689m`, or locally via Meta's [`dinov3`](https://github.com/facebookresearch/dinov3) repository (`--dinov3-repo /path/to/dinov3 --weights /path/to/dinov3_vitb16_pretrain_lvd1689m-*.pth`; SHA-256 `c0089e8b5c02c67223cf517cb80fe8459d4382b82b44b9edf6f5d01ab48b4998`).

## 3. Demo Video & Live OK/NG Inference

- **[Watch the 98-second walkthrough](demo/loupead_demo_walkthrough.mp4)** (1920 × 1080, 30 fps, H.264 with English AI narration and subtitles). Four overlapping 4/7 windows locate a cashew defect. A fifth crop, selected from the block-10 peak and spanning 40% of each axis, refines the image score. The film shows the OK/NG verdict, RGB-guided localization on a PCB trace, and a missed one-shot macaroni chip. The Fast ratios shown in the video come from the four archived replay cases. The Foveated ratios come from the separately evaluated crop-refined mode. Each score is divided by its own cutoff, calibrated on 20 normals. Flow-generated footage illustrates the opening, the PCB macro and the closing.
  - 0 s Opening · 7.25 s Inspection lens · 17.75 s Four-window scan · 30.25 s Peak-selected fifth crop · 45.45 s Dense circuit traces · 49.65 s PCB localization · 64.65 s One-shot glint and rim chip · 76.65 s Demo CLI and benchmark · 90.85 s Closing
- **Replay the four recorded cases** from the repository root. This reads bundled outputs without downloading the dataset or encoder weights. It includes a 4-shot PCB defect scoring 1.1354 times its alarm threshold (NG), a normal 1-shot macaroni glint at 0.9313 (OK), and a rim defect missed by the image-level alarm. [Demo files and interpretation](demo/README.md)

  ```bash
  python demo/run_loupead_demo.py --sample-bundle demo/sample_visa_cases.npz
  ```

- **Live Inference CLI:** Score arbitrary query images against $K$ normal references and 20 normal calibration images:
  ```bash
  python scripts/predict_loupead.py \
      --mode foveated \
      --references ref1.png ref2.png ref3.png ref4.png \
      --calibration-normals calibration/cal_*.png \
      --queries test_ok.png test_ng.png \
      --timm-name vit_base_patch16_dinov3.lvd1689m \
      --save-maps \
      --output-dir outputs/loupead_live
  ```
  Use `--mode fast` for LoupeAD-Fast. `predictions.json` records the selected mode, raw image scores, the $q_{95}$ threshold, and `OK`/`NG` verdicts. With `--save-maps` the command also saves the raw maps, heatmaps and overlays. The Python detector defaults to `mode="foveated"`. Both CLIs default to `--mode direct`, the original name for the single-pass operating point.

<a id="course-evaluation"></a>

## 4. Training & Evaluation Commands (`Part 1 -> Part 2 -> Part 3`)

> Conv-AE trains one network per target category. Template Difference uses normal templates, AnomalyDINO and LoupeAD use frozen encoders with normal reference banks, and AnomalyCLIP uses a frozen encoder and a pretrained prompt.

- **Part 1.1 — Classical Template Difference.** The baseline resizes the shorter edge to 448, trims to a multiple of 14 and picks a template by 56×56 RGB mean squared error. It scores the top 1% of the smoothed 448×448 absolute RGB residual map before converting the map to FP16 for pixel evaluation. The optional `--ecc` runs the separate square-448 registration experiment.
  ```bash
  python scripts/eval_part1_template.py \
      --dataset visa --categories candle capsules cashew chewinggum fryum pipe_fryum \
      --data-root /path/to/VisA_pytorch/1cls \
      --shots 1 2 4 8 --seeds 0 1 2 \
      --eval-pixel \
      --output-csv outputs/part1_template_visa.csv
  ```
- **Optional Part 1 extension — Normal-only Conv-AE.** Train a 348,139-parameter autoencoder on square 448×448 RGB images. The evaluator reserves the first 20 sorted training normals for calibration, selects 64 validation normals from the remaining pool with seed 17, and fits on the rest. Adam minimizes RGB MSE for up to 150 epochs. Validation MSE selects the checkpoint, and the top 1% of the smoothed reconstruction error gives the image score.
  ```bash
  python scripts/eval_part1_convae.py \
      --data-root /path/to/VisA_pytorch/1cls --dataset visa \
      --categories candle capsules cashew chewinggum fryum pipe_fryum \
      --eval-pixel --checkpoint-dir outputs/convae --output-csv outputs/part1_convae_visa.csv
  ```
  `--n-cal 100 --n-val 64` matches the historical pool sizes. Recreating a seeded split from local filenames may give different assignments. Use the historical CSV above to audit the published Table 1 values.
- **Part 2.1 — AnomalyDINO on the fixed VisA Core-6 draws.** Run from the LoupeAD repository root. The pinned AnomalyDINO source supplies the native short-edge 448 preprocessing, eight reference rotations, query foreground mask and original-resolution map rendering. The image score averages the top 1% of the masked native patch grid.
  ```bash
  python -m pip install scikit-learn matplotlib faiss-cpu
  git clone https://github.com/dammsi/AnomalyDINO.git outputs/AnomalyDINO
  git -C outputs/AnomalyDINO checkout bd7501c3923453021a14c2b0f41df51aeaf6311c
  python scripts/eval_course_dinov2.py --part 2 \
      --anomalydino-repo outputs/AnomalyDINO --data-root /path/to/VisA_pytorch/1cls \
      --shots 1 2 4 8 --seeds 0 1 2 --output-csv outputs/part2_visa.csv
  ```
- **Optional Part 2 extension — Zero-shot AnomalyCLIP on VisA.** Use the official ViT-L/14@336px backbone and MVTec-trained prompt. Install the tokenizer and model import dependencies, check out the pinned source, and place the OpenAI backbone in `outputs/ViT-L-14-336px.pt`. [OpenAI backbone download](https://openaipublic.azureedge.net/clip/models/3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt)
  ```bash
  python -m pip install 'setuptools==75.6.0' packaging ftfy regex tqdm thop
  git clone https://github.com/zqhang/AnomalyCLIP.git outputs/AnomalyCLIP
  git -C outputs/AnomalyCLIP checkout 3911738c0867544f545a076ad78f3f11d9ecbfdf
  python scripts/eval_part2_anomalyclip.py \
      --anomalyclip-repo outputs/AnomalyCLIP --clip-weights outputs/ViT-L-14-336px.pt \
      --data-root /path/to/VisA_pytorch/1cls --dataset visa \
      --categories candle capsules cashew chewinggum fryum pipe_fryum \
      --image-size 448 --eval-pixel --output-csv outputs/part2_anomalyclip_448.csv
  ```
  The authors’ [training command](https://github.com/zqhang/AnomalyCLIP/blob/3911738c0867544f545a076ad78f3f11d9ecbfdf/train.sh#L30-L35) learns this prompt from MVTec AD image labels and defect masks. Their [test command](https://github.com/zqhang/AnomalyCLIP/blob/3911738c0867544f545a076ad78f3f11d9ecbfdf/test.sh#L30-L35) uses it on VisA. The loader verifies SHA-256 for the backbone (`3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02`) and the prompt in `checkpoints/9_12_4_multiscale_visa/epoch_15.pth` (`415c5dcb52668b8c33fb9c1a351c686d632b919df5b384d63fa9ce7a2338ced4`). For the native-input track, use `--image-size 518` and a separate output CSV. Both tracks use the global abnormal-text probability for image ranking and evaluate layer-24 patch maps at 448×448. `--n-cal` controls only the alarm threshold and defaults to 20.
- **AnomalyDINO + windows (Part 3a).** This method uses the same DINOv2-S/14 backbone and reference draws as Part 2. Each crop spans 4/7 of the source width and height. The four 32 × 32 distance grids are resized onto a common 448 × 448 canvas and averaged in overlapping regions. The whole-image foreground mask and Gaussian smoothing precede top-1% image scoring.
  ```bash
  python scripts/eval_course_dinov2.py --part 3a \
      --anomalydino-repo outputs/AnomalyDINO --data-root /path/to/VisA_pytorch/1cls \
      --shots 1 2 4 8 --seeds 0 1 2 --output-csv outputs/part3a_visa.csv
  ```
  The Part 2.1 and Part 3a commands default to the six required categories, verify calibration files, reference draws and test membership, and produce one row per category, shot and seed. For an offline run, add `--dinov2-repo /path/to/dinov2 --weights /path/to/dinov2_vits14_pretrain.pth` to either command. The model checkpoint SHA-256 is `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`. The [public DINOv2 per-draw CSV](benchmarks/results/table3_core6_dinov2_per_draw.csv) uses the same percentage units as the evaluator. The [Core-6 summary for all five rows](benchmarks/results/table3_core6_reported.csv) records the published mean and sample SD at each shot.
- **Part 3b — DINOv3 LoupeAD evaluation.** Run `--mode foveated` for full LoupeAD or `--mode fast` for LoupeAD-Fast. The legacy `--mode hicrop_route` command runs the routing ablation sweep.
  ```bash
  python scripts/eval_benchmark.py \
      --mode foveated --precision fp32 --rotation-border opencv_reflect \
      --dataset visa --categories candle capsules cashew chewinggum fryum pipe_fryum \
      --data-root /path/to/VisA_pytorch/1cls \
      --shots 1 2 4 8 --seeds 0 1 2 \
      --eval-pixel \
      --timm-name vit_base_patch16_dinov3.lvd1689m \
      --output-csv outputs/loupead_visa.csv
  ```
  The VisA accuracy run uses FP32 feature extraction, reference banks and cosine matching, with OpenCV reflected borders for rotated references. For MVTec AD localization, the report uses mixed precision and Pillow black rotation borders.

  ```bash
  python scripts/eval_benchmark.py \
      --data-root /path/to/mvtec_ad --dataset mvtec --mode foveated \
      --precision mixed --rotation-border pillow_black --shots 1 2 4 8 --seeds 0 1 2 \
      --eval-pixel --output-csv outputs/loupead_mvtec.csv
  ```

  The reported LoupeAD efficiency benchmarks use mixed precision (BF16 encoding and FP16 GPU banks) with Pillow black rotation borders. To reproduce the two recorded 4-shot single-pass examples (cashew/000 and pcb2/032), run the Section 3 live command with `--mode fast --precision mixed --rotation-border pillow_black --bank-batch-size 4` and the corresponding references and calibration normals. On CUDA, `mixed` uses BF16 encoder autocast and FP16 reference banks and matching. On CPU, it uses FP32. The efficiency figures in Tables S7/S8 use measured A6000 latency including decoding, encoding, retrieval, and map construction, with setup timed separately. These runs use a different precision/border profile from the VisA accuracy run. The `foveated`, `fast` and `direct` benchmark modes default to the VisA accuracy settings across datasets. Legacy routing benchmarks default to mixed precision and Pillow black borders. The DINOv3 CSV records the precision, rotation mode and reference batch size. Its pixel metrics use Pillow nearest-neighbor masks at 448×448 and 65,536 bins over [0, 2.0001].

  For template matching and the DINOv3 Part 3 benchmark, each shot/seed pair uses the exact filenames in the published split and verifies the 20 reserved calibration normals. The commands above select the six course categories. Omit `--categories` for VisA-12. By default the evaluator recognizes published categories automatically. Use `--dataset custom` for new random draws or private data with overlapping category names.

- **Independent DINOv2-S/14 spectral diagnostic.** This command estimates effective rank and the 99%-variance dimension with its own reference draws. The report gives the archived 27-category study in its supplementary tables.
  ```bash
  python scripts/eval_spectral_mechanism.py \
      --data-root /path/to/VisA_pytorch/1cls \
      --dataset-name visa \
      --output-dir outputs/spectral_visa
  ```

The Part 1–3 evaluators report `image_auroc` and `image_ap` from raw test scores, with `q95_fpr` and `q95_recall` from the reserved calibration normals. With pixel evaluation enabled, the CSV also reports `pixel_auroc`, `pixel_ap` and 8-connected `aupro_030`. Metrics use a 0–100 scale.

## 5. Citation, Acknowledgements & License

```bibtex
@misc{liang2026loupead,
  title         = {LoupeAD: Training-Free Matched-Window Retrieval for Few-Shot Industrial Anomaly Detection},
  author        = {Kaige Liang and Zhongqi Zhang},
  year          = {2026},
  eprint        = {2612.35470},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  note          = {AIAA3201 Course Project, HKUST(GZ)},
  url           = {https://arxiv.org/abs/2612.35470}
}
```

This project uses pretrained models, released code and benchmark datasets from [DINOv2](https://github.com/facebookresearch/dinov2), [DINOv3](https://github.com/facebookresearch/dinov3), [AnomalyDINO](https://github.com/dammsi/AnomalyDINO), [AnomalyCLIP](https://github.com/zqhang/AnomalyCLIP), [OpenAI CLIP](https://github.com/openai/CLIP), [VisA (`spot-diff`)](https://github.com/amazon-science/spot-diff), [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad), and [Real-IAD](https://realiad4ad.github.io/Real-IAD/). The LoupeAD source uses the [MIT License](LICENSE). Upstream datasets and model weights retain their own terms.
