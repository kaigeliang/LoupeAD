# LoupeAD Benchmark Splits & Protocol

VisA and MVTec AD benchmark methods share $K \in \{1, 2, 4, 8\}$ normal reference draws across seeds `0, 1, 2`. Each category's first 20 sorted normal training images are held out from the reference banks for linear $q_{95}$ OK/NG calibration.

- **[VisA](splits/visa.json)** — Official VisA 1cls splits (`VisA Core-6`: `candle, capsules, cashew, chewinggum, fryum, pipe_fryum`, 960 test images (360 normal and 600 anomalous); `VisA All-12`, 2,162 test images). Prepare via official [`spot-diff`](https://github.com/amazon-science/spot-diff): `python utils/prepare_data.py --split-type 1cls --data-folder ./VisA --save-folder ./VisA_pytorch --split-file ./split_csv/1cls.csv`.
- **[MVTec AD](splits/mvtec.json)** — MVTec AD 15-category splits (1,725 test images).
- **[Real-IAD](splits/realiad.json)** contains the six centered single-view categories `audiojack, bottle_cap, button_battery, mounts, pcb, zipper`. The transfer evaluation used 4,050 test images, 1/4 shots and seed 0, with a fixed configuration. The published benchmark CLI supports VisA, MVTec AD and custom folder layouts; no Real-IAD runner is included.

## Evidence for Tables 1 and 3

| File | Rows and units | What can be checked |
|---|---|---|
| [Table 1, historical VisA-12](results/table1_visa12_historical.csv) | 84 category/configuration rows, all five methods; rates and AUROCs in % | Compute the five Table 1 columns. Average draws within each category, then give each of the twelve categories equal weight. |
| [Table 3, Core-6 DINOv2 controls](results/table3_core6_dinov2_per_draw.csv) | 144 rows: 2 methods × 6 categories × 4 shots × 3 seeds; four metrics in % | Recompute the Part 2 and Part 3a image/pixel AUROCs in Table 3 and Pixel AP/AUPRO in Table S3. Average six categories per seed before taking the three-seed mean and **sample** SD. |
| [Table 3, Core-6 reported summary](results/table3_core6_reported.csv) | 20 method/shot rows transcribed from Table 3; means in %, SD in percentage points | Compare all five published methods at 1/2/4/8 shots. These are rounded paper values. The DINOv2 per-draw extract above supplies independent inputs for recalculating its two rows. |

**Historical coverage.** Table 1 uses square 448×448 inputs and 100 calibration normals per product. Templates use four references at seed 17, AnomalyDINO uses four at 17/29/43, AnomalyCLIP has zero target references and uses a frozen MVTec-trained prompt. The Conv-AE has a separate normal training set (286–741 photographs, depending on product) and 64 validation normals per product. An empty `k` denotes reconstruction training, and an empty `seed` denotes a fixed pretrained prompt. Table 3 and the current manifests use the 20-normal protocol. For the current pixel evaluation, normal test images contribute all-zero masks; anomalous test images require ground truth. The evaluators pool scores on a common 448×448 grid within each category and integrate AUPRO up to 0.30 false-positive rate.

**Source identity.** The per-category extracts retain aggregate metrics and omit source-machine paths. The historical input table used for Table 1 had SHA-256 `16568386da9621ecd22fadd2753b8ba349334c595affbc4eb5ca4c3a14b186d3` and the historical normal-budget manifest had `044eccf099784b82fe9cdf29f4a8ca13dd59896eddffbdf0c81f9bfa58e2228c`. The two input tables for the Table 3 DINOv2 extract had SHA-256 `84c1d7a22cbd94fee12b8fc85da7816d9c0426b1c693fc19421ac35f533ccd72` (whole image) and `e60d2e786aa9a5309385e9b4c0e4b01b0a682f0bfd79e662efed84760f958f65` (four windows). Source fractions were converted to percentages. To reproduce the 4-shot Core-6 image and pixel AUROCs from the public rows, run this from the repository root:

```bash
python - <<'CHECK'
import csv
from statistics import mean, stdev

with open("benchmarks/results/table3_core6_dinov2_per_draw.csv") as stream:
    rows = list(csv.DictReader(stream))
for method in ("anomalydino", "anomalydino_windows"):
    for metric in ("image_auroc_pct", "pixel_auroc_pct"):
        scores = []
        for seed in ("0", "1", "2"):
            categories = [float(r[metric]) for r in rows
                          if r["method"] == method and r["k"] == "4" and r["seed"] == seed]
            assert len(categories) == 6
            scores.append(mean(categories))
        print(method, metric, f"{mean(scores):.2f} ± {stdev(scores):.2f}")
CHECK
```

**Development use.** VisA and MVTec AD test results informed the historical window geometry, spatial weighting and pixel refinement. Early two-category experiments fixed a particular four-window rule before their own evaluation, while already recording historical exposure. The shared draws and held-out calibration normals control the comparisons and alarm fitting. Section 5.5 and Table S22 describe separate cross-dataset selection experiments, including supervised source-label rows. Sections 5.7 and E report transfer with the configuration held fixed for the six Real-IAD categories.

## Pretrained Backbones

- **Part 2 & Part 3a (`v2-S`):** Frozen `dinov2_vits14` with agnostic PCA query masking. Part 2 uses a whole image resized to a 448-pixel short edge and retains its aspect ratio. Part 3a uses four corner crops, each resized to $448 \times 448$.
- **Part 3b (LoupeAD and LoupeAD-Fast).** Frozen `vit_base_patch16_dinov3.lvd1689m` (86M parameters) encodes the four $512 \times 512$ corner windows at blocks 10 and 12 in one pass. Full LoupeAD adds one foveal crop and a block-10 view bank. Both use unit spatial weights, a mask-free query and the same $448\times448$ RGB-guided map. Load weights via `--timm-name vit_base_patch16_dinov3.lvd1689m` or via Meta's local `dinov3` repository and `.pth` checkpoint (`--dinov3-repo ... --weights ...`, SHA-256 `c0089e8b5c02c67223cf517cb80fe8459d4382b82b44b9edf6f5d01ab48b4998`).

## Running Benchmark Evaluations

Install dependencies and prepare the data from the [course reproduction guide](../README.md#data-and-weights). Commands below run from the repository root. For the frozen AnomalyDINO (Part 2) and AnomalyDINO + windows (Part 3a) comparison, use the same checkout and files for both runs:

```bash
mkdir -p outputs
python -m pip install scikit-learn matplotlib faiss-cpu
git clone https://github.com/dammsi/AnomalyDINO.git outputs/AnomalyDINO
git -C outputs/AnomalyDINO checkout bd7501c3923453021a14c2b0f41df51aeaf6311c
for part in 2 3a; do
    python scripts/eval_course_dinov2.py --part "$part" \
        --anomalydino-repo outputs/AnomalyDINO --data-root /path/to/VisA_pytorch/1cls \
        --shots 1 2 4 8 --seeds 0 1 2 --output-csv "outputs/part${part}_visa.csv"
done
```

Both commands use the six required categories by default, verify the exact test membership, and include localization. For the optional Conv-AE and AnomalyCLIP training/evaluation commands and their weights, see the [course comparisons](../README.md#course-evaluation).

Use `--mode foveated` for LoupeAD ($104K$ views) and `--mode fast` for LoupeAD-Fast ($32K$ views). The legacy `--mode direct` is an alias for `fast` and remains the CLI default. Use the same precision and rotation settings to compare the two modes on a given dataset. `--mode hicrop_route` runs the legacy ablation sweep.

The evaluator reports exact tie-aware image AUROC and average precision (`image_auroc` and `image_ap`) on raw test scores, plus false-positive rate and recall at the 20-normal $q_{95}$ threshold. `--eval-pixel` computes pixel AUROC, pixel AP and 8-connected `aupro_030`.

```bash
# Foveated LoupeAD on VisA Core-6. Omit --categories to run VisA All-12.
python scripts/eval_benchmark.py \
    --mode foveated --precision fp32 --rotation-border opencv_reflect \
    --dataset visa --categories candle capsules cashew chewinggum fryum pipe_fryum \
    --data-root /path/to/VisA_pytorch/1cls \
    --shots 1 2 4 8 --seeds 0 1 2 \
    --eval-pixel \
    --timm-name vit_base_patch16_dinov3.lvd1689m \
    --output-csv outputs/loupead_visa.csv

# LoupeAD-Fast on MVTec AD with the localization profile from the report.
# MVTec AD localization and the GPU timing used reference batches of 16.
# Use --bank-batch-size 4 for the recorded 4-shot examples in the live prediction CLI.
python scripts/eval_benchmark.py \
    --mode fast --dataset mvtec --precision mixed --rotation-border pillow_black \
    --data-root /path/to/mvtec_ad --shots 1 2 4 8 --seeds 0 1 2 \
    --eval-pixel --output-csv outputs/loupead_mvtec.csv

# Part 1 Baseline (Template Difference; add --ecc for Euclidean registration)
python scripts/eval_part1_template.py \
    --dataset visa --categories candle capsules cashew chewinggum fryum pipe_fryum \
    --data-root /path/to/VisA_pytorch/1cls \
    --shots 1 2 4 8 --seeds 0 1 2 \
    --eval-pixel \
    --output-csv outputs/part1_template_visa.csv

# Covariance Eigenspectrum Mechanism Audit (d_99 / erank on DINOv2-S/14)
python scripts/eval_spectral_mechanism.py \
    --data-root /path/to/VisA_pytorch/1cls \
    --dataset-name visa \
    --output-dir outputs/spectral_visa
```
