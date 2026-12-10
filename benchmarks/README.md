# LoupeAD Benchmark Splits & Protocol

VisA and MVTec AD benchmark methods share $K \in \{1, 2, 4, 8\}$ normal reference draws across seeds `0, 1, 2`. Each category's first 20 sorted normal training images are held out from the reference banks for linear $q_{95}$ OK/NG calibration.

- **`benchmarks/splits/visa.json`** — Official VisA 1cls splits (`VisA Core-6`: `candle, capsules, cashew, chewinggum, fryum, pipe_fryum`, 960 test images (360 normal and 600 anomalous); `VisA All-12`, 2,162 test images). Prepare via official [`spot-diff`](https://github.com/amazon-science/spot-diff): `python utils/prepare_data.py --split-type 1cls --data-folder ./VisA --save-folder ./VisA_pytorch --split-file ./split_csv/1cls.csv`.
- **`benchmarks/splits/mvtec.json`** — MVTec AD 15-category splits (1,725 test images).
- **`benchmarks/splits/realiad.json`** — Real-IAD 1024 single-view zero-tuning transfer split (`audiojack, bottle_cap, button_battery, mounts, pcb, zipper`, 4,050 test images, seed `0`).

## Pretrained Backbones

- **Part 2 & Part 3a (`v2-S`):** Frozen `dinov2_vits14` with agnostic PCA query masking. Part 2 uses a whole image resized to a 448-pixel short edge and retains its aspect ratio. Part 3a uses four corner crops, each resized to $448 \times 448$.
- **Part 3b (LoupeAD and LoupeAD-Fast).** Frozen `vit_base_patch16_dinov3.lvd1689m` (86M parameters) encodes the four $512 \times 512$ corner windows at blocks 10 and 12 in one pass. Full LoupeAD adds one foveal crop and a block-10 view bank. Both use unit spatial weights, a mask-free query and the same $448\times448$ RGB-guided map. Load weights via `--timm-name vit_base_patch16_dinov3.lvd1689m` or via Meta's local `dinov3` repository and `.pth` checkpoint (`--dinov3-repo ... --weights ...`, SHA-256 `c0089e8b5c02c67223cf517cb80fe8459d4382b82b44b9edf6f5d01ab48b4998`).

## Running Benchmark Evaluations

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
