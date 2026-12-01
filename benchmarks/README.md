# LoupeAD Benchmark Splits & Protocol

LoupeAD evaluates under identical $K \in \{1, 2, 4, 8\}$ normal reference draws across seeds `0, 1, 2`, reserving each category's first `20` sorted normal training images exclusively for 20-normal linear $q_{95}$ OK/NG calibration (never entering the memory bank).

- **`benchmarks/splits/visa.json`** — Official VisA 1cls splits (`VisA Core-6`: `candle, capsules, cashew, chewinggum, fryum, pipe_fryum`, 960 test images (360 normal and 600 anomalous); `VisA All-12`, 2,162 test images). Prepare via official [`spot-diff`](https://github.com/amazon-science/spot-diff): `python utils/prepare_data.py --split-type 1cls --data-folder ./VisA --save-folder ./VisA_pytorch --split-file ./split_csv/1cls.csv`.
- **`benchmarks/splits/mvtec.json`** — MVTec AD 15-category splits (1,725 test images).
- **`benchmarks/splits/realiad.json`** — Real-IAD 1024 single-view zero-tuning transfer split (`audiojack, bottle_cap, button_battery, mounts, pcb, zipper`, 4,050 test images, seed `0`).

## Pretrained Backbones

- **Part 2 & Part 3a (`v2-S`):** Frozen `dinov2_vits14` with agnostic PCA query masking. Part 2 uses a whole image resized to a 448-pixel short edge and retains its aspect ratio. Part 3a uses four corner crops, each resized to $448 \times 448$.
- **Part 3b (`LoupeAD v3-B`, primary):** Frozen `vit_base_patch16_dinov3.lvd1689m` (86M parameters) at $512 \times 512$ per corner window (unit weights, mask-free, extracting layers 10 and 12 in one forward pass). Weights can be loaded automatically via `--timm-name vit_base_patch16_dinov3.lvd1689m` or via Meta's local `dinov3` repository + `.pth` checkpoint (`--dinov3-repo ... --weights ...`; SHA-256 `c0089e8b5c02c67223cf517cb80fe8459d4382b82b44b9edf6f5d01ab48b4998`).

## Running Benchmark Evaluations

```bash
# LoupeAD (Part 3b, mode="direct", 32K bank, 448^2 RGB-guided pixel evaluation)
python scripts/eval_benchmark.py \
    --mode direct --precision fp32 --rotation-border opencv_reflect \
    --dataset visa --categories candle capsules cashew chewinggum fryum pipe_fryum \
    --data-root /path/to/VisA_pytorch/1cls \
    --shots 1 2 4 8 --seeds 0 1 2 \
    --eval-pixel \
    --timm-name vit_base_patch16_dinov3.lvd1689m \
    --output-csv outputs/loupead_visa.csv

# MVTec AD accuracy and efficiency used reference batches of 16.
# Use --bank-batch-size 4 for the recorded 4-shot examples in the live prediction CLI.
python scripts/eval_benchmark.py \
    --mode direct --dataset mvtec --precision mixed --rotation-border pillow_black \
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
