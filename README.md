# LoupeAD: Training-Free Foveated Four-Window Retrieval for Few-Shot Industrial Anomaly Detection

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Demo](https://img.shields.io/badge/Demo-98s%20Video-1F7A8C)](demo/loupead_demo_walkthrough.mp4)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Kaige Liang**, **Zhongqi Zhang** · HKUST(GZ)

Official implementation of **LoupeAD**, a training-free method for few-shot industrial anomaly detection (`K ∈ {1, 2, 4, 8}`) built on frozen `DINOv3-B/16`. LoupeAD retrieves cosine nearest neighbors across four overlapping 4/7 corner windows (**LoupeAD-Fast**, `32K` views, 211.7 ms/img), adds a single peak-guided 40% foveal crop with parameter-free geometric fusion (**LoupeAD**, `104K` views, 226.1 ms/img), and refines pixel maps to 448×448 via RGB-guided filtering.

<p align="center">
  <img src="assets/fig3_loupead_method.png" width="94%" alt="LoupeAD overview"/>
</p>

## Results

Macro-average (%) across `K ∈ {1, 2, 4, 8}` and 3 seeds (`0, 1, 2`) on the splits in [`benchmarks/splits/`](benchmarks/splits/). Latency measured on an RTX A6000 (VisA Core-6, 4-shot, mixed precision).

| Benchmark | Method | Backbone | I-AUROC | I-AP | P-AUROC | P-AP | AUPRO@0.30 |
|---|---|---|---:|---:|---:|---:|---:|
| VisA Core-6 | AnomalyDINO | DINOv2-S/14 | 96.06 | 97.59 | 97.98 | 46.00 | 95.43 |
| VisA Core-6 | LoupeAD-Fast | DINOv3-B/16 | 97.43 | 98.38 | 99.19 | 69.58 | 97.24 |
| VisA Core-6 | **LoupeAD** | DINOv3-B/16 | **98.30** | **98.87** | **99.19** | **69.58** | **97.24** |
| VisA All-12 | AnomalyDINO | DINOv2-S/14 | 91.35 | 92.30 | 97.77 | 39.14 | 92.38 |
| VisA All-12 | LoupeAD-Fast | DINOv3-B/16 | 95.09 | 95.27 | 98.95 | 61.02 | 95.84 |
| VisA All-12 | **LoupeAD** | DINOv3-B/16 | **95.95** | **95.87** | **98.95** | **61.02** | **95.84** |
| MVTec AD-15 | AnomalyDINO | DINOv2-S/14 | 96.98 | **98.72** | 81.08 | 47.47 | 71.60 |
| MVTec AD-15 | LoupeAD-Fast | DINOv3-B/16 | 97.42 | 98.52 | 97.99 | 71.04 | 95.75 |
| MVTec AD-15 | **LoupeAD** | DINOv3-B/16 | **97.65** | 98.65 | **97.99** | **71.04** | **95.75** |

## Quick Start

```bash
pip install -r requirements.txt
pip install -e '.[dev,timm]'
```

Run inference (use `--mode fast` for single-pass; `--dinov3-repo` and `--weights` for offline loading):

```bash
python scripts/predict_loupead.py \
    --mode foveated \
    --references ref1.png ref2.png ref3.png ref4.png \
    --calibration-normals calibration/cal_*.png \
    --queries test_ok.png test_ng.png \
    --timm-name vit_base_patch16_dinov3.lvd1689m \
    --save-maps --output-dir outputs/loupead_live
```

## Evaluation

```bash
# VisA All-12 (add --categories candle capsules cashew chewinggum fryum pipe_fryum for Core-6)
python scripts/eval_benchmark.py \
    --mode foveated --precision fp32 --rotation-border opencv_reflect \
    --dataset visa --data-root /path/to/VisA_pytorch/1cls \
    --shots 1 2 4 8 --seeds 0 1 2 --eval-pixel \
    --timm-name vit_base_patch16_dinov3.lvd1689m \
    --output-csv outputs/loupead_visa.csv

# MVTec AD-15
python scripts/eval_benchmark.py \
    --mode foveated --precision mixed --rotation-border pillow_black \
    --dataset mvtec --data-root /path/to/mvtec_ad \
    --shots 1 2 4 8 --seeds 0 1 2 --eval-pixel \
    --output-csv outputs/loupead_mvtec.csv
```

See [`benchmarks/README.md`](benchmarks/README.md) for dataset setup, offline weights, and baseline/diagnostic scripts (`scripts/`). Run `pytest tests -q` for CPU unit tests.

## Citation

```bibtex
@misc{liang2026loupead,
  title  = {LoupeAD: Training-Free Foveated Four-Window Retrieval for Few-Shot Industrial Anomaly Detection},
  author = {Kaige Liang and Zhongqi Zhang},
  year   = {2026},
  url    = {https://github.com/kaigeliang/LoupeAD}
}
```

Released under the [MIT License](LICENSE).
