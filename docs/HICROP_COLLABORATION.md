# HiCrop: collaborator guide

## Start here

For a Chinese teaching explanation of the course, six-slide midterm deck and versioned research mechanisms, read [HiFusion 与 HiCrop 技术详解](HICROP_TECHNICAL_EXPLANATION.md). It explains the November 24 HiCrop-Route paper, from scale-matched retrieval to concentration gating, RGB-guided localization and blind Real-IAD transfer, and identifies the earlier midterm results separately.

Use `dev` for the integrated research archive and baseline summaries. The [designated paper branch](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/tree/docs/hifusion-paper-current/report/hifusion) contains `HiFusion.tex`, appendices, figures and references; the source is the current writing entry. The locally generated PDF is not committed. The manuscript is under active review in [PR #57](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/57).

The [research branch](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/tree/research/hifusion-next-diagnosis/research/outputs/hicrop_current) contains a later working snapshot of the method and metrics, rather than a standalone release. The live experiment may have progressed since the snapshot.

## Model and evidence

The research candidate combines four overlapping DINOv3-B/16 local crops with a DINOv2-G/registers SubspaceAD whole-image branch. Both use the same normal reference images. The local and global outputs produce separate localization and image scores. This is a multi-encoder system, so comparisons to smaller baselines are not equal-compute by default. Read the [frozen local/global protocol](../research/outputs/month_20261120/hicrop_global_local_20261120/protocol.md), the subsequent boundary, prominence and fallback protocols in the same directory, and the [working results](../research/outputs/month_20261120/hicrop_global_local_20261120/RESULTS.md) together. VisA and MVTec data were used in development; do not describe these results as independent confirmation.

[Baseline metrics and verification receipts](../research/outputs/baseline_metrics_20261120/README.md) distinguish GATE-AD and AnomalyDINO evaluation from comparisons under Flownomaly and VerdictAD protocols. Tables under public reference protocols can include our predictions or author-released decisions; they are not all new baseline inference.

## Code and execution status

The archived [RGB inference entry](../research/outputs/month_20261120/hicrop_global_local_20261120/predict.py), its local/global modules and `worker.sh` document the implementation used in the development environment. `worker.sh` names the original `/mnt/data/kaigeliang/...` Python environment, and modules load code and weights from sibling experiment directories. Copying the repository alone will not run this command; a portable, tested installation and inference entry is not yet available. The `research/hifusion-next-diagnosis` working snapshot relocates these scripts, so its original relative paths also need adjustment.

The model requires a CUDA-capable PyTorch environment, compatible OpenCV, NumPy, SciPy, Pillow, torchvision and the relevant DINOv3, DINOv2 and SubspaceAD implementations and pretrained weights. Weights and datasets are intentionally not in Git. Exact compatible versions and a clean-environment reproduction still need to be established; do not treat this dependency list as a tested install recipe. Do not change frozen experiment files or their hashes when adapting paths.

For manuscript tables, `report/hifusion/build_current_results.py` in the paper branch reads summaries from pinned Git commit `c9999789b675ce5d0dba56c97a1d65b0d3fc19c4`; ensure that commit is present locally before running it. `--verify` checks the committed table data and references, not new model inference. A LaTeX distribution and the dependencies used by that script are required to regenerate manuscript outputs.

## Boundaries

The archived results and receipts are preserved as research evidence. Model weights, datasets, per-image prediction caches and server environments are not included. The current branch split does not yet provide a single standalone, reproducible release; integrate a tested method package and final results after the ongoing experiment is sealed.
