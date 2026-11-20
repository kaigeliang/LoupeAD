#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
runtime=/mnt/data/kaigeliang/hiad_course_20261117
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=GPU-1d1b60ab-704e-860f-1697-acc97aec66b1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 XFORMERS_DISABLED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="/mnt/data/kaigeliang/strong_baselines_20261118/vendor:$runtime/extra_site:$runtime/compat_site"
"$runtime/.venv/bin/python" -u produce.py main > score.log 2>&1
CUDA_VISIBLE_DEVICES="" "$runtime/.venv/bin/python" -u evaluate.py > evaluate.log 2>&1
CUDA_VISIBLE_DEVICES="" "$runtime/.venv/bin/python" -u evaluate_pair.py > pair.log 2>&1
