#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base=/mnt/data/kaigeliang/hiad_course_20261117
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=GPU-1d1b60ab-704e-860f-1697-acc97aec66b1
export PYTHONPATH="/mnt/data/kaigeliang/strong_baselines_20261118/vendor:$base/extra_site:$base/compat_site"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8 XFORMERS_DISABLED=1
py="$base/.venv/bin/python"
trap 'echo "FAILED at line $LINENO" >&2' ERR
for stage in main large; do
  "$py" -u produce.py "$stage"
  "$py" -u evaluate.py "$stage"
done
