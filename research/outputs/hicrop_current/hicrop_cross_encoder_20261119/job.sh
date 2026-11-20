#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base=/mnt/data/kaigeliang/hiad_course_20261117
export PYTHONPATH="/mnt/data/kaigeliang/strong_baselines_20261118/vendor:$base/extra_site:$base/compat_site"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$3" CUBLAS_WORKSPACE_CONFIG=:4096:8 XFORMERS_DISABLED=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
mkdir -p "$2/$1"
exec 9>"$2/$1/job.lock"
flock -n 9 || exit 0
"$base/.venv/bin/python" -u run.py "$1" "$2" > "$2/$1/score.log" 2>&1
CUDA_VISIBLE_DEVICES="" "$base/.venv/bin/python" -u evaluate.py "$1" "$2" > "$2/$1/eval.log" 2>&1
