#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base=/mnt/data/kaigeliang/hiad_course_20261117
export PYTHONPATH="/mnt/data/kaigeliang/strong_baselines_20261118/vendor:$base/extra_site:$base/compat_site" CUDA_VISIBLE_DEVICES="" XFORMERS_DISABLED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "soft_control/$1/$2"
"$base/.venv/bin/python" -u soft_control.py "$1" "$2" > "soft_control/$1/$2/run.log" 2>&1
