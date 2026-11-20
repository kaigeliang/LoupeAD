#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base=/mnt/data/kaigeliang/hiad_course_20261117
export PYTHONPATH="/mnt/data/kaigeliang/strong_baselines_20261118/vendor:$base/extra_site:$base/compat_site" CUDA_VISIBLE_DEVICES="" XFORMERS_DISABLED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
ds=$1
for enc in v2 v3 wrn; do
    if [[ "$enc" == wrn ]]; then grid="common_retrieval/$ds/wrn"; else grid="$ds/$enc"; fi
    if [[ "$ds/$enc" != visa/v3 ]]; then while ! test -s "$grid/seal.json"; do sleep 10; done; fi
    mkdir -p "mask_control/$ds/$enc"
    "$base/.venv/bin/python" -u mask_control.py "$ds" "$enc" > "mask_control/$ds/$enc/run.log" 2>&1
done
