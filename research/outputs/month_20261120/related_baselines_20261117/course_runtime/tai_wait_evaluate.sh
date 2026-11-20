#!/usr/bin/env bash
set -euo pipefail
cd /mnt/data/kaigeliang/hiad_course_20261117
while tmux has-session -t cv_hiad_tai_gpu0 2>/dev/null || tmux has-session -t cv_hiad_tai_gpu1 2>/dev/null || tmux has-session -t cv_hiad_tai_gpu2 2>/dev/null || tmux has-session -t cv_hiad_tai_gpu3 2>/dev/null; do sleep 60; done
for gpu in 0 1 2 3; do grep -q "TAI_HIAD_SHARD_COMPLETE $gpu" "logs/hiad-gpu${gpu}.log" || { echo "TAI_HIAD_SHARD_INCOMPLETE $gpu"; exit 1; }; done
export PYTHONPATH="$PWD/extra_site:$PWD/compat_site" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
.venv/bin/python -u course_runtime/evaluate_hiad_tai.py
