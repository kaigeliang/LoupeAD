#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
runtime=/mnt/data/kaigeliang/hiad_course_20261117
export TMPDIR="$PWD/scratch" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${1:?GPU UUID or cpu}"
shift
if [[ "$CUDA_VISIBLE_DEVICES" == cpu ]]; then export CUDA_VISIBLE_DEVICES=""; fi
export CUBLAS_WORKSPACE_CONFIG=:4096:8 XFORMERS_DISABLED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH="/mnt/data/kaigeliang/strong_baselines_20261118/vendor:$runtime/extra_site:$runtime/compat_site"
mkdir -p "$TMPDIR" logs
exec "$runtime/.venv/bin/python" -u "$@"
