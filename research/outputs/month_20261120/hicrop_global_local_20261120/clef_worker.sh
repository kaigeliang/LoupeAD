#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="$1"
shift
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export HF_HOME="$PWD/clef_runtime/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
shared=/mnt/data/kaigeliang/hiad_course_20261117
export PYTHONPATH="$PWD/clef_runtime/site:$PWD/public/author/native:/mnt/data/kaigeliang/strong_baselines_20261118/vendor:$shared/extra_site:$shared/compat_site"
exec /mnt/data/kaigeliang/hiad_course_20261117/.venv/bin/python -u "$@"
