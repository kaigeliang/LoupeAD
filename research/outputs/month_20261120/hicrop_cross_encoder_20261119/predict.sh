#!/usr/bin/env bash
set -euo pipefail
dir=$(cd "$(dirname "$0")" && pwd)
root=$(dirname "$dir")
runtime="$root/hiad_course_20261117"
export PYTHONPATH="$root/strong_baselines_20261118/vendor:$runtime/extra_site:$runtime/compat_site${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8 XFORMERS_DISABLED=1
exec "$runtime/.venv/bin/python" "$dir/predict.py" "$@"
