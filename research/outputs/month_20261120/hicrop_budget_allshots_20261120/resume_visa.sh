#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../hicrop_budget_study_20261120/env.sh
exec 9>.run.lock
flock -n 9
test -f smoke_visa.json
GPU=GPU-33996de9-eec4-e94b-5ce9-97e14150f401
while ! nvidia-smi --id="$GPU" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits |
    awk -F', ' '($1>=12000 && $2<=15) {ok=1} END {exit !ok}'; do sleep 15; done
export CUDA_VISIBLE_DEVICES="$GPU"
echo "RECOVERY_BEGIN $(date -Is)" >> stages.log
nvidia-smi pmon -i "$GPU" -d 5 -s u -o DT >> gpu_visa.log &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
"$py" -u resume_frozen_mask.py visa produce >> stages.log 2>&1
echo "GPU_FINISH visa $(date -Is)" >> stages.log
