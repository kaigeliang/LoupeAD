#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../hicrop_budget_study_20261120/env.sh
exec 9>.run.lock
flock -n 9
avail() {
    while true; do
        gpu=$(nvidia-smi --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader,nounits | awk -F', ' '$2>=12000 && $3<=15 {print $1;exit}')
        if [[ -n "$gpu" ]]; then
            nvidia-smi pmon -i "$gpu" -c 6 -s u -o DT > "gpu_admission_$(date +%s).log"
            sleep 2
            if nvidia-smi --id="$gpu" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits | awk -F', ' '($1>=12000 && $2<=15) {ok=1} END {exit !ok}'; then
                echo "$gpu"
                return 0
            fi
        fi
        echo "WAIT_IDLE $(date -Is)" >&2
        sleep 15
    done
}
for ds in mvtec visa; do
    if [[ -s scores/$ds/seal.json ]]; then continue; fi
    export CUDA_VISIBLE_DEVICES=$(avail)
    echo "GPU_START $ds $CUDA_VISIBLE_DEVICES $(date -Is)"
    nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv
    nvidia-smi pmon -i "$CUDA_VISIBLE_DEVICES" -d 5 -s u -o DT > "gpu_$ds.log" &
    monitor=$!
    trap 'kill "$monitor" 2>/dev/null || true' EXIT
    if [[ ! -s smoke_$ds.json ]]; then "$py" -u run_extension.py "$ds" smoke; fi
    "$py" -u run_extension.py "$ds" produce
    kill "$monitor" 2>/dev/null || true
    wait "$monitor" 2>/dev/null || true
    trap - EXIT
    echo "GPU_FINISH $ds $(date -Is)"
done
