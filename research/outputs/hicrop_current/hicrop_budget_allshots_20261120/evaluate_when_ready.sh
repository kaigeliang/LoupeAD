#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../hicrop_budget_study_20261120/env.sh
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for ds in mvtec visa; do
    until [[ -s scores/$ds/seal.json ]]; do
        tmux has-session -t =cv_hicrop_allshots_20261120 || { echo "GPU session exited before seal: $ds"; exit 1; }
        sleep 15
    done
    if [[ ! -s scores/$ds/evaluation.json ]]; then "$py" -u evaluate.py "$ds" --workers 4; fi
done
