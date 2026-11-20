#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
exec 9>.run.lock
flock -n 9 || exit 0
idle_gpu() {
  while true; do
    available=$(nvidia-smi --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader,nounits | awk -F', ' '$2>=12000 && $3<=15 {print $1;exit}')
    if [[ -n "$available" ]]; then
      sleep 6
      if nvidia-smi --id="$available" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits | awk -F', ' '($1>=12000 && $2<=15) {ok=1} END {exit !ok}'; then echo "$available"; return; fi
    fi
    sleep 25
  done
}
for stage in 'mvtec nn' 'mvtec pca' 'visa pca'; do
  read -r ds rule <<<"$stage"
  if [[ ! -s cpu_preflight/$ds/$rule/seal.json ]]; then
    while [[ ! -s cpu_preflight/$ds/$rule/seal.json ]]; do
      tmux has-session -t =hc20budget_cpu || { echo "preflight stopped at $ds/$rule"; exit 1; }
      sleep 7
    done
  fi
  if [[ -s scores/$ds/$rule/evaluation.json ]]; then
    "$py" -c 'import json,sys; assert json.load(open(sys.argv[1]))["anchor_pass"]' "scores/$ds/$rule/evaluation.json"
    continue
  fi
  echo "waiting for available compute $ds $rule $(date -Is)"
  if [[ ! -s scores/$ds/$rule/seal.json ]]; then
    export CUDA_VISIBLE_DEVICES=$(idle_gpu)
    echo "starting $ds $rule on $CUDA_VISIBLE_DEVICES $(date -Is)"
    nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory --format=csv
    if [[ "$rule" == pca ]]; then driver=score_pca.py; else driver=score_budget.py; fi
    "$py" -u "$driver" "$ds" "$rule"
  fi
  CUDA_VISIBLE_DEVICES="" "$py" -u evaluate_budget.py "$ds" "$rule"
  echo "scored and evaluated $ds $rule $(date -Is)"
done
