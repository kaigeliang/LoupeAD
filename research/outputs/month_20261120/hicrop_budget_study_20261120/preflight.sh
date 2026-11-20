#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
export CUDA_VISIBLE_DEVICES=""
for ds in mvtec visa; do
  for rule in nn pca; do
    "$py" -u score_budget.py "$ds" "$rule" --cpu-smoke
  done
done
