#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ssh -o BatchMode=yes -o ConnectTimeout=12 kliang-server '
  set -euo pipefail
  cd ~/projects/hicrop_budget_allshots_20261120
  test -s scores/mvtec/evaluation.json && test -s scores/visa/evaluation.json
  {
     printf "%s\0" smoke_mvtec.json smoke_visa.json eval_preflight_receipt.json stages.log evaluate.log gpu_mvtec.log gpu_visa.log mask_recovery.jsonl recoveries/stages_mask_guard.log
     find scores -type f \( -name complete.json -o -name seal.json -o -name evaluation.json \) -print0
     find . -maxdepth 1 -name "gpu_admission_*.log" -print0
  } | tar --null -T - -czf -
' | tar -xzf -
python3 summarize.py > summary.log
python3 make_report.py
