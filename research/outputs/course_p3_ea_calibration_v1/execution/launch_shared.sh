#!/usr/bin/env bash
# User authorized bounded shared execution; frozen experiment source unchanged.
set -euo pipefail
cd "$(dirname "$0")/../.."
task_python=/data/disk1/home/kgliang033/venvs/aiaa3201-p1p2/bin/python
task_base=/data/disk1/home/kgliang033/projects/aiaa3201
mkdir -p runs/execution
exec 9>runs/execution/launch.lock
flock -n 9 || exit 73
test ! -e runs/execution/started.json || { echo 'Already launched; inspect existing process and artifacts'; exit 73; }
test ! -e runs/scores01 || { echo 'Output exists; no automatic overwrite/retry'; exit 73; }
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
"$task_python" - <<'PY'
from scripts.ea_calibration.common import check,read,save,sha
from pathlib import Path
import time,os,subprocess
check()
audit=read('runs/preflight01/receipt.json')
assert audit['status']=='PASS_ID_AND_EXACT_CONTENT'
for n,h in audit['artifacts'].items():assert sha(Path('runs/preflight01')/n)==h
save('runs/execution/started.json',dict(started_unix=time.time(),launcher_pid=os.getppid(),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),shared_gpu=True))
PY
trap 'task_code=$?; "$task_python" -c "import json,time; from pathlib import Path; Path(\"runs/execution/exit.json\").write_text(json.dumps(dict(exit_code=$task_code,ended_unix=time.time())))"' EXIT
timeout 3600 "$task_python" scripts/ea_calibration/produce.py --base "$task_base" --preflight runs/preflight01 --out runs/scores01 --allow-shared-gpu >runs/execution/produce.log 2>&1
"$task_python" scripts/ea_calibration/seal.py --scores runs/scores01 --out runs/thresholds01 >runs/execution/seal.log 2>&1
"$task_python" scripts/ea_calibration/evaluate.py --sealed runs/thresholds01 --out runs/evaluation01 >runs/execution/evaluate.log 2>&1
"$task_python" scripts/ea_calibration/audit.py --scores runs/scores01 --sealed runs/thresholds01 --evaluation runs/evaluation01 --out runs/audit01 >runs/execution/audit.log 2>&1
