#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p runs/brightness_execution01
exec 9>runs/brightness_execution01/launch.lock
flock -n 9 || exit 75
[ ! -e runs/brightness_execution01/started.json ] || exit 76
[ ! -e runs/brightness_scores01 ] || exit 77
PY=/data/disk1/home/kgliang033/venvs/aiaa3201-p1p2/bin/python
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
"$PY" - <<'PY'
import json,subprocess,os,time
from pathlib import Path
assert not subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],text=True).strip()
Path('runs/brightness_execution01/started.json').write_text(json.dumps(dict(pid=os.getppid(),time=time.time(),commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())))
PY
set +e
timeout 3600 "$PY" scripts/brightness_probe/produce.py --base /data/disk1/home/kgliang033/projects/aiaa3201 --preflight /data/disk1/home/kgliang033/projects/aiaa3201-ea-calibration/runs/preflight01 --out runs/brightness_scores01 --allow-shared-gpu >runs/brightness_execution01/produce.log 2>&1
rc=$?
if [ "$rc" -eq 0 ]; then
 "$PY" scripts/brightness_probe/analyze.py --scores runs/brightness_scores01 --out runs/brightness_analysis01 >runs/brightness_execution01/analyze.log 2>&1
 rc=$?
fi
"$PY" - "$rc" <<'PY'
import json,sys,time
from pathlib import Path
Path('runs/brightness_execution01/exit.json').write_text(json.dumps(dict(exit_code=int(sys.argv[1]),time=time.time())))
PY
exit "$rc"
