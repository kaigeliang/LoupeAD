#!/usr/bin/env bash
set -euo pipefail
cd /data/disk1/home/kgliang033/projects/aiaa3201-ea-recovery
exec 9>runs/execution/launch.lock
flock -n 9 || exit 73
test ! -e runs/scores02
p=/data/disk1/home/kgliang033/venvs/aiaa3201-p1p2/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
trap 'c=$?; echo "{\"exit_code\":$c}" >runs/execution/exit.json' EXIT
timeout 3600 "$p" scripts/ea_calibration/recover.py --base /data/disk1/home/kgliang033/projects/aiaa3201 --preflight /data/disk1/home/kgliang033/projects/aiaa3201-ea-calibration/runs/preflight01 --dino-source /data/disk1/home/kgliang033/projects/aiaa3201-ea-calibration/runs/scores01/dino_scalars.json --out runs/scores02 >runs/execution/produce.log 2>&1
"$p" scripts/ea_calibration/seal.py --scores runs/scores02 --out runs/thresholds02 >runs/execution/seal.log 2>&1
"$p" scripts/ea_calibration/evaluate.py --sealed runs/thresholds02 --out runs/evaluation02 >runs/execution/evaluate.log 2>&1
"$p" scripts/ea_calibration/audit.py --scores runs/scores02 --sealed runs/thresholds02 --evaluation runs/evaluation02 --out runs/audit02 >runs/execution/audit.log 2>&1
