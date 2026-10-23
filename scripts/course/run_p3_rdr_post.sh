#!/usr/bin/env bash
set -uo pipefail
cd /data/disk1/home/kgliang033/projects/aiaa3201
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 XFORMERS_DISABLED=1
PY=/data/disk1/home/kgliang033/venvs/aiaa3201-p1p2/bin/python
W=runs/course_p3_rdr_v1
while [ ! -f "$W/pipeline_exit.json" ]; do sleep 10; done
"$PY" -c "import json; assert json.load(open('$W/pipeline_exit.json'))['exit_code']==0" || exit 1
"$PY" -u scripts/course/evaluate_p3_rdr.py --workers 4 > "$W/logs/evaluation.log" 2>&1 &
EPID=$!
"$PY" -u scripts/course/benchmark_p3_rdr.py > "$W/logs/benchmark.log" 2>&1
BENCH=$?
wait "$EPID"
EVAL=$?
"$PY" -u scripts/course/verify_p3_rdr.py > "$W/logs/verification.log" 2>&1 &
VPID=$!
"$PY" -u scripts/course/diagnose_p3_rdr.py > "$W/logs/diagnostics.log" 2>&1
DIAG=$?
wait "$VPID"
VERIFY=$?
"$PY" -u scripts/course/check_p3_rdr_image.py > "$W/logs/image_replay.log" 2>&1
REPLAY=$?
"$PY" -c "import json,time; json.dump(dict(benchmark=$BENCH,evaluation=$EVAL,verification=$VERIFY,diagnostics=$DIAG,image_replay=$REPLAY,finished_unix=time.time()),open('$W/post_exit.json','w'),indent=2)"
