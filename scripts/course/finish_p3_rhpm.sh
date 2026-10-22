#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
task_python=/data/disk1/home/kgliang033/venvs/aiaa3201-p1p2/bin/python
stage=waiting_predictions
trap 'code=$?; printf "{\"stage\":\"%s\",\"exit_code\":%s,\"finished_unix\":%s}\n" "$stage" "$code" "$(date +%s)" > runs/course_p3_rhpm_v1/postprocess_exit.json' EXIT
while [ ! -f runs/course_p3_rhpm_v1/pipeline_exit.json ]; do sleep 20; done
"$task_python" -c 'import json; assert json.load(open("runs/course_p3_rhpm_v1/pipeline_exit.json"))["exit_code"]==0'
stage=evaluation
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 "$task_python" -u scripts/course/benchmark_p3_rhpm.py > runs/course_p3_rhpm_v1/logs/benchmark.log 2>&1 &
benchmark_pid=$!
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$task_python" -u scripts/course/evaluate_p3_rhpm.py --workers 2 > runs/course_p3_rhpm_v1/logs/evaluate.log 2>&1
stage=verification
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 "$task_python" -u scripts/course/verify_p3_rhpm.py > runs/course_p3_rhpm_v1/logs/verify.log 2>&1
wait "$benchmark_pid"
stage=complete
