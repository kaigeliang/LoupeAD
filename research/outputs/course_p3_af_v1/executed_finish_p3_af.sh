#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
task_python=/data/disk1/home/kgliang033/venvs/aiaa3201-p1p2/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p runs/course_p3_af_v1/logs
stage=waiting_for_frozen_predictions
trap 'code=$?; printf "{\"stage\":\"%s\",\"exit_code\":%s,\"finished_unix\":%s}\n" "$stage" "$code" "$(date +%s)" > runs/course_p3_af_v1/postprocess_exit.json' EXIT
while ! test -f runs/course_p3_af_v1/pipeline_exit.json; do sleep 5; done
"$task_python" -c 'import json; p=json.load(open("runs/course_p3_af_v1/pipeline_exit.json")); assert p["exit_code"]==0 and p["stage"]=="predictions_complete",p'
stage=evaluation_and_cost
"$task_python" -m unittest discover -s tests -p 'test_p3_af*.py' > runs/course_p3_af_v1/logs/tests.log 2>&1
"$task_python" -u scripts/course/evaluate_p3_af.py --workers 4 > runs/course_p3_af_v1/logs/evaluation.log 2>&1 &
evaluation_pid=$!
for mode in dino ac joint selective; do
  "$task_python" -u scripts/course/benchmark_p3_af.py "$mode" > "runs/course_p3_af_v1/logs/benchmark_$mode.log" 2>&1
done
wait "$evaluation_pid"
stage=independent_verification
"$task_python" -u scripts/course/verify_p3_af.py > runs/course_p3_af_v1/logs/verification.log 2>&1
stage=figures_and_cases
"$task_python" scripts/course/report_p3_af.py figures > runs/course_p3_af_v1/logs/figures.log 2>&1
"$task_python" scripts/course/report_p3_af.py gallery > runs/course_p3_af_v1/logs/gallery.log 2>&1
stage=report
"$task_python" scripts/course/report_p3_af.py report > runs/course_p3_af_v1/logs/report.log 2>&1
stage=complete
