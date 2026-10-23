#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=/data/disk1/home/kgliang033/venvs/aiaa3201-p1p2/bin/python
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
stage=data_wait
trap 'code=$?; printf "{\"stage\":\"%s\",\"exit_code\":%s,\"finished_unix\":%s}\n" "$stage" "$code" "$(date +%s)" > runs/course_p3_dpm_v1/s0_exit.json' EXIT
while [ ! -f runs/course_p3_dpm_v1/data_exit.txt ]; do sleep 10; done
test "$(cat runs/course_p3_dpm_v1/data_exit.txt)" = 0
stage=unit_tests
"$PY" -m unittest tests.test_p3_dpm tests.test_p3_dpm_training -v > runs/course_p3_dpm_v1/logs/tests.log 2>&1
stage=synthetic_audit
"$PY" -u scripts/course/audit_p3_dpm_data.py > runs/course_p3_dpm_v1/logs/synthetic_audit.log 2>&1
stage=training
"$PY" -u scripts/course/train_p3_dpm.py train > runs/course_p3_dpm_v1/logs/train.log 2>&1
stage=s0_evaluation
"$PY" -u scripts/course/train_p3_dpm.py evaluate_s0 > runs/course_p3_dpm_v1/logs/s0_evaluation.log 2>&1
stage=s0_complete
