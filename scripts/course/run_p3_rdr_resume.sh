#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=/data/disk1/home/kgliang033/venvs/aiaa3201-p1p2/bin/python
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
stage=batched_score
trap 'code=$?; printf "{\"stage\":\"%s\",\"exit_code\":%s,\"finished_unix\":%s,\"resume\":\"user_authorized_batching\"}\n" "$stage" "$code" "$(date +%s)" > runs/course_p3_rdr_v1/pipeline_exit.json' EXIT
"$PY" -u scripts/course/run_p3_rdr_batched.py score > runs/course_p3_rdr_v1/logs/score_batched.log 2>&1
stage=finalize
"$PY" -u scripts/course/run_p3_rdr.py finalize > runs/course_p3_rdr_v1/logs/finalize.log 2>&1
stage=predictions_complete
