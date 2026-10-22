#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
task_python=/data/disk1/home/kgliang033/venvs/aiaa3201-p1p2/bin/python
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p runs/course_p3_rhpm_v1/logs
stage=initializing
trap 'code=$?; printf "{\"stage\":\"%s\",\"exit_code\":%s,\"finished_unix\":%s}\n" "$stage" "$code" "$(date +%s)" > runs/course_p3_rhpm_v1/pipeline_exit.json' EXIT
for stage in freeze audit preflight references bases synthetic score finalize; do
 "$task_python" -u scripts/course/run_p3_rhpm.py "$stage" > "runs/course_p3_rhpm_v1/logs/$stage.log" 2>&1
done
stage=predictions_complete
