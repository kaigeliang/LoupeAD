#!/usr/bin/env bash
# Resume unchanged evaluation from completed per-class parts; do not rerun GPU.
set -euo pipefail
cd "$(dirname "$0")/../.."
task_python=/data/disk1/home/kgliang033/venvs/aiaa3201-p1p2/bin/python
stage=evaluation
trap 'code=$?; printf "{\"stage\":\"%s\",\"exit_code\":%s,\"finished_unix\":%s}\n" "$stage" "$code" "$(date +%s)" > runs/course_p3_rhpm_v1/postprocess_resume_exit.json' EXIT
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$task_python" -u scripts/course/evaluate_p3_rhpm.py --workers 4 > runs/course_p3_rhpm_v1/logs/evaluate_resume.log 2>&1
stage=verification
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 "$task_python" -u scripts/course/verify_p3_rhpm.py > runs/course_p3_rhpm_v1/logs/verify.log 2>&1
"$task_python" scripts/course/check_p3_rhpm_image.py > runs/course_p3_rhpm_v1/logs/image_replay_final.log 2>&1
stage=complete
