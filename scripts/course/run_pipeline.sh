#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
TASK_ROOT="$PWD"
TASK_PYTHON="$HOME/venvs/aiaa3201-p1p2/bin/python"
mkdir -p runs/course_p1p2_v1/logs
exec 9>runs/course_p1p2_v1/pipeline.lock
flock -n 9 || { echo 'Existing pipeline owns the lock'; exit 1; }
export XFORMERS_DISABLED=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MPLBACKEND=Agg
printf 'PIPELINE_START %s\n' "$(date -Is)"
"$TASK_PYTHON" scripts/course/prepare.py extract
"$TASK_PYTHON" -m pytest -q tests/test_course_baselines.py
for task_spec in 'rgb common448' 'template common448' 'ad common448' 'ad native_ad448' 'ac common448' 'ac native_ac518' 'ae common448'; do
    read -r task_stage task_track <<< "$task_spec"
    printf 'STAGE_START %s %s %s\n' "$task_stage" "$task_track" "$(date -Is)"
    "$TASK_PYTHON" -u scripts/course/run_baselines.py "$task_stage" --track "$task_track" > "runs/course_p1p2_v1/logs/${task_stage}_${task_track}.log" 2>&1
    printf 'STAGE_COMPLETE %s %s %s\n' "$task_stage" "$task_track" "$(date -Is)"
done
"$TASK_PYTHON" -u scripts/course/evaluate.py > runs/course_p1p2_v1/logs/evaluate.log 2>&1
printf 'PIPELINE_SCORING_AND_METRICS_COMPLETE %s\n' "$(date -Is)"
