#!/usr/bin/env bash
# Run after the main pipeline has released its lock; visual review remains manual.
set -euo pipefail
cd "$(dirname "$0")/../.."
TASK_PYTHON="$HOME/venvs/aiaa3201-p1p2/bin/python"
TASK_RUN=runs/course_p1p2_v1
mkdir -p "$TASK_RUN/logs"
exec 9>"$TASK_RUN/pipeline.lock"
flock -n 9 || { echo 'Main pipeline is still running'; exit 1; }
exec 8>"$TASK_RUN/reporting.lock"
flock -n 8 || { echo 'A reporting run already owns the lock'; exit 1; }
export XFORMERS_DISABLED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg
"$TASK_PYTHON" -c 'import json; r=json.load(open("research/outputs/course_p1p2/evaluation_receipt.json")); assert r["status"]=="ALL_CONFIGURATIONS_EVALUATED" and not r["binning_review_required"]'
for task_spec in 'template common448' 'template_noalign common448' 'ae common448' 'ad common448' 'ad native_ad448' 'ac common448' 'ac native_ac518'; do
    read -r task_method task_track <<< "$task_spec"
    printf 'BENCHMARK_START %s %s %s\n' "$task_method" "$task_track" "$(date -Is)"
    "$TASK_PYTHON" -u scripts/course/benchmark.py "$task_method" --track "$task_track" > "$TASK_RUN/logs/benchmark_${task_method}_${task_track}.log" 2>&1
    printf 'BENCHMARK_COMPLETE %s %s %s\n' "$task_method" "$task_track" "$(date -Is)"
done
if [[ ! -f research/outputs/course_p1p2/p1_stress.json ]]; then
    "$TASK_PYTHON" -u scripts/course/p1_stress.py > "$TASK_RUN/logs/p1_stress.log" 2>&1
fi
"$TASK_PYTHON" -u scripts/course/pixel_oracle.py > "$TASK_RUN/logs/pixel_oracle.log" 2>&1
"$TASK_PYTHON" -u scripts/course/report_tables.py
"$TASK_PYTHON" -u scripts/course/analysis_tables.py diagnostics
"$TASK_PYTHON" -u scripts/course/analysis_tables.py efficiency
"$TASK_PYTHON" -u scripts/course/failure_gallery.py select
"$TASK_PYTHON" -u scripts/course/failure_gallery.py reconstruct
"$TASK_PYTHON" -u scripts/course/failure_gallery.py render
"$TASK_PYTHON" -u scripts/course/collect_receipts.py
"$TASK_PYTHON" -u scripts/course/verify_results.py > "$TASK_RUN/logs/verification.log" 2>&1
printf 'REPORTING_CHECKS_COMPLETE_AWAITING_VISUAL_REVIEW %s\n' "$(date -Is)"
