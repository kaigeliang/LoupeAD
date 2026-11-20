#!/usr/bin/env bash
# Run under tmux from the HiAD root. Rerunning continues from atomic cell seals.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/extra_site:$PWD/compat_site"
export TORCH_HOME="$PWD/weights/torch-hub"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
exec 9>logs/hiad-detail-stages.lock
flock -n 9
sha256sum -c course_runtime/hiad_detail_frozen_20261118.sha256
sha256sum -c course_runtime/hiad_acceleration_frozen_20261118.sha256
echo "ACCEL_ENGINE_READY $(date -Is)"
runner=hiad_tai_fast_runner.py
py=.venv/bin/python
rundir=course_runtime

function any_running() {
    local prefix=$1 gpu
    for gpu in {0..3}; do
        if tmux has-session -t "=${prefix}_gpu${gpu}" 2>/dev/null; then
            return 0
        fi
    done
    return 1
}

function count_seals() {
    local arm=$1
    if [[ $arm == original ]]; then
        awk '/^TAI_HIAD_COMPLETE / {print $3, $4, $5}' logs/hiad-gpu?.log logs/hiad-resume-gpu?.log 2>/dev/null | sort -u | wc -l || true
    else
        awk '/^TAI_HIAD_COMPLETE / {print $3, $4, $5}' logs/hiad-low-gpu?.log 2>/dev/null | sort -u | wc -l || true
    fi
}

function launch_missing_shards() {
    local arm=$1 prefix=$2 logstem=$3 gpu
    for gpu in {0..3}; do
        if ! tmux has-session -t "=${prefix}_gpu${gpu}" 2>/dev/null; then
            tmux new-session -d -s "${prefix}_gpu${gpu}" -c "$PWD" \
                "env PYTHONPATH=$PYTHONPATH TORCH_HOME=$TORCH_HOME OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 $py -u $rundir/$runner $gpu $arm >> logs/${logstem}-gpu${gpu}.log 2>&1"
        fi
    done
}

function collect() {
    local arm=$1 prefix=$2 logstem=$3 recorded=-1 count
    while any_running "$prefix"; do
        count=$(count_seals "$arm")
        if (( count > recorded )); then
            "$py" -u "$rundir/evaluate_hiad_detail.py" "$arm" --cache-available
            recorded=$count
        fi
        sleep 45
    done
}

function finalize() {
    local arm=$1
    "$py" -u "$rundir/hiad_verify_seals.py" "$arm" --require-full > "logs/hiad-$arm-full-seals.tmp"
    mv "logs/hiad-$arm-full-seals.tmp" "logs/hiad-$arm-full-seals.json"
    "$py" -u "$rundir/evaluate_hiad_detail.py" "$arm"
}

echo "PHASE1_BEGIN $(date -Is)"
collect original cv_hiad_tai hiad
while tmux has-session -t =cv_hiad_fast_cutover 2>/dev/null; do sleep 5; done
collect original cv_hiad_resume hiad-resume
if (( $(count_seals original) < 144 )); then
    echo "PHASE1_RECOVER_MISSING $(date -Is)"
    launch_missing_shards original cv_hiad_resume hiad-resume
    collect original cv_hiad_resume hiad-resume
fi
finalize original
"$py" -u "$rundir/compare_hiad_detail.py"
echo "PHASE1_COMPLETE $(date -Is)"

"$py" -c 'import json; assert json.load(open("logs/hiad-crop-detail-parity.json"))["status"] == "PASS"'
echo "PHASE2_BEGIN $(date -Is)"
collect low cv_hiad_low hiad-low
if (( $(count_seals low) < 144 )); then
    launch_missing_shards low cv_hiad_low hiad-low
    collect low cv_hiad_low hiad-low
fi
if (( $(count_seals low) < 144 )); then
    echo "PHASE2_RECOVER_MISSING $(date -Is)"
    launch_missing_shards low cv_hiad_low hiad-low
    collect low cv_hiad_low hiad-low
fi
finalize low
"$py" -u "$rundir/compare_hiad_detail.py"
echo "PHASE2_COMPLETE $(date -Is)"
