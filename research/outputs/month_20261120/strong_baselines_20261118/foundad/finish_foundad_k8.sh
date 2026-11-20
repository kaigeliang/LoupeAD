#!/usr/bin/env bash
set -euo pipefail
base=/mnt/data/kaigeliang/strong_baselines_20261118
data=/mnt/data/kaigeliang/hiad_course_20261117
out="$base/foundad_course/course_eval_seed0_k8_v1"
train="$base/foundad_course/production/visa_k8_s0"
mkdir -p "$out/tmp"
exec 9>"$out/coordinator.lock"
flock -n 9 || exit 0
while [[ ! -f "$train/complete.json" ]]; do
    if ! tmux has-session -t =cv_foundad_seed0_20261118 2>/dev/null; then
        [[ -f "$train/complete.json" ]] && break
        echo "Missing training completion receipt after trainer exited at $(date -Is)" >&2
        exit 1
    fi
    sleep 30
done
test -s "$train/train-step24000.pth.tar"
export CUDA_VISIBLE_DEVICES=3 PYTHONPATH="$base/vendor:$data/extra_site:$data/compat_site" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export TMPDIR="$out/tmp"
cd "$data"
for stage in smoke score evaluate; do
    echo "$stage $(date -Is)"
    .venv/bin/python -u "$base/course_foundad_k8.py" "$stage" --batch-size 8
done
.venv/bin/python -u "$base/verify_foundad_k8.py"
