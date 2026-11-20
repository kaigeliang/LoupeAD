#!/usr/bin/env bash
set -euo pipefail
base=/mnt/data/kaigeliang/strong_baselines_20261118
while tmux has-session -t =cv_foundad_k4_s0_20261118 2>/dev/null; do sleep 30; done
test -f "$base/foundad_course/production/visa_k4_s0/complete.json" || exit 1
cd /mnt/data/kaigeliang/hiad_course_20261117
export CUDA_VISIBLE_DEVICES=3 PYTHONPATH="$base/vendor:$PWD/extra_site:$PWD/compat_site" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for k in 4 1 2 8; do
 for seed in 0; do
  name="visa_k${k}_s${seed}"
  if [[ -f "$base/foundad_course/production/$name/complete.json" ]]; then echo "QUEUE_SKIP_SEALED $name $(date -Is)"; continue; fi
  test ! -e "$base/foundad_course/production/$name" || exit 1
  avail=$(df -Pk "$base" | awk 'NR==2 {print $4}')
  (( avail > 104857600 )) || exit 1
  echo "QUEUE_START $name $(date -Is)"
  .venv/bin/python -u "$base/run_foundad.py" --k "$k" --seed "$seed" > "$base/foundad_${name}.log" 2>&1
  test -f "$base/foundad_course/production/$name/complete.json" || exit 1
  echo "QUEUE_COMPLETE $name $(date -Is)"
 done
done
echo FOUNDAD_ALL_TRAIN_COMPLETE
