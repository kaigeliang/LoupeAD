#!/usr/bin/env bash
set -euo pipefail
base=/mnt/data/kaigeliang/strong_baselines_20261118
while tmux has-session -t =cv_gate_k4_s0_20261118 2>/dev/null; do sleep 20; done
test -f "$base/gate_course/production/candle_k4_s0.train.pt" || exit 1
cd /mnt/data/kaigeliang/hiad_course_20261117
export CUDA_VISIBLE_DEVICES=3 PYTHONPATH="$base/source/GATE-AD/src:$base/vendor:$PWD/extra_site:$PWD/compat_site" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for k in 4 1 2 8; do
 for seed in 0; do
  for cls in candle capsules cashew chewinggum fryum pipe_fryum macaroni1 macaroni2 pcb1 pcb2 pcb3 pcb4; do
   name="${cls}_k${k}_s${seed}"
   if [[ -f "$base/gate_course/production/$name.train.pt" ]]; then echo "QUEUE_SKIP_SEALED $name $(date -Is)"; continue; fi
   echo "QUEUE_START $name $(date -Is)"
   .venv/bin/python -u "$base/gate_train_only.py" --dataset visa --object_name "$cls" --data_root "$PWD/data" --visa_split_csv "$base/normal_reference_views/visa_k${k}_s${seed}/gate_train_and_unlabelled_queries.csv" --model_name dinov3_vitb16 --device cuda:0 --backbone_ckpt "$base/dinov3_vitb16_hf_reverse_candidate.pth" --shots "$k" --seed "$seed" --epochs 2000 --out_dir "$base/gate_course/production" --run_name "$name" > "$base/gate_course/production/${name}.log" 2>&1
   test -f "$base/gate_course/production/$name.train.pt" || exit 1
   echo "QUEUE_COMPLETE $name $(date -Is)"
  done
 done
done
echo GATE_ALL_TRAIN_COMPLETE
