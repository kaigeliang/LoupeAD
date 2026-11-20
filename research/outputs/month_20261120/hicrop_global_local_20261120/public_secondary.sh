#!/usr/bin/env bash
set -euo pipefail
lab="$HOME/projects/hicrop_global_local_20261120"
runtime="$HOME/projects/related_baselines_setup_20261117/hiad-env/bin/python"
cd "$lab/transfer_env/hicrop_global_local_20261120"
checkpoint="$lab/transfer_env/subspace_course_parallel_20261117/weights/dinov2-g-registers/model.safetensors"
until [[ -f "$checkpoint" && "$(stat -c %s "$checkpoint")" == 4546030112 ]]; do sleep 20; done
export CUDA_VISIBLE_DEVICES=GPU-33996de9-eec4-e94b-5ce9-97e14150f401
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
rgb_dir=/data/disk1/shared/aiaa3201/project2_anomaly/VisA
"$runtime" -u public_branches.py whole --manifest "$lab/host_parity/audit.json" --rgb "$rgb_dir" --out "$lab/host_parity/run" --categories candle
"$runtime" -u public_parity.py check "$lab/host_parity"
"$runtime" -u public_branches.py whole --manifest "$lab/manifest.json" --rgb "$rgb_dir" --out "$lab/public_branches" --categories candle capsules pcb1 macaroni2 fryum pcb4
