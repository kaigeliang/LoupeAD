#!/bin/bash
#SBATCH --job-name=ad-upsample-d027
#SBATCH --partition=emergency_gpu
#SBATCH --qos=emergency_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a800:1
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=logs/ad-upsampling-%j.out
#SBATCH --error=logs/ad-upsampling-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the isolated HPC project root}"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export PYTHONUNBUFFERED=1 XFORMERS_DISABLED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export MPLCONFIGDIR="$PWD/cache/matplotlib"
mkdir -p "$MPLCONFIGDIR"
test -x venv/bin/python
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used --format=csv
tools/bin/uv pip freeze --python venv/bin/python > logs/environment-${SLURM_JOB_ID}.txt
/opt/slurm/bin/srun venv/bin/python scripts/diagnostics/run_ad_upsampling.py \
  --authorization '你去hpc跑一下gpu看看吧' \
  --output "$PWD/runs/ad_upsampling_d027_20261021_v1"
