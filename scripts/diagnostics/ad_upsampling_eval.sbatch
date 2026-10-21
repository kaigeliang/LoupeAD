#!/bin/bash
#SBATCH --job-name=ad-upsample-eval
#SBATCH --partition=i64m512u
#SBATCH --qos=i64m512u
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=logs/ad-upsampling-eval-%j.out
#SBATCH --error=logs/ad-upsampling-eval-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the isolated HPC project root}"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export PYTHONUNBUFFERED=1
venv/bin/python scripts/diagnostics/analyze_ad_upsampling.py \
  --output "$PWD/runs/ad_upsampling_d027_20261021_v1"
