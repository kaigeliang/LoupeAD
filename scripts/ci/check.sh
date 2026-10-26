#!/usr/bin/env bash
# Explicit allowlist: synthetic tests and saved evidence only; no experiment runners.
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -m pytest -q -p no:cacheprovider \
  tests/test_mvtec_ad_contract.py tests/test_ea_calibration.py \
  scripts/research/test_extract_rank_error_maps.py
python scripts/research/validate_course_review.py
python scripts/research/analyze_rank_errors.py --self-test
python scripts/research/audit_rank_errors.py --self-test
review_dir=$(mktemp -d)
trap 'rm -f "$review_dir/audit.json"; rmdir "$review_dir"' EXIT
python scripts/research/audit_rank_errors.py \
  --root . --extracted research/outputs/rank_error_bridge_v1/map_extract \
  --results research/outputs/rank_error_bridge_v1/results \
  --output "$review_dir/audit.json"
