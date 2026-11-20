#!/usr/bin/env bash
# Explicit allowlist: synthetic tests and saved evidence only; no experiment runners.
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -m pytest -q -p no:cacheprovider \
  tests/test_mvtec_ad_contract.py tests/test_ea_calibration.py tests/test_mvtec_shared_efficiency.py tests/test_probe_transfer.py tests/test_probe_refit.py tests/test_probe_confirmation.py tests/test_probe_direction.py tests/test_probe_calibration.py tests/test_selective_reinspection.py tests/test_reinspection_recovery.py \
  scripts/research/test_extract_rank_error_maps.py
python -m pytest -q -p no:cacheprovider scripts/research/test_analyze_pixel_supported_gate.py scripts/research/test_audit_context_normal.py scripts/research/test_context_normal_core.py scripts/research/test_context_normal_gpu.py scripts/research/test_context_normal_parallel.py scripts/research/test_context_normal_predict.py scripts/research/test_evaluate_context_normal.py scripts/research/test_extract_local_responses.py scripts/research/test_run_context_normal.py scripts/research/test_run_context_normal_export.py
# Isolate the no-Torch boundary suite from optional GPU-test imports.
python -m pytest -q -p no:cacheprovider scripts/research/test_export_context_normal_features.py
python -m pytest -q -p no:cacheprovider tests/test_defect_identifiability.py tests/test_m2ad_metadata.py
python -m pytest -q -p no:cacheprovider tests/test_photometric_contamination.py
python -m pytest -q -p no:cacheprovider tests/test_defect_composition.py
python -m pytest -q -p no:cacheprovider scripts/research/test_report_version_identity.py
python scripts/research/validate_course_review.py
python scripts/research/analyze_rank_errors.py --self-test
python scripts/research/audit_rank_errors.py --self-test
python scripts/research/evaluate_delta_memory.py --selftest
python scripts/research/audit_delta_memory.py --selftest
python scripts/research/audit_delta_metrics.py --selftest
python scripts/research/run_delta_settings.py selftest
python scripts/research/evaluate_delta_settings.py --selftest
python scripts/research/audit_delta_settings.py --selftest
python scripts/research/evaluate_normal_context.py --selftest
python scripts/research/audit_normal_context.py --selftest
python scripts/research/audit_progressive_decision.py --selftest
python scripts/research/analyze_image_failures.py --selftest
python scripts/research/audit_image_failures.py --selftest
python scripts/research/closed_peak_rescue.py selftest
python scripts/research/coupled_normal_simplex.py selftest
python scripts/research/audit_coupled_simplex.py --selftest
python scripts/research/product_attributed_rescue.py --selftest
python scripts/research/audit_product_attribution.py --selftest
python scripts/research/audit_closed_peak_rescue.py --selftest
python scripts/research/validate_two_layer_rescue.py selftest
python scripts/research/audit_two_layer_validation.py --selftest
review_dir=$(mktemp -d)
trap 'rm -f "$review_dir/audit.json"; rmdir "$review_dir"' EXIT
python scripts/research/audit_rank_errors.py \
  --root . --extracted research/outputs/rank_error_bridge_v1/map_extract \
  --results research/outputs/rank_error_bridge_v1/results \
  --output "$review_dir/audit.json"
