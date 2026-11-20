# Reference Influence Audit v1 — preliminary cache qualification

2026-11-09. Scope: read-only metadata and SHA-256 verification; no new image or GT decoding, encoder, training, or RIA scoring.

- The pinned `deep_position_control_v1/cache_inventory.json` lists 587 unique intended entries: 128 reference views, 80 calibration and 379 test queries. On kliang-server every listed file exists and its SHA-256 matches the inventory.
- Each of visa/candle, visa/pcb1, mvtec_ad/capsule and mvtec_ad/carpet has the four reference image identities in `context_mixture_pilot_v1/contract.json`, each with all eight angles 0:45:315, and 20 calibration queries. Test counts are 132, 132, 55 and 60 respectively.
- All four files listed in the original attempt03 `score_seal.json` currently match their recorded hashes.
- Prior `retrieval_evidence_implementation_v1/cpu_validation/official_identity/qualification.json` reports 459 cached Full-K4 score replays with zero native and rendered score error and 587 feature hashes unchanged. This is historical evidence, not a fresh RIA map-parity or source-exclusion test.
- The cached NPZ stores `features`, `grid`, and `input_sha256`; the official keep is reconstructed deterministically by `scripts/crop_fusion/core.py`, not stored as a mask. Fresh per-query geometry, identity, keep and actual map parity, tie handling, and source-exclusion checks remain necessary before technical GO. A matched hash alone does not establish these.

Status: PRELIMINARY_ASSET_CHECK_PASS / RIA_NOT_RUN / TECHNICAL_GO_NOT_ESTABLISHED. No LOO predictions, thresholds, GT evaluation, or scientific conclusion have been produced.
