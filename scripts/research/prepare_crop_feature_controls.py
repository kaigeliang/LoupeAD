"""CPU-only crop-feature contract, subset plan and exact matcher primitives.

No encoder, torch, image decoder, SSH, training or experiment runner is imported.
The CLI prepares metadata or checks a supplied cache; it never scores real data.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

# Bound CPU BLAS before importing numpy; never configure a GPU backend.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "research/outputs/p3_crop_boundary_v1/evidence/crop6_v1"
SOURCE_PROTOCOL_SHA256 = "8286675a76c49506f572848194ae6cc8f09ed675adef497916631c92eb7532e9"
SOURCE_INVENTORY_SHA256 = "237f3fd6010eb1ea8973cd7d0a2c3a4c5da5386964feb828e272b8bc4651a4c7"
SUBSET_SEED = 20261024
SEEDS = (17, 29, 43)
BUDGETS = (32768, 65536, 131072)
NORM_ATOL = 2e-5
NUMERIC_ATOL = 2e-6


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def normalized_rows(array):
    """Validate, without normalizing, caller-owned float32 embedding rows."""
    require(array.ndim == 2 and min(array.shape) > 0, "empty or non-matrix features")
    require(array.dtype == np.dtype("float32"), "features must be float32")
    for start in range(0, len(array), 4096):
        block = np.asarray(array[start:start + 4096])
        require(np.isfinite(block).all(), "nonfinite embedding")
        norms = np.sqrt(np.square(block.astype(np.float64)).sum(axis=1))
        require(np.all(np.abs(norms - 1) <= NORM_ATOL), "non-unit embedding; do not silently renormalize")


def exact_max_cosine(query, bank, query_chunk=32, bank_chunk=2048):
    """Exhaustive FP32 1-max dot, clamp at zero; chunking bounds workspace.

    This primitive is not a full experiment runner. Callers account for Q*N*D
    work and load/identity checks. No ANN, candidate truncation or normalization.
    """
    normalized_rows(query)
    normalized_rows(bank)
    require(query.shape[1] == bank.shape[1], "feature dimension mismatch")
    require(isinstance(query_chunk, int) and query_chunk > 0, "invalid query chunk")
    require(isinstance(bank_chunk, int) and bank_chunk > 0, "invalid bank chunk")
    result = np.empty(len(query), dtype=np.float32)
    for q0 in range(0, len(query), query_chunk):
        q = query[q0:q0 + query_chunk]
        best = np.full(len(q), -np.inf, dtype=np.float32)
        for b0 in range(0, len(bank), bank_chunk):
            best = np.maximum(best, (q @ bank[b0:b0 + bank_chunk].T).max(axis=1))
        result[q0:q0 + len(q)] = np.maximum(np.float32(0), np.float32(1) - best)
    return result


def nested_indices(reference_ids, per_stratum, subset_seed=SUBSET_SEED,
                   angles=tuple(range(0, 360, 45)), crops=4, side=32):
    """Flatten order ref -> angle -> crop -> row -> col, distinct token IDs.

    SHA256 priority excludes H/L, query arm and budget. Different budgets take
    the same per-stratum prefix; floating-point duplicate vectors are retained.
    """
    require(len(reference_ids) > 0 and len(reference_ids) == len(set(reference_ids)), "duplicate/empty references")
    require(0 < per_stratum <= side * side and crops > 0, "invalid stratum budget")
    require(len(angles) > 0 and len(angles) == len(set(angles)), "invalid angles")
    selected = []
    ordinal = 0
    for image_id in reference_ids:
        for angle in angles:
            for crop in range(crops):
                def priority(token):
                    key = [subset_seed, image_id, angle, crop, token // side, token % side]
                    return hashlib.sha256(json.dumps(key, separators=(",", ":"), ensure_ascii=False).encode()).digest(), token
                order = sorted(range(side * side), key=priority)
                selected.extend(ordinal * side * side + token for token in order[:per_stratum])
                ordinal += 1
    return np.asarray(selected, dtype="<i8")


def source_contract():
    manifest = read(SOURCE / "resources/manifest.json")
    protocol = read(SOURCE / "protocol.json")
    inventory = read(SOURCE / "resources/source_inventory.json")
    binding = {name: sha(SOURCE / name) for name in
               ("run.py", "pilot_core.py", "geometry.py", "protocol.json",
                "resources/manifest.json", "resources/source_inventory.json")}
    require(binding["protocol.json"] == SOURCE_PROTOCOL_SHA256, "frozen protocol changed")
    require(binding["resources/source_inventory.json"] == SOURCE_INVENTORY_SHA256, "frozen source inventory changed")
    require(binding["resources/manifest.json"] == protocol["input_files"]["assets/manifest.json"], "frozen cohort manifest changed")
    require(inventory["weight_sha256"] == protocol["input_files"]["assets/weights/dinov2_vits14_pretrain.pth"], "weight provenance mismatch")
    require(all(binding[name] == digest for name, digest in protocol["source_sha256"].items()), "frozen producer source changed")
    expected = {}
    groups = {}
    for cls in manifest["class_order"]:
        spec = manifest["classes"][cls]
        require(len(spec["normal_fit"]) == len(spec["normal_threshold"]) == 50, "normal role budget changed")
        groups[cls] = {name: spec[name] for name in ("references", "normal_fit", "normal_threshold")}
        queries = set(spec["normal_fit"] + spec["normal_threshold"])
        require(len(queries) == 100, "normal roles overlap or budget changed")
        references = set()
        for seed in SEEDS:
            ids = spec["references"][str(seed)]
            require(len(ids) == len(set(ids)) == 4 and not set(ids) & queries, "invalid reference roles")
            references.update(ids)
        for role in ("reference", "normal_fit", "normal_threshold"):
            for image_id in sorted(references) if role == "reference" else spec[role]:
                require(image_id not in expected, "duplicate role/image")
                expected[image_id] = {"class_name": cls, "role": role, "condition": "clean",
                                      "source_image_file_sha256": protocol["input_files"]["assets/rgb/" + image_id]}
    require(len({entry["source_image_file_sha256"] for entry in expected.values()}) == len(expected), "same source-file content under different image identities")
    return binding, groups, expected, inventory["weight_sha256"]


def make_plan():
    binding, groups, expected, weight = source_contract()
    subset_hashes = {}
    for cls, spec in groups.items():
        for seed in SEEDS:
            subset_hashes[f"{cls}/s{seed}"] = {
                str(n): hashlib.sha256(nested_indices(spec["references"][str(seed)], n // 128).tobytes()).hexdigest()
                for n in BUDGETS}
    queries = sum(v["role"] != "reference" for v in expected.values())
    references = len(expected) - queries
    return {
        "version": "crop-feature-controls-v1", "status": "PREPARATION_ONLY_REAL_EXPERIMENT_NOT_RUN",
        "authorization": "Cache discovery and CPU preparation only; no GPU launch, queue, encoder or real scoring in this CLI.",
        "source_binding_sha256": binding, "weight_sha256": weight,
        "scope": {"classes": list(groups), "reference_seeds": list(SEEDS), "K": 4,
                  "conditions": ["clean"], "query_roles": ["normal_fit", "normal_threshold"],
                  "unique_query_images": queries, "unique_reference_images": references,
                  "development_only": True, "test_images_or_GT_opened": False,
                  "source_group_independence": "UNKNOWN; exact source-file duplicate check does not certify decoded-pixel/near-duplicate/capture-group independence",
                  "normal_threshold_not_used_to_choose_arms": True},
        "groups": groups,
        "expected_images": expected,
        "arms": [{"id": f"Q{q}_B{b}_N{n}", "query_branch": q, "bank_branch": b,
                  "bank_distinct_token_count": n, "tokens_per_ref_angle_crop": n // 128}
                 for n in BUDGETS for q in ("H", "L") for b in ("H", "L")],
        "subset": {"seed": SUBSET_SEED, "replicate_count": 1,
                   "algorithm": "SHA256([seed,image_id,angle,crop,row,col]) ascending bytes, token index breaks ties; prefix within each stratum",
                   "strata_per_bank": 128, "selection_uses_feature_values": False,
                   "same_ordered_token_ids_across_H_L": True,
                   "distinct_means": "token identity; do not deduplicate equal vectors",
                   "index_array_sha256_little_endian_int64": subset_hashes},
        "null_controls": ["same-bank row permutation", "four copies of N32768 bank vs its original N32768 bank"],
        "matcher": {"formula": "max(0, 1-max_j dot(q,b_j))", "features": "already L2-normalized float32; never silently normalize",
                    "exhaustive": True, "spatial_restriction": None, "dimension": 384,
                    "query_chunk": 32, "bank_chunk": 2048, "norm_abs_tolerance": NORM_ATOL,
                    "synthetic_score_abs_tolerance": NUMERIC_ATOL,
                    "real_historical_parity_tolerance": "UNSET_PENDING_NORMAL_CPU_PARITY; do not reuse a synthetic tolerance as proof of old GPU parity"},
        "contrasts": {"capacity": "Within each Q/B branch pair, N65536-N32768 and N131072-N32768; fixed queries and nested same-parent bank.",
                      "query_simple_effects": ["HH-LH", "HL-LL"],
                      "bank_simple_effects": ["HH-HL", "LH-LL"],
                      "interaction": "HH-HL-LH+LL at each N; paired per image and reference seed",
                      "meaning": "interventions on resampling pipelines and selected token candidates; not pure frequency/context or causal attribution of all W-to-crop gains"},
        "readout": {"primary": "Unfused crop maps only; historical stitch and shared per-image whole keep before sigma4.",
                    "calibration_key": ["class_name", "reference_seed", "arm_id"],
                    "shared_ids": "Identical fit50 and threshold50 IDs across arms; fit parameters and thresholds are separate for every calibration key.",
                    "scalar": "top floor(448*448/100)=2007 and max; each arm's fit50 median/IQR; max of two z scores",
                    "iqr_stop": "IQR <= 1e-6*max(1,absmax) fails; no changed epsilon",
                    "threshold": "Each arm and seed: clean threshold50 ascending rank49, strict >; no condition-specific refit.",
                    "mask": "Exact clean keep array and input identity required; stress masks not inferred from old maps.",
                    "not_implemented_here": ["stitch/readout runner", "real scalar fitting or calibration", "evaluation", "fusion controls"]},
        "interpretation": {"raw_distance_monotonicity": "Increasing a nested bank cannot increase a fixed query distance beyond numerical tolerance.",
                           "calibrated_metrics": "No monotonic guarantee after arm-specific fitting/calibration; normal threshold in-sample alarms are not a generalization FPR estimate.",
                           "inference": "Normal-only preparation supports no recall/AUROC or anomaly localization claim. Future development evaluation needs a separately sealed input and outcome protocol.",
                           "uncertainty": "Original source/image is paired unit; keep reference seeds and conditions together. One subset seed is one selection, not a distribution over selections.",
                           "equivalence_margin": None, "equivalence_claim_allowed": False,
                           "system_go_no_go": "NOT_APPLICABLE; this is a mechanism preparation, not a new detector candidate."},
        "cost": {"query_tokens_per_image": 4096, "dimension": 384,
                 "bank_bytes_float32_per_arm": {str(n): n * 384 * 4 for n in BUDGETS},
                 "dot_product_multiply_accumulates_per_image_seed_12arms": 4096 * 384 * sum(BUDGETS) * 4,
                 "clean_full_matrix_multiply_accumulates": queries * 3 * 4096 * 384 * sum(BUDGETS) * 4,
                 "minimal_uncompressed_H_L_float32_payload_bytes": queries * 2 * 4096 * 384 * 4 + references * 2 * 8 * 4096 * 384 * 4,
                 "excludes": "NPY headers, keeps, provenance, maps, W, temporary matrices and filesystem overhead; MAC count is not measured time or FLOPs.",
                 "resource_budget": "UNSET; no full real CPU matrix automatically runs even if features are found."},
        "bundle_contract": {"schema": "crop-feature-bundle-v1", "source_binding_sha256": binding,
                            "weight_sha256": weight, "images": [],
                            "image_entry": {"image_id": "one expected_images key", "role": "exact frozen role", "class_name": "exact class", "condition": "clean",
                                            "source_image_file_sha256": "exact frozen source image file-byte hash; not decoded pixels or encoder-view hash", "native_wh": ["width", "height"],
                                            "H": {"path": "relative uncompressed .npy", "sha256": "file sha256"},
                                            "L": {"path": "relative uncompressed .npy", "sha256": "file sha256"},
                                            "keep": {"path": "query only: relative .npy", "sha256": "file sha256"}},
                            "shapes": {"query_H_L": [4, 32, 32, 384], "reference_H_L": [8, 4, 32, 32, 384], "query_keep": [32, 32]},
                            "layout": "C order; reference angles0:45:315, crops TL/TR/BL/BR, token row then col; query no rotation",
                            "encoding_provenance": "REQUIRED separately: recovered-original hashes/attestation, or new export receipt binding code, preprocessing, image transforms, weights, versions and all payloads. Pair H/L by original source image file hash and crop/rotation/token geometry; encoder-view hashes may differ by design and must be recorded separately. Self-reported metadata cannot prove old cache origin."},
        "lineage_gate": {"status": "UNVERIFIED_NOT_SATISFIED_BY_ARRAY_PREFLIGHT",
                         "required_fields": ["origin_kind", "export_or_recovery_receipt_sha256", "encoder_source_sha256",
                                             "runtime_versions", "preprocessing_recipe_sha256_by_branch",
                                             "view_hash_manifest_sha256_by_branch", "token_geometry_manifest_sha256",
                                             "keep_provenance_receipt_sha256", "file_and_payload_hash_manifest_sha256"],
                         "origin_kind_allowed": ["recovered_original", "separately_authorized_new_encoding"],
                         "historical_recovery_rule": "Verify against independent frozen per-reference/bank hashes where present; query attestation absence remains explicit, not guessed from filename or shape.",
                         "new_encoding_rule": "A new receipt with separately authorized frozen producer identifies a new encoding run, not recovered original bytes."},
        "contingent_feature_export": {
            "status": "SPECIFICATION_ONLY_NO_ENCODER_IMPLEMENTED_OR_AUTHORIZED",
            "scope": "Only expected_images: 600 clean normal queries and 71 unique clean reference images; no anomaly/test/stress expansion.",
            "H_L_reference_views": references * 8 * 4 * 2,
            "H_L_query_views": queries * 4 * 2,
            "total_encoder_view_images_if_no_reusable_H_L": references * 8 * 4 * 2 + queries * 4 * 2,
            "whole_encoder": "Not in this minimal export; recover and authenticate exact historical clean keeps first. Missing keeps block map/readout preparation.",
            "persist": "Per-image uncompressed float32 normalized H/L NPY arrays, shape/order as bundle_contract; query keep; each branch encoder-view hashes, transform/coordinate provenance, source-file hashes, file and payload hashes.",
            "historical_reference_parity": "Compare per-reference normalized payloads and pooled per-seed bank hashes with the frozen crop6 receipts where available; differing bytes require documented numerical parity, never relabel as original cache.",
            "execution_dependencies": ["Separate encoder authorization", "Reviewed exporter and frozen source/runtime", "Resource and disk budget", "Normal-only parity and failure/cleanup protocol"]},
        "remaining_gates": ["Locate and authenticate complete paired H/L query/reference features.",
                            "Verify exact clean keep and native dimensions, code/weights/preprocessing/token order and historical feature/bank hashes where available.",
                            "Historical normal-score parity requires a bounded explicit runner and frozen numerical tolerances.",
                            "A real run needs input seal, resource/time budget and complete implementation; encoder work requires separate authorization."]}


def safe_file(root, relative):
    candidate = Path(relative)
    require(not candidate.is_absolute(), "absolute asset path")
    root = Path(root).resolve()
    result = (root / candidate).resolve()
    require(result.is_relative_to(root), "asset path escapes bundle root")
    require(result.is_file() and result.suffix == ".npy", "missing or non-NPY asset")
    return result


def check_array(root, descriptor, shape, keep=False, verify_values=False, bytes_left=0):
    path = safe_file(root, descriptor["path"])
    digest = descriptor["sha256"]
    require(isinstance(digest, str) and len(digest) == 64 and all(c in "0123456789abcdef" for c in digest), "invalid declared SHA256")
    array = np.load(path, mmap_mode="r", allow_pickle=False, max_header_size=16384)
    require(tuple(array.shape) == tuple(shape), "wrong feature/keep shape")
    require(array.flags.c_contiguous, "unexpected token memory layout")
    if keep:
        require(array.dtype in (np.dtype("bool"), np.dtype("uint8")), "keep must be bool or uint8")
    else:
        require(array.dtype == np.dtype("float32"), "features must be float32")
    report = {"path": descriptor["path"], "shape": list(array.shape), "dtype": str(array.dtype),
              "file_bytes": path.stat().st_size, "status": "HEADER_ONLY_CONTENT_UNVERIFIED"}
    spent = 0
    if verify_values and path.stat().st_size <= bytes_left:
        require(sha(path) == digest, "asset hash mismatch")
        if keep:
            require(np.isin(array, (0, 1)).all(), "nonbinary keep")
        else:
            normalized_rows(array.reshape(-1, shape[-1]))
        spent = path.stat().st_size
        report["status"] = "HASH_AND_VALUES_PASS"
    elif verify_values:
        report["status"] = "CONTENT_NOT_CHECKED_BYTE_BUDGET"
    return report, spent


def preflight(bundle_path, verify_values=False, max_bytes=256 * 1024**2):
    bundle_path = Path(bundle_path)
    bundle = read(bundle_path)
    binding, _, expected, weight = source_contract()
    require(bundle["schema"] == "crop-feature-bundle-v1", "bundle schema mismatch")
    require(bundle["source_binding_sha256"] == binding, "source binding mismatch")
    require(bundle["weight_sha256"] == weight, "weight identity mismatch")
    require(isinstance(max_bytes, int) and max_bytes >= 0, "invalid byte budget")
    seen, checks, failures = set(), [], []
    remaining = max_bytes
    for entry in bundle["images"]:
        image_id = entry["image_id"]
        require(image_id in expected and image_id not in seen, "unexpected or duplicate image")
        seen.add(image_id)
        require(all(entry.get(k) == v for k, v in expected[image_id].items()), "role/RGB/condition identity mismatch")
        wh = entry["native_wh"]
        require(len(wh) == 2 and all(type(v) is int and v > 0 for v in wh), "invalid native dimensions")
        ref = entry["role"] == "reference"
        shape = [8, 4, 32, 32, 384] if ref else [4, 32, 32, 384]
        for branch in (("H", "L") if ref else ("H", "L", "keep")):
            try:
                result, spent = check_array(bundle_path.parent, entry[branch], [32, 32] if branch == "keep" else shape,
                                            keep=branch == "keep", verify_values=verify_values, bytes_left=remaining)
                remaining -= spent
                checks.append({"image_id": image_id, "branch": branch, **result})
            except (ValueError, OSError, KeyError, TypeError) as exc:
                failures.append({"image_id": image_id, "branch": branch, "error": str(exc)})
    missing = sorted(set(expected) - seen)
    query_count = sum(v["role"] != "reference" for v in expected.values())
    complete = not missing and not failures and len(checks) == 2 * len(expected) + query_count
    values_pass = complete and all(x["status"] == "HASH_AND_VALUES_PASS" for x in checks)
    return {"status": "ARRAY_CONTRACT_PASS_LINEAGE_PENDING" if values_pass else "NOT_READY",
            "bundle_sha256": sha(bundle_path), "source_binding_sha256": binding,
            "expected_images": len(expected), "present_images": len(seen), "missing_images": missing,
            "array_checks": checks, "failures": failures, "value_byte_budget": max_bytes,
            "value_file_bytes_checked": max_bytes - remaining,
            "scope": "Only schema, identity declarations, local files and optional bounded hashes/numerical values. No inference or real matching.",
            "unverified": ["Declared native dimensions and token/transform ordering need independent provenance.",
                           "File hash consistency does not establish original-cache lineage or authorize execution.",
                           "Historical feature/bank hash and normal parity remain separate gates."],
            "real_experiment_ready": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("--output", type=Path, required=True)
    check = sub.add_parser("preflight")
    check.add_argument("--bundle", type=Path, required=True)
    check.add_argument("--output", type=Path, required=True)
    check.add_argument("--verify-values", action="store_true")
    check.add_argument("--max-bytes", type=int, default=256 * 1024**2)
    args = parser.parse_args()
    require(not args.output.exists(), "refuse to overwrite output")
    result = make_plan() if args.command == "plan" else preflight(args.bundle, args.verify_values, args.max_bytes)
    result["preparation_script_sha256"] = sha(__file__)
    save_new(args.output, result)
    print(json.dumps({"output": str(args.output), "sha256": sha(args.output), "status": result["status"]}))
    if args.command == "preflight" and result["status"] == "NOT_READY":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
