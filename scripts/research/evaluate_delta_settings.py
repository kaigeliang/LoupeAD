#!/usr/bin/env python3
"""Evaluate nine sealed Delta settings using the frozen BNM metric primitives.

The candidate is delta_balanced_late (index 6), NOT the last arm. Five primary
contrasts use 99% Bonferroni intervals; five factorial contrasts are descriptive.
Late image scores are intentionally independent of their pixel-map readout. This entry point binds its own source and the
unchanged evaluate_bnm.py; predictions are sealed before any GT mask decode.
No encoder is imported. Query-normal pixel thresholds are diagnostic only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

ARMS = ["official", "independent_mean", "delta_mean_v1", "delta_late_v1", "delta_unit_map",
        "delta_balanced_map", "delta_balanced_late", "shuffled_balanced_late", "independent_balanced_late"]
CANDIDATE = "delta_balanced_late"
CONTROLS = ["official", "independent_mean", "delta_mean_v1", "shuffled_balanced_late", "independent_balanced_late"]
DESCRIPTIVE_PAIRS = [("delta_balanced_map", "delta_mean_v1"), ("delta_late_v1", "delta_mean_v1"),
                     ("delta_balanced_late", "delta_balanced_map"), ("delta_balanced_late", "delta_late_v1"),
                     ("delta_unit_map", "delta_mean_v1")]
NUMERIC_FLAG_THRESHOLD = .001
BOOTSTRAP_REPEATS = 2000
BOOTSTRAP_SEED = 20261102
BASE_EVALUATOR_SHA256 = "da4cc7b5a801dde851fe8c05cee378f83d03df226b03b7b55e95fd29f8c5026d"
BASE_PATH = Path(__file__).resolve().with_name("evaluate_bnm.py")


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _load_base():
    # Check the dependency before executing its module body, including in tests.
    if sha256(BASE_PATH) != BASE_EVALUATOR_SHA256:
        raise ValueError("Frozen BNM evaluator dependency changed")
    spec = importlib.util.spec_from_file_location("_delta_frozen_bnm_evaluator", BASE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = _load_base()
PIXEL_BINS, PIXEL_ALPHA = base.PIXEL_BINS, base.PIXEL_ALPHA
json_write = base.json_write
exact_metrics = base.exact_metrics
histogram_metrics = base.histogram_metrics
score_histogram = base.score_histogram
render_map = base.render_map
tail_sample = base.tail_sample
oracle_threshold = base.oracle_threshold
load_mask = base.load_mask
component_descriptors = base.component_descriptors
region_observations = base.region_observations


def verify_parent_bindings(run_root, protocol, seal):
    """Bind copied cache metadata to the immutable original BNM run."""
    source_root = Path(protocol["source_run"]).resolve()
    if source_root == Path(run_root).resolve():
        raise ValueError("Settings run must be separate from its parent BNM run")
    expected = protocol["parent_hashes"]
    required = {"protocol.json", "cohort.json", "feature_manifest.json", "bank_manifest.json",
                "prediction_seal.json", "parity.json", "execution.json", "predictions/manifest.json"}
    if not isinstance(expected, dict) or not required.issubset(expected) or seal.get("parent_hashes") != expected:
        raise ValueError("Incomplete or inconsistent parent hash binding")
    verified = {}
    for relative, declared_hash in expected.items():
        path = (source_root / relative).resolve()
        if Path(relative).is_absolute() or not path.is_relative_to(source_root):
            raise ValueError("Parent binding path escaped source run")
        if sha256(path) != declared_hash:
            raise ValueError("Parent source hash mismatch: " + relative)
        verified[relative] = declared_hash
    for name in ("cohort.json", "feature_manifest.json", "bank_manifest.json"):
        if sha256(Path(run_root) / name) != expected[name]:
            raise ValueError("Parent metadata copy changed: " + name)
    return str(source_root), verified


def verify_delta_bindings(run_root, protocol, seal):
    delta_root = Path(protocol["delta_run"]).resolve()
    if delta_root in (Path(run_root).resolve(), Path(protocol["source_run"]).resolve()):
        raise ValueError("Settings, Delta and BNM runs must be distinct")
    expected = protocol["delta_parent_hashes"]
    required = {"protocol.json", "prediction_seal.json", "predictions/manifest.json"}
    if not isinstance(expected, dict) or not required.issubset(expected) or seal.get("delta_parent_hashes") != expected:
        raise ValueError("Incomplete or inconsistent Delta parent hash binding")
    for relative, declared_hash in expected.items():
        path = (delta_root / relative).resolve()
        if Path(relative).is_absolute() or not path.is_relative_to(delta_root) or sha256(path) != declared_hash:
            raise ValueError("Delta parent source hash/path mismatch: " + relative)
    old_seal = json.loads((delta_root / "prediction_seal.json").read_text())
    if (old_seal.get("protocol_sha256") != expected["protocol.json"]
            or old_seal.get("manifest_sha256") != expected["predictions/manifest.json"]
            or old_seal.get("gt_masks_decoded") != 0):
        raise ValueError("Delta parent seal does not bind its protocol/manifest")
    return str(delta_root), expected


def verify_fit(run_root, protocol, seal, protocol_hash):
    """Check sealed reference-only fitting metadata without reading any features."""
    root = Path(run_root)
    if sha256(root / "fit.json") != seal.get("fit_sha256") or sha256(root / "fit_seal.json") != seal.get("fit_seal_sha256"):
        raise ValueError("Reference fit/seal SHA mismatch")
    fit_seal = json.loads((root / "fit_seal.json").read_text())
    expected = {"protocol_sha256": protocol_hash, "fit_sha256": seal["fit_sha256"],
                "parent_hashes": protocol["parent_hashes"], "delta_parent_hashes": protocol["delta_parent_hashes"],
                "gt_masks_decoded": 0, "prediction_arrays_read_before_fit_seal": 0}
    if any(fit_seal.get(k) != value for k, value in expected.items()):
        raise ValueError("Reference fit-before-query seal contract failure")
    fit = json.loads((root / "fit.json").read_text())
    if (fit.get("schema") != "delta-settings-reference-moments-v1"
            or fit.get("scope") != "strict_K_reference_only_original_0deg"
            or fit.get("classes") != protocol["classes"] or fit.get("seeds") != protocol["seeds"] or fit.get("shots") != 4):
        raise ValueError("Reference-only fit scope failure")
    banks = json.loads((root / "bank_manifest.json").read_text())
    bank_lookup = {(b["class_name"], b["seed"]): b for b in banks}
    groups = fit["groups"]
    seen = set()
    for group in groups:
        key = (group["class_name"], group["seed"])
        if key in seen or key not in bank_lookup:
            raise ValueError("Duplicate or unexpected reference-fit group")
        seen.add(key)
        blocks = [block for block in bank_lookup[key]["blocks"] if block["angle"] == 0]
        refs = [block["image"] for block in blocks]
        if len(refs) != 4 or len(set(refs)) != 4 or group["reference_ids"] != refs:
            raise ValueError("Reference-fit identities differ from K4 original-view bank")
        sources = group["sources"]
        if len(sources) != 4 or [source["id"] for source in sources] != refs:
            raise ValueError("Reference-fit source count/order changed")
        for source, block in zip(sources, blocks):
            if source["feature_file"] != block["feature_file"] or source["keep_count"] <= 0:
                raise ValueError("Reference-fit feature/keep identity mismatch")
        variances = group["variances"]
        for branch in ("deep", "mid", "delta", "shuffled_delta"):
            second = []
            for source in sources:
                moment = source["moments"][branch]
                value = float(moment["mean_squared_norm"])
                mean_norm = float(moment["mean_norm_squared"])
                within = float(moment["within_source_variance"])
                digest = moment["mean_vector_sha256"]
                if (not all(np.isfinite(v) for v in (value, mean_norm, within)) or value < 0 or mean_norm < 0
                        or not isinstance(digest, str) or len(digest) != 64
                        or not np.isclose(value - mean_norm, within, rtol=1e-12, atol=1e-12)):
                    raise ValueError("Invalid compact reference source moments")
                second.append(value)
            moment = group["moments"][branch]
            mean_second, global_mean_norm = float(moment["mean_squared_norm"]), float(moment["global_mean_norm_squared"])
            computed = mean_second - global_mean_norm
            saved = float(variances[branch])
            if (not all(np.isfinite(v) for v in (mean_second, global_mean_norm, saved)) or global_mean_norm < 0
                    or saved <= protocol["variance_floor"]
                    or not np.isclose(mean_second, np.mean(second), rtol=1e-12, atol=1e-12)
                    or not np.isclose(computed, saved, rtol=1e-12, atol=1e-12)
                    or not np.isclose(float(moment["variance"]), saved, rtol=1e-12, atol=1e-12)):
                raise ValueError("Reference image-equal variance mismatch")
        scales = group["scales"]
        expected_scales = {"delta": 4 * variances["deep"] / variances["delta"],
                           "shuffled_delta": 4 * variances["deep"] / variances["shuffled_delta"],
                           "mid": variances["deep"] / variances["mid"]}
        for branch, value in expected_scales.items():
            saved = float(scales[branch])
            if not np.isfinite(saved) or saved <= 0 or not np.isclose(saved, value, rtol=1e-12, atol=1e-12):
                raise ValueError("Reference-only scale formula mismatch")
    if seen != {(cls, seed) for cls in protocol["classes"] for seed in protocol["seeds"]}:
        raise ValueError("Incomplete reference-fit groups")
    return {"fit_sha256": seal["fit_sha256"], "fit_seal_sha256": seal["fit_seal_sha256"],
            "scope": fit["scope"], "reference_groups": len(groups), "moment_formula_verified": True,
            "feature_moments_independently_recomputed": False}


def verify_prediction_audit(run_root, protocol, protocol_hash, seal_path):
    """Require the independent prediction audit before any GT bytes are read."""
    root = Path(run_root)
    path = root / "audit_predictions/receipt.json"
    audit = json.loads(path.read_text())
    expected = {"status": "PASS_PREDICTIONS", "protocol_sha256": protocol_hash,
                "manifest_sha256": sha256(root / "predictions/manifest.json"),
                "prediction_seal_sha256": sha256(seal_path), "fit_sha256": sha256(root / "fit.json"),
                "fit_seal_sha256": sha256(root / "fit_seal.json"),
                "auditor_sha256": protocol["auditor_sha256"], "gt_masks_decoded": 0}
    if any(audit.get(key) != value for key, value in expected.items()):
        raise ValueError("Independent prediction audit is missing, failed, or bound to other inputs")
    source = Path(__file__).resolve().with_name("audit_delta_settings.py")
    if sha256(source) != protocol["auditor_sha256"]:
        raise ValueError("Independent prediction auditor source changed")
    return {"path": str(path.resolve()), "sha256": sha256(path), "source_path": str(source),
            "source_sha256": protocol["auditor_sha256"], "status": audit["status"]}


def verify_inputs(run_root, protocol_path, seal_path=None):
    run_root, protocol_path = Path(run_root).resolve(), Path(protocol_path).resolve()
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != "FROZEN" or protocol.get("evaluator_sha256") != sha256(__file__):
        raise ValueError("Delta evaluator source is not bound to a FROZEN protocol")
    if protocol.get("base_evaluator_sha256") != BASE_EVALUATOR_SHA256 or sha256(BASE_PATH) != BASE_EVALUATOR_SHA256:
        raise ValueError("Frozen base evaluator is not bound to protocol")
    if (protocol.get("arms") != ARMS or protocol.get("primary_candidate") != CANDIDATE
            or protocol.get("primary_controls") != CONTROLS
            or protocol.get("seeds") != [0, 1, 2]
            or protocol.get("classes") != ["capsules", "cashew"]
            or protocol.get("bootstrap_repeats") != BOOTSTRAP_REPEATS
            or protocol.get("bootstrap_seed") != BOOTSTRAP_SEED
            or protocol.get("numeric_flag_threshold") != NUMERIC_FLAG_THRESHOLD
            or protocol.get("variance_floor") != 1e-12
            or protocol.get("descriptive_contrasts") != [list(x) for x in DESCRIPTIVE_PAIRS]):
        raise ValueError("Protocol differs from the fixed Delta settings evaluation")
    pred_root, manifest_path = run_root / "predictions", run_root / "predictions/manifest.json"
    if seal_path is None:
        found = [p for p in (pred_root / "prediction_seal.json", run_root / "prediction_seal.json") if p.exists()]
        if len(found) != 1:
            raise ValueError("Expected exactly one prediction seal")
        seal_path = found[0]
    seal_path = Path(seal_path).resolve()
    seal = json.loads(seal_path.read_text())
    if sha256(manifest_path) != seal["manifest_sha256"] or sha256(protocol_path) != seal["protocol_sha256"]:
        raise ValueError("Prediction manifest/protocol seal mismatch")
    if seal.get("gt_masks_decoded") != 0:
        raise ValueError("Producer GT-before-seal declaration missing or nonzero")
    source_root, parent_hashes = verify_parent_bindings(run_root, protocol, seal)
    delta_root, delta_hashes = verify_delta_bindings(run_root, protocol, seal)
    companions = {}
    for key, name in (("cohort_sha256", "cohort.json"), ("feature_manifest_sha256", "feature_manifest.json"),
                      ("bank_manifest_sha256", "bank_manifest.json"), ("parity_sha256", "parity.json"),
                      ("fit_sha256", "fit.json"), ("fit_seal_sha256", "fit_seal.json")):
        actual = sha256(run_root / name)
        if actual != seal.get(key):
            raise ValueError("Missing or incorrect sealed companion: " + name)
        companions[name] = actual
    fit_binding = verify_fit(run_root, protocol, seal, sha256(protocol_path))
    audit_binding = verify_prediction_audit(run_root, protocol, sha256(protocol_path), seal_path)
    cohort = json.loads((run_root / "cohort.json").read_text())
    source_rows = cohort["samples"]
    sources = {row["id"]: row for row in source_rows}
    if len(sources) != 168 or len(source_rows) != 168:
        raise ValueError("Expected 168 unique cohort sources")
    # The original cohort's own protocol_sha256 remains historical provenance.
    # The new seal binds its immutable bytes; no rewriting that field is needed.
    rows = json.loads(manifest_path.read_text())
    if not isinstance(rows, list) or len(rows) != 504:
        raise ValueError("Expected 504 prediction records")
    keys, prediction_files, groups = set(), set(), {}
    for row in rows:
        key = (row["class_name"], row["seed"], row["role"], row["id"])
        if key in keys or row["role"] not in ("cal", "query") or type(row["label"]) is not int or row["label"] not in (0, 1):
            raise ValueError("Duplicate or invalid prediction identity")
        keys.add(key)
        if row["class_name"] not in protocol["classes"] or type(row["seed"]) is not int or row["seed"] not in protocol["seeds"]:
            raise ValueError("Unexpected class/reference seed")
        source = sources.get(row["id"])
        if source is None or any(row.get(k) != source.get(k) for k in ("class_name", "role", "image", "label", "mask", "mask_sha256")):
            raise ValueError("Prediction identity differs from sealed cohort: " + row["id"])
        if row["role"] == "cal" and row["label"] != 0:
            raise ValueError("Abnormal source in demo calibration")
        file_path = (pred_root / row["file"]).resolve()
        if not file_path.is_relative_to(pred_root.resolve()) or file_path in prediction_files:
            raise ValueError("Prediction path escape or duplicate prediction file")
        prediction_files.add(file_path)
        if sha256(file_path) != row["sha256"]:
            raise ValueError("Prediction SHA mismatch: " + row["file"])
        row["_cohort_native_hw"] = source["native_hw"]
        groups.setdefault((row["class_name"], row["seed"], row["role"]), []).append(row)
    for cls in protocol["classes"]:
        role_ids = {}
        for role in ("cal", "query"):
            identities = []
            for seed in protocol["seeds"]:
                group = groups.get((cls, seed, role), [])
                counts = [sum(r["label"] == lab for r in group) for lab in (0, 1)]
                if counts != ([20, 0] if role == "cal" else [32, 32]):
                    raise ValueError(f"Incorrect cohort counts: {cls}/{seed}/{role}: {counts}")
                if len({r["image"] for r in group}) != len(group):
                    raise ValueError("Repeated image in source group")
                identities.append({r["id"] for r in group})
            if identities[0] != identities[1] or identities[0] != identities[2]:
                raise ValueError("Reference seeds do not share source identities")
            role_ids[role] = identities[0]
        if role_ids["cal"] & role_ids["query"]:
            raise ValueError("Calibration/query overlap")
        cal_paths = {r["image"] for r in rows if r["class_name"] == cls and r["role"] == "cal"}
        query_paths = {r["image"] for r in rows if r["class_name"] == cls and r["role"] == "query"}
        if cal_paths & query_paths:
            raise ValueError("Calibration/query path overlap")
    # No mask bytes, and certainly no decoded GT, are needed before this point.
    verified_masks = {}
    for row in rows:
        if row["label"]:
            if not row.get("mask") or not row.get("mask_sha256"):
                raise ValueError("Abnormal mask not bound to sealed prediction")
            path = base._resolve(Path(protocol["data_root"]), row["mask"])
            if str(path) not in verified_masks:
                verified_masks[str(path)] = sha256(path)
            if verified_masks[str(path)] != row["mask_sha256"]:
                raise ValueError("Mask SHA mismatch before decoding: " + row["id"])
    return protocol, rows, {
        "seal_path": str(seal_path), "seal_sha256": sha256(seal_path),
        "protocol_sha256": sha256(protocol_path), "manifest_sha256": sha256(manifest_path),
        "npz_files_verified": len(rows), "sealed_companions_verified": companions,
        "mask_hashes_verified_before_gt_decode": verified_masks,
        "evaluator_sha256": sha256(__file__), "base_evaluator_sha256": BASE_EVALUATOR_SHA256,
        "primary_candidate": CANDIDATE, "primary_controls": CONTROLS,
        "cohort_identity_match": "all 168 sources, all three reference seeds",
        "parent_source_run": source_root, "parent_hashes_verified": parent_hashes,
        "delta_source_run": delta_root, "delta_parent_hashes_verified": delta_hashes, "reference_fit_verified": fit_binding,
        "prediction_audit_verified_before_gt": audit_binding,
    }


def load_prediction(row, pred_root):
    # The frozen BNM loader is five-arm-specific; do not change its globals.
    with np.load(Path(pred_root) / row["file"], allow_pickle=False) as saved:
        grids = np.asarray(saved["grid_scores"], dtype=np.float64)
        scores = np.asarray(saved["image_scores"], dtype=np.float64)
        native_raw, grid_raw = np.asarray(saved["native_hw"]), np.asarray(saved["grid_hw"])
        keep = np.asarray(saved["keep"])
    if (native_raw.shape != (2,) or grid_raw.shape != (2,)
            or not np.issubdtype(native_raw.dtype, np.integer) or not np.issubdtype(grid_raw.dtype, np.integer)):
        raise ValueError("Prediction geometry shape/dtype contract failure")
    hw, grid_hw = tuple(map(int, native_raw)), tuple(map(int, grid_raw))
    if min(hw) <= 0 or min(grid_hw) <= 0 or grids.shape != (len(ARMS), *grid_hw) or scores.shape != (len(ARMS),):
        raise ValueError("Prediction shape contract failure")
    if keep.dtype != np.bool_ or keep.shape != (int(np.prod(grid_hw)),) or not keep.any():
        raise ValueError("Prediction keep shape/dtype contract failure")
    if not np.all(np.isfinite(grids)) or not np.all(np.isfinite(scores)):
        raise ValueError("Invalid prediction values")
    if grids.min() < 0 or grids.max() > 2 or scores.min() < 0 or scores.max() > 2:
        raise ValueError("Prediction values outside frozen [0,2]")
    if hw != tuple(row["_cohort_native_hw"]):
        raise ValueError("Prediction native geometry differs from sealed cohort")
    if np.any(grids.reshape(len(ARMS), -1)[:, ~keep] != 0):
        raise ValueError("Nonzero grid outside shared keep")
    if not np.array_equal(grids[3], grids[2]) or not np.array_equal(grids[6], grids[5]):
        raise ValueError("Declared repeated pixel maps differ")
    # Late arms 3/6/7/8 are scored before map fusion. No top1(map) assumption.
    return grids, scores, hw


def image_bootstrap(per_image, classes, seeds):
    """Exact AUROC pair wins; class/label source bootstrap pairs all seeds/arms."""
    lookup = {(r["class_name"], r["seed"], r["id"], r["arm"]): r for r in per_image}
    if len(lookup) != len(per_image):
        raise ValueError("Duplicate bootstrap source/seed/arm record")
    by_class = {}
    for cls in classes:
        sources = sorted({r["id"] for r in per_image if r["class_name"] == cls})
        labels = np.array([lookup[cls, seeds[0], source, ARMS[0]]["label"] for source in sources])
        for seed in seeds:
            for arm in ARMS:
                if any(lookup[cls, seed, source, arm]["label"] != lab for source, lab in zip(sources, labels)):
                    raise ValueError("Unpaired bootstrap labels")
        scores = np.array([[[lookup[cls, seed, source, arm]["image_score"] for source in sources]
                            for arm in ARMS] for seed in seeds])
        alarms = np.array([[[lookup[cls, seed, source, arm]["image_alarm"] for source in sources]
                            for arm in ARMS] for seed in seeds], dtype=float)
        positive, negative = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
        if not len(positive) or not len(negative) or not np.all(np.isfinite(scores)):
            raise ValueError("Invalid bootstrap scores/labels")
        difference = scores[..., positive, None] - scores[..., None, negative]
        wins = (difference > 0).astype(float) + .5 * (difference == 0)
        by_class[cls] = positive, negative, wins, alarms[..., positive], alarms[..., negative]
    point = np.mean([entry[2].mean(axis=(-2, -1)) for entry in by_class.values()], axis=0).mean(axis=0)
    fpr_point = np.mean([entry[4].mean(axis=(0, 2)) for entry in by_class.values()], axis=0)
    fnr_point = np.mean([(1 - entry[3]).mean(axis=(0, 2)) for entry in by_class.values()], axis=0)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = np.zeros((BOOTSTRAP_REPEATS, len(ARMS)))
    fpr_draws, fnr_draws = np.zeros_like(draws), np.zeros_like(draws)
    for cls in classes:
        positive, negative, wins, positive_alarms, negative_alarms = by_class[cls]
        pcounts = np.array([np.bincount(rng.integers(len(positive), size=len(positive)), minlength=len(positive))
                           for _ in range(BOOTSTRAP_REPEATS)], dtype=float)
        ncounts = np.array([np.bincount(rng.integers(len(negative), size=len(negative)), minlength=len(negative))
                           for _ in range(BOOTSTRAP_REPEATS)], dtype=float)
        draws += np.einsum("bp,sapn,bn->ba", pcounts, wins, ncounts, optimize=True) / (
            len(positive) * len(negative) * len(seeds) * len(classes))
        fpr_draws += np.einsum("bn,san->ba", ncounts, negative_alarms, optimize=True) / (
            len(negative) * len(seeds) * len(classes))
        fnr_draws += np.einsum("bp,sap->ba", pcounts, 1 - positive_alarms, optimize=True) / (
            len(positive) * len(seeds) * len(classes))
    def contrast(left, right, primary):
        li, ri = ARMS.index(left), ARMS.index(right)
        difference = draws[:, li] - draws[:, ri]
        result = {"left": left, "right": right, "image_auroc_delta": float(point[li] - point[ri]),
                  "ci95": np.quantile(difference, [.025, .975]).tolist(),
                  "bootstrap_positive_fraction_descriptive": float(np.mean(difference > 0)),
                  "image_fpr": {"delta": float(fpr_point[li] - fpr_point[ri]),
                                "ci95": np.quantile(fpr_draws[:, li] - fpr_draws[:, ri], [.025, .975]).tolist()},
                  "image_fnr": {"delta": float(fnr_point[li] - fnr_point[ri]),
                                "ci95": np.quantile(fnr_draws[:, li] - fnr_draws[:, ri], [.025, .975]).tolist()}}
        if primary:
            result["ci99_bonferroni_five"] = np.quantile(difference, [.005, .995]).tolist()
        else:
            result["status"] = "DESCRIPTIVE_FACTORIAL_NO_FAMILYWISE_CLAIM"
        return result
    contrasts = {CANDIDATE + "_minus_" + arm: contrast(CANDIDATE, arm, True) for arm in CONTROLS}
    descriptive = {left + "_minus_" + right: contrast(left, right, False) for left, right in DESCRIPTIVE_PAIRS}
    return {"repeats": BOOTSTRAP_REPEATS, "rng_seed": BOOTSTRAP_SEED,
            "candidate": CANDIDATE, "controls": CONTROLS, "descriptive_pairs": [list(x) for x in DESCRIPTIVE_PAIRS],
            "unit": "source image; class/label stratified; reference seeds paired",
            "conditional_on": "fixed K-reference fit, references, demo calibration, historically exposed development cohort",
            "multiple_comparison_family": "five predeclared delta_balanced_late image-AUROC contrasts",
            "fpr_fnr_intervals": "marginal 95%; negative favors the left arm",
            "interval_method": "percentile; marginal 95% and primary-family Bonferroni 99%",
            "contrasts": contrasts, "descriptive_contrasts": descriptive}


def _mean(values):
    return float(np.mean(values)) if len(values) else None


def summarize(metrics, regions, image_rows, protocol):
    fields = ["image_auroc", "image_ap", "image_recall", "image_fpr", "image_fnr", "pixel_auroc", "pixel_ap",
              "oracle_normal_fp_mean", "oracle_normal_fp_max", "oracle_gt_recall_image_mean", "oracle_region_coverage_mean"]
    arms = {}
    for arm in ARMS:
        matched = [r for r in metrics if r["arm"] == arm]
        per_seed = {str(seed): {field: _mean([r[field] for r in matched if r["seed"] == seed and r[field] is not None])
                                for field in fields} for seed in protocol["seeds"]}
        macro = {}
        for field in fields:
            values = [per_seed[str(seed)][field] for seed in protocol["seeds"]]
            macro[field] = {"mean": float(np.mean(values)), "std_across_reference_seeds_ddof1": float(np.std(values, ddof=1))}
        arms[arm] = {"macro": macro, "per_seed_class_macro": per_seed,
                     "pooled_repeated_seed_counts": {f: sum(r[f] for r in matched) for f in
                        ["image_tp", "image_fn", "image_fp", "image_tn", "oracle_small_count", "oracle_small_hits", "oracle_small_joint_hits"]}}
    region_lookup = {(r["class_name"], r["seed"], r["id"], r["component_id"], r["arm"]): r for r in regions}
    image_lookup = {(r["class_name"], r["seed"], r["id"], r["arm"]): r for r in image_rows}
    contrasts = {}
    for control in CONTROLS:
        counts = {"region_gained": 0, "region_lost": 0, "small_gained": 0, "small_lost": 0,
                  "small_joint_gained": 0, "small_joint_lost": 0,
                  "image_fn_rescued": 0, "image_fn_added": 0, "image_fp_removed": 0, "image_fp_added": 0}
        for row in regions:
            if row["arm"] != CANDIDATE:
                continue
            other = region_lookup[row["class_name"], row["seed"], row["id"], row["component_id"], control]
            gained, lost = row["hit"] and not other["hit"], other["hit"] and not row["hit"]
            counts["region_gained"] += int(gained)
            counts["region_lost"] += int(lost)
            if row["small"]:
                counts["small_gained"] += int(gained)
                counts["small_lost"] += int(lost)
                counts["small_joint_gained"] += int(row["joint_hit"] and not other["joint_hit"])
                counts["small_joint_lost"] += int(other["joint_hit"] and not row["joint_hit"])
        for row in image_rows:
            if row["arm"] != CANDIDATE:
                continue
            other = image_lookup[row["class_name"], row["seed"], row["id"], control]
            up, down = row["image_alarm"] and not other["image_alarm"], other["image_alarm"] and not row["image_alarm"]
            counts["image_fn_rescued" if row["label"] else "image_fp_added"] += int(up)
            counts["image_fn_added" if row["label"] else "image_fp_removed"] += int(down)
        contrasts[CANDIDATE + "_minus_" + control] = counts
    return {"status": "EVALUATED_DEVELOPMENT_PILOT", "candidate": CANDIDATE, "controls": CONTROLS,
            "arms": arms, "paired_gain_loss": contrasts,
            "macro_definition": "equal class mean within each reference seed, then mean and sample std across three seeds",
            "pixel_metrics": "all normal and abnormal query pixels within each class; no per-image score normalization",
            "image_threshold": "cal20 q95 linear, strict >; demo only, not a 5% population FPR guarantee",
            "image_score_readout": "sealed producer scores; late arms3/6/7/8 pool branches before fusion, not top1(fused pixel map)",
            "repeated_map_pairs": [[ARMS[2], ARMS[3]], [ARMS[5], ARMS[6]]],
            "oracle_warning": "Pixel thresholds use all 32 query normals/class. Diagnostic only, never deployment or method selection.",
            "counts_warning": "Sources and GT components repeat across reference seeds; pooled events are not independent samples."}


def evaluate(run_root, protocol_path, output, seal_path=None):
    started = time.monotonic()
    run_root, protocol_path, output = Path(run_root).resolve(), Path(protocol_path).resolve(), Path(output).resolve()
    def check_wall_budget():
        if time.monotonic() - started > 3600:
            raise TimeoutError("Frozen evaluator wall budget of 3600 seconds exceeded")
    if output.exists():
        raise ValueError("Output directory exists; frozen evaluations may not be overwritten")
    protocol, rows, binding = verify_inputs(run_root, protocol_path, seal_path)
    output.mkdir(parents=True)
    json_write(output / "input_verification.json", binding)
    data_root, pred_root = Path(protocol["data_root"]), run_root / "predictions"
    image_rows, metrics, regions, oracle_rows, exact_checks, calibration_rows = [], [], [], [], [], []
    input_mask_hashes = {}
    for cls in protocol["classes"]:
        for seed in protocol["seeds"]:
            check_wall_budget()
            selected = sorted([r for r in rows if r["class_name"] == cls and r["seed"] == seed], key=lambda r: r["id"])
            calibration_source = [r for r in selected if r["role"] == "cal"]
            calibration = [load_prediction(r, pred_root)[1] for r in calibration_source]
            thresholds = np.quantile(np.stack(calibration), .95, axis=0, method="linear")
            for source, scores in zip(calibration_source, calibration):
                for index, arm in enumerate(ARMS):
                    calibration_rows.append({"class_name": cls, "seed": seed, "id": source["id"], "arm": arm,
                                             "image_score": float(scores[index]),
                                             "image_threshold_cal20_q95_linear": float(thresholds[index])})
            query = [r for r in selected if r["role"] == "query"]
            hist = np.zeros((len(ARMS), 2, max(PIXEL_BINS)), dtype=np.int64)
            tails, exact_samples = [[] for _ in ARMS], [[] for _ in ARMS]
            exact_ids = {next(r["id"] for r in query if r["label"] == lab) for lab in (0, 1)}
            local_images = []
            for row in query:
                check_wall_budget()
                grids, scores, hw = load_prediction(row, pred_root)
                mask = load_mask(row, data_root, hw)
                if row["label"]:
                    mask_file = base._resolve(data_root, row["mask"])
                    actual_mask_hash = sha256(mask_file)
                    if actual_mask_hash != row["mask_sha256"]:
                        raise ValueError("Mask mutated after verification")
                    input_mask_hashes[str(mask_file)] = actual_mask_hash
                for index, arm in enumerate(ARMS):
                    native = render_map(grids[index], hw)
                    positive, negative = score_histogram(native, mask, max(PIXEL_BINS))
                    hist[index, 0] += positive
                    hist[index, 1] += negative
                    item = {"class_name": cls, "seed": seed, "id": row["id"], "label": row["label"], "arm": arm,
                            "image_score": float(scores[index]), "image_threshold_cal20_q95_linear": float(thresholds[index]),
                            "image_alarm": bool(scores[index] > thresholds[index]), "native_height": hw[0], "native_width": hw[1],
                            "map_q999": float(np.quantile(native, .999)), "map_max": float(native.max())}
                    if row["label"] == 0:
                        tails[index].append(tail_sample(native, normal_count=32))
                    if row["id"] in exact_ids:
                        exact_samples[index].append((native.copy(), mask.copy()))
                    local_images.append(item)
            certificates = [oracle_threshold(tail) for tail in tails]
            del tails
            for index, arm in enumerate(ARMS):
                check_wall_budget()
                oracle_rows.append({"class_name": cls, "seed": seed, "arm": arm, **certificates[index]})
                fine = histogram_metrics(hist[index, 0], hist[index, 1])
                coarse = histogram_metrics(hist[index, 0].reshape(-1, 2).sum(axis=1), hist[index, 1].reshape(-1, 2).sum(axis=1))
                exact_maps = np.concatenate([v.ravel() for v, _ in exact_samples[index]])
                exact_labels = np.concatenate([v.ravel() for _, v in exact_samples[index]])
                exact = exact_metrics(exact_labels, exact_maps)
                subset_p, subset_n = score_histogram(exact_maps, exact_labels, max(PIXEL_BINS))
                subset_approx = histogram_metrics(subset_p, subset_n)
                exact_checks.append({"class_name": cls, "seed": seed, "arm": arm, "source_ids": sorted(exact_ids),
                                     "exact": exact, "histogram_131072": subset_approx,
                                     "abs_error": {k: abs(exact[k] - subset_approx[k]) for k in exact}})
                source_rows = [r for r in local_images if r["arm"] == arm]
                labels = np.array([r["label"] for r in source_rows])
                scores = np.array([r["image_score"] for r in source_rows])
                image, alarms = exact_metrics(labels, scores), scores > thresholds[index]
                metrics.append({"class_name": cls, "seed": seed, "arm": arm,
                    "image_auroc": image["auroc"], "image_ap": image["ap"],
                    "image_tp": int(np.sum(alarms & (labels == 1))), "image_fn": int(np.sum(~alarms & (labels == 1))),
                    "image_fp": int(np.sum(alarms & (labels == 0))), "image_tn": int(np.sum(~alarms & (labels == 0))),
                    "image_recall": float(np.mean(alarms[labels == 1])), "image_fnr": float(np.mean(~alarms[labels == 1])),
                    "image_fpr": float(np.mean(alarms[labels == 0])), "pixel_auroc": fine["auroc"], "pixel_ap": fine["ap"],
                    "pixel_auroc_coarse": coarse["auroc"], "pixel_ap_coarse": coarse["ap"],
                    "pixel_auroc_bin_sensitivity": abs(fine["auroc"] - coarse["auroc"]),
                    "pixel_ap_bin_sensitivity": abs(fine["ap"] - coarse["ap"]),
                    "normal_map_q999_mean": _mean([r["map_q999"] for r in source_rows if not r["label"]]),
                    "normal_map_q999_max": max(r["map_q999"] for r in source_rows if not r["label"]),
                    "normal_map_max": max(r["map_max"] for r in source_rows if not r["label"]),
                    "image_threshold_cal20_q95_linear": float(thresholds[index])})
            del exact_samples, hist
            local_lookup = {(r["id"], r["arm"]): r for r in local_images}
            # Identical optional-region diagnostic to BNM: query-normal oracle.
            for row in query:
                check_wall_budget()
                grids, _, hw = load_prediction(row, pred_root)
                mask = load_mask(row, data_root, hw)
                components, descriptors = component_descriptors(mask)
                for index, arm in enumerate(ARMS):
                    native, threshold = render_map(grids[index], hw), certificates[index]["threshold"]
                    item = local_lookup[row["id"], arm]
                    item["oracle_pixel_threshold"] = threshold
                    item["oracle_normal_fp_area"] = float(np.mean(native > threshold)) if row["label"] == 0 else None
                    item["oracle_gt_pixel_recall"] = float(np.mean(native[mask] > threshold)) if row["label"] else None
                    for component in region_observations(native, threshold, components, descriptors, item["image_alarm"]):
                        regions.append({"class_name": cls, "seed": seed, "id": row["id"], "arm": arm, **component})
            for record in metrics[-len(ARMS):]:
                rr = [r for r in regions if r["class_name"] == cls and r["seed"] == seed and r["arm"] == record["arm"]]
                small = [r for r in rr if r["small"]]
                local = [r for r in local_images if r["arm"] == record["arm"]]
                fp = [r["oracle_normal_fp_area"] for r in local if r["label"] == 0]
                record.update({"oracle_normal_fp_mean": _mean(fp), "oracle_normal_fp_max": max(fp),
                    "oracle_gt_recall_image_mean": _mean([r["oracle_gt_pixel_recall"] for r in local if r["label"]]),
                    "oracle_region_coverage_mean": _mean([r["coverage"] for r in rr]), "oracle_region_count": len(rr),
                    "oracle_region_hits": sum(r["hit"] for r in rr), "oracle_small_count": len(small),
                    "oracle_small_hits": sum(r["hit"] for r in small), "oracle_small_joint_hits": sum(r["joint_hit"] for r in small)})
            image_rows.extend(local_images)
            print(json.dumps({"completed_class": cls, "seed": seed, "elapsed_seconds": time.monotonic() - started}), flush=True)
    summary = summarize(metrics, regions, image_rows, protocol)
    check_wall_budget()
    json_write(output / "calibration_scores.json", calibration_rows)
    json_write(output / "metrics.json", metrics)
    json_write(output / "oracle_thresholds.json", {"status": "DIAGNOSTIC_QUERY_NORMAL_ORACLE_ONLY", "thresholds": oracle_rows})
    json_write(output / "regions.json", regions)
    numeric_flags = []
    for row in exact_checks:
        for metric, error in row["abs_error"].items():
            if error > NUMERIC_FLAG_THRESHOLD:
                numeric_flags.append({"kind": "fixed_exact_subset", "class_name": row["class_name"],
                                      "seed": row["seed"], "arm": row["arm"], "metric": metric, "error": error})
    for row in metrics:
        for metric in ("auroc", "ap"):
            error = row["pixel_" + metric + "_bin_sensitivity"]
            if error > NUMERIC_FLAG_THRESHOLD:
                numeric_flags.append({"kind": "dual_histogram", "class_name": row["class_name"],
                                      "seed": row["seed"], "arm": row["arm"], "metric": metric, "error": error})
    json_write(output / "numeric_checks.json", {"status": "FLAGGED_DISCLOSED" if numeric_flags else "NO_FLAGS",
        "flag_threshold": NUMERIC_FLAG_THRESHOLD, "flags": numeric_flags, "domain": [0, 2], "primary_bins": max(PIXEL_BINS),
        "coarse_bins": min(PIXEL_BINS), "fixed_exact_subset": "lexical first 1 normal and 1 abnormal per class",
        "checks": exact_checks, "interpretation": "empirical numerical sensitivity, not confidence interval or strict error bound"})
    json_write(output / "paired_bootstrap.json", image_bootstrap(image_rows, protocol["classes"], protocol["seeds"]))
    check_wall_budget()
    json_write(output / "summary.json", summary)
    with (output / "per_image.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(image_rows[0]))
        writer.writeheader()
        writer.writerows(image_rows)
    json_write(output / "mask_input_hashes.json", input_mask_hashes)
    if sha256(__file__) != binding["evaluator_sha256"] or sha256(BASE_PATH) != BASE_EVALUATOR_SHA256:
        raise ValueError("Evaluation source changed during evaluation")
    if (sha256(protocol_path) != binding["protocol_sha256"]
            or sha256(pred_root / "manifest.json") != binding["manifest_sha256"]
            or sha256(binding["seal_path"]) != binding["seal_sha256"]):
        raise ValueError("Prediction/protocol binding changed during evaluation")
    for name, expected_hash in binding["sealed_companions_verified"].items():
        if sha256(run_root / name) != expected_hash:
            raise ValueError("Sealed companion changed during evaluation: " + name)
    verify_parent_bindings(run_root, protocol, {"parent_hashes": binding["parent_hashes_verified"]})
    verify_delta_bindings(run_root, protocol, {"delta_parent_hashes": binding["delta_parent_hashes_verified"]})
    audit_binding = binding["prediction_audit_verified_before_gt"]
    if sha256(audit_binding["path"]) != audit_binding["sha256"] or sha256(audit_binding["source_path"]) != audit_binding["source_sha256"]:
        raise ValueError("Independent prediction audit changed during evaluation")
    outputs = {p.name: sha256(p) for p in output.iterdir() if p.is_file()}
    json_write(output / "receipt.json", {"status": "COMPLETE", "input_binding": binding,
        "evaluator_sha256": sha256(__file__), "base_evaluator_sha256": BASE_EVALUATOR_SHA256,
        "elapsed_seconds": time.monotonic() - started, "image_records": len(image_rows), "metric_groups": len(metrics),
        "primary_candidate": CANDIDATE, "primary_controls": CONTROLS, "outputs": outputs,
        "numeric_status": "FLAGGED_DISCLOSED" if numeric_flags else "NO_FLAGS", "numeric_flags": numeric_flags,
        "new_encoder_forwards": 0, "interpretation": "historically exposed development pilot; oracle metrics are not deployable"})
    return summary


def selftest():
    """No RGB/GT/model; candidate-index, family and late-score loader traps."""
    scores = {arm: [0., 2., 1., 3.] for arm in ARMS}
    scores[CANDIDATE] = [0., 2., 1., 1.]
    scores[ARMS[-1]] = [0., 0., 1., 1.]
    rows = [{"class_name": cls, "seed": seed, "id": cls + str(i), "label": int(i >= 2),
             "arm": arm, "image_score": score, "image_alarm": score > 1.5}
            for cls in ("a", "b") for seed in (0, 1, 2) for arm in ARMS for i, score in enumerate(scores[arm])]
    result = image_bootstrap(rows, ["a", "b"], [0, 1, 2])
    assert ARMS.index(CANDIDATE) == 6 and len(result["contrasts"]) == 5
    assert len(result["descriptive_contrasts"]) == 5
    assert result["contrasts"][CANDIDATE + "_minus_official"]["image_auroc_delta"] == -.25
    assert result["contrasts"][CANDIDATE + "_minus_" + ARMS[-1]]["image_auroc_delta"] == -.5
    assert result["contrasts"][CANDIDATE + "_minus_official"]["image_fnr"]["delta"] == .5
    assert all("ci99_bonferroni_five" in r for r in result["contrasts"].values())
    assert all("ci99_bonferroni_five" not in r for r in result["descriptive_contrasts"].values())
    assert set(result["contrasts"]) == {CANDIDATE + "_minus_" + arm for arm in CONTROLS}
    assert exact_metrics([0, 1], [1., 1.])["auroc"] == .5
    rejected = []
    def reject(name, operation, message):
        try:
            operation()
        except ValueError as error:
            assert message in str(error), (name, str(error))
            rejected.append(name)
        else:
            raise AssertionError("Expected rejection: " + name)
    with tempfile.TemporaryDirectory(prefix="delta-settings-evaluator-selftest-") as temporary:
        root = Path(temporary)
        pred = root / "predictions"
        pred.mkdir()
        row = {"file": "toy.npz", "_cohort_native_hw": [2, 3]}
        def save(grids=None, values=None, hw=(2, 3), keep=None):
            np.savez(pred / "toy.npz", grid_scores=np.zeros((9, 2, 3)) if grids is None else grids,
                     image_scores=np.zeros(9) if values is None else values, native_hw=hw, grid_hw=(2, 3),
                     keep=np.ones(6, dtype=bool) if keep is None else keep)
        save(values=np.array([0., 0., 0., .7, 0., 0., .8, .9, 1.]))
        assert load_prediction(row, pred)[1][6] == .8  # Valid late score differs from zero pixel map.
        save(values=np.full(9, np.nan))
        reject("nonfinite_prediction", lambda: load_prediction(row, pred), "Invalid prediction")
        save(grids=np.full((9, 2, 3), 2.01))
        reject("grid_domain", lambda: load_prediction(row, pred), "outside frozen")
        save(values=np.full(9, -1e-9))
        reject("score_domain", lambda: load_prediction(row, pred), "outside frozen")
        save(hw=(3, 2))
        reject("native_geometry", lambda: load_prediction(row, pred), "native geometry")
        save(grids=np.zeros((5, 2, 3)))
        reject("old_five_arm_shape", lambda: load_prediction(row, pred), "shape contract")
        save(keep=np.ones(6, dtype=np.int8))
        reject("keep_dtype", lambda: load_prediction(row, pred), "keep shape")
        grid = np.zeros((9, 2, 3)); grid[3, 0, 0] = 1.
        save(grids=grid)
        reject("repeated_map_mismatch", lambda: load_prediction(row, pred), "repeated pixel maps")
        grid = np.ones((9, 2, 3)); keep = np.ones(6, dtype=bool); keep[0] = False
        save(grids=grid, keep=keep)
        reject("background_nonzero", lambda: load_prediction(row, pred), "outside shared keep")
        p = {"status": "FROZEN", "evaluator_sha256": "wrong"}
        json_write(root / "protocol.json", p)
        reject("entry_source_hash", lambda: verify_inputs(root, root / "protocol.json"), "source is not bound")
        p.update(evaluator_sha256=sha256(__file__), base_evaluator_sha256="wrong")
        json_write(root / "protocol.json", p)
        reject("base_source_hash", lambda: verify_inputs(root, root / "protocol.json"), "base evaluator")
        p.update(base_evaluator_sha256=BASE_EVALUATOR_SHA256, arms=ARMS, primary_candidate=ARMS[-1],
                 primary_controls=CONTROLS, classes=["capsules", "cashew"], seeds=[0, 1, 2],
                 bootstrap_seed=BOOTSTRAP_SEED, bootstrap_repeats=BOOTSTRAP_REPEATS, numeric_flag_threshold=.001,
                 variance_floor=1e-12, descriptive_contrasts=[list(x) for x in DESCRIPTIVE_PAIRS])
        json_write(root / "protocol.json", p)
        reject("candidate_not_last", lambda: verify_inputs(root, root / "protocol.json"), "fixed Delta settings")
        # Reference-only fit validation uses compact synthetic moments, never images.
        fit_protocol = {"classes": ["capsules", "cashew"], "seeds": [0, 1, 2], "variance_floor": 1e-12,
                        "parent_hashes": {}, "delta_parent_hashes": {}}
        branches = {"deep": 1., "mid": 2., "delta": 3., "shuffled_delta": 4.}
        banks, groups = [], []
        for cls in fit_protocol["classes"]:
            for seed in fit_protocol["seeds"]:
                refs = [f"{cls}/ref{seed}_{i}" for i in range(4)]
                blocks = [{"image": ref, "angle": 0, "feature_file": ref + ".npz"} for ref in refs]
                banks.append({"class_name": cls, "seed": seed, "blocks": blocks})
                sources = [{"id": ref, "feature_file": ref + ".npz", "keep_count": 1,
                            "moments": {branch: {"mean_squared_norm": value + .25, "mean_norm_squared": .25,
                                                 "within_source_variance": value, "mean_vector_sha256": "0" * 64}
                                        for branch, value in branches.items()}} for ref in refs]
                groups.append({"class_name": cls, "seed": seed, "reference_ids": refs, "sources": sources,
                               "variances": dict(branches),
                               "moments": {branch: {"mean_squared_norm": value + .25, "global_mean_norm_squared": .25,
                                                    "variance": value} for branch, value in branches.items()},
                               "scales": {"delta": 4 / 3, "shuffled_delta": 1., "mid": .5}})
        fit = {"schema": "delta-settings-reference-moments-v1", "scope": "strict_K_reference_only_original_0deg",
               "classes": fit_protocol["classes"], "seeds": fit_protocol["seeds"], "shots": 4, "groups": groups}
        json_write(root / "bank_manifest.json", banks)
        def seal_fit(query_reads=0):
            json_write(root / "fit.json", fit)
            fs = {"protocol_sha256": "toy_protocol", "fit_sha256": sha256(root / "fit.json"), "parent_hashes": {},
                  "delta_parent_hashes": {}, "gt_masks_decoded": 0, "prediction_arrays_read_before_fit_seal": query_reads}
            json_write(root / "fit_seal.json", fs)
            return {"fit_sha256": fs["fit_sha256"], "fit_seal_sha256": sha256(root / "fit_seal.json")}
        fit_seal = seal_fit()
        assert verify_fit(root, fit_protocol, fit_seal, "toy_protocol")["reference_groups"] == 6
        fit_seal = seal_fit(query_reads=1)
        reject("fit_after_query", lambda: verify_fit(root, fit_protocol, fit_seal, "toy_protocol"), "fit-before-query")
        groups[0]["scales"]["delta"] = 2.
        fit_seal = seal_fit()
        reject("scale_formula", lambda: verify_fit(root, fit_protocol, fit_seal, "toy_protocol"), "scale formula")
        groups[0]["scales"]["delta"] = 4 / 3
        groups[0]["variances"]["deep"] = 1e-13
        fit_seal = seal_fit()
        reject("variance_numeric_floor", lambda: verify_fit(root, fit_protocol, fit_seal, "toy_protocol"), "variance mismatch")
        groups[0]["variances"]["deep"] = 1.
        groups[0]["reference_ids"] = ["query"] + groups[0]["reference_ids"][1:]
        fit_seal = seal_fit()
        reject("nonreference_fit_source", lambda: verify_fit(root, fit_protocol, fit_seal, "toy_protocol"), "identities differ")
        # A forged/incomplete audit receipt must fail before the auditor source is used.
        (root / "audit_predictions").mkdir()
        json_write(root / "audit_predictions/receipt.json", {"status": "FAILED"})
        json_write(root / "predictions/manifest.json", [])
        json_write(root / "prediction_seal.json", {})
        reject("failed_prediction_audit", lambda: verify_prediction_audit(root, {"auditor_sha256": "toy"},
               "toy_protocol", root / "prediction_seal.json"), "prediction audit")
    print(json.dumps({"status": "SELFTEST_PASS", "candidate_index": ARMS.index(CANDIDATE),
                      "primary_contrasts": list(result["contrasts"]), "descriptive_contrasts": list(result["descriptive_contrasts"]),
                      "rejections": rejected, "late_scores_not_map_top1": "PASS", "new_encoder_forwards": 0, "real_rgb_or_gt_read": 0}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seal", type=Path)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        selftest()
        return
    if args.run_root is None or args.protocol is None or args.output is None:
        parser.error("--run-root, --protocol and --output are required")
    output_existed = args.output.exists()
    try:
        evaluate(args.run_root, args.protocol, args.output, args.seal)
    except Exception:
        if not output_existed and args.output.exists() and not (args.output / "failure.json").exists():
            json_write(args.output / "failure.json", {"status": "FAILED_PRESERVED", "traceback": traceback.format_exc(),
                       "evaluator_sha256": sha256(__file__), "base_evaluator_sha256": BASE_EVALUATOR_SHA256})
        raise


if __name__ == "__main__":
    main()
