#!/usr/bin/env python3
"""Evaluate sealed Delta-Memory predictions using the frozen BNM metric primitives.

The candidate is delta_mean (index 3), NOT the last arm. All four contrasts
are fixed before evaluation. This entry point binds its own source and the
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

ARMS = ["official", "independent_mean", "delta_only", "delta_mean", "shuffled_delta_mean"]
CANDIDATE = "delta_mean"
CONTROLS = [arm for arm in ARMS if arm != CANDIDATE]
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
        raise ValueError("Delta run must be separate from its parent BNM run")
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
            or protocol.get("bootstrap_seed") != BOOTSTRAP_SEED):
        raise ValueError("Protocol differs from the fixed Delta-Memory evaluation")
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
    companions = {}
    for key, name in (("cohort_sha256", "cohort.json"), ("feature_manifest_sha256", "feature_manifest.json"),
                      ("bank_manifest_sha256", "bank_manifest.json"), ("parity_sha256", "parity.json")):
        actual = sha256(run_root / name)
        if actual != seal.get(key):
            raise ValueError("Missing or incorrect sealed companion: " + name)
        companions[name] = actual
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
    }


def load_prediction(row, pred_root):
    # Base ARMS has the same length; its loader only uses that length for shape.
    grids, scores, hw = base.load_prediction(row, pred_root)
    if len(grids.shape) != 3 or min(grids.shape[1:]) <= 0:
        raise ValueError("Empty or invalid prediction grid")
    if tuple(hw) != tuple(row["_cohort_native_hw"]):
        raise ValueError("Prediction native geometry differs from sealed cohort")
    if scores.min() < 0 or scores.max() > 2:
        raise ValueError("Image scores outside frozen [0,2] domain")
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
    contrasts, candidate_index = {}, ARMS.index(CANDIDATE)
    for arm in CONTROLS:
        index = ARMS.index(arm)
        difference = draws[:, candidate_index] - draws[:, index]
        contrasts[CANDIDATE + "_minus_" + arm] = {
            "image_auroc_delta": float(point[candidate_index] - point[index]),
            "ci95": np.quantile(difference, [.025, .975]).tolist(),
            "ci98_75_bonferroni_four": np.quantile(difference, [.00625, .99375]).tolist(),
            "bootstrap_positive_fraction_descriptive": float(np.mean(difference > 0)),
            "image_fpr": {"delta": float(fpr_point[candidate_index] - fpr_point[index]),
                          "ci95": np.quantile(fpr_draws[:, candidate_index] - fpr_draws[:, index], [.025, .975]).tolist()},
            "image_fnr": {"delta": float(fnr_point[candidate_index] - fnr_point[index]),
                          "ci95": np.quantile(fnr_draws[:, candidate_index] - fnr_draws[:, index], [.025, .975]).tolist()},
        }
    return {"repeats": BOOTSTRAP_REPEATS, "rng_seed": BOOTSTRAP_SEED,
            "candidate": CANDIDATE, "controls": CONTROLS,
            "unit": "source image; class/label stratified; reference seeds paired",
            "conditional_on": "fixed references, calibration, selected historical development cohort",
            "multiple_comparison_family": "four predeclared delta_mean image-AUROC contrasts",
            "fpr_fnr_intervals": "marginal 95%; same source bootstrap weights as AUROC; negative favors delta_mean",
            "interval_method": "percentile; marginal 95% and familywise Bonferroni 98.75%",
            "contrasts": contrasts}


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
    json_write(output / "numeric_checks.json", {"domain": [0, 2], "primary_bins": max(PIXEL_BINS),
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
    outputs = {p.name: sha256(p) for p in output.iterdir() if p.is_file()}
    json_write(output / "receipt.json", {"status": "COMPLETE", "input_binding": binding,
        "evaluator_sha256": sha256(__file__), "base_evaluator_sha256": BASE_EVALUATOR_SHA256,
        "elapsed_seconds": time.monotonic() - started, "image_records": len(image_rows), "metric_groups": len(metrics),
        "primary_candidate": CANDIDATE, "primary_controls": CONTROLS, "outputs": outputs,
        "new_encoder_forwards": 0, "interpretation": "historically exposed development pilot; oracle metrics are not deployable"})
    return summary


def selftest():
    """Small arithmetic regression, especially candidate index 3 vs final arm."""
    test_scores = {"official": [0., 2., 1., 3.], "independent_mean": [0., 2., 1., 3.],
                   "delta_only": [0., 1., 2., 3.], "delta_mean": [0., 2., 1., 1.],
                   "shuffled_delta_mean": [0., 0., 1., 1.]}
    rows = []
    for cls in ("a", "b"):
        for seed in (0, 1, 2):
            for arm in ARMS:
                for index, score in enumerate(test_scores[arm]):
                    rows.append({"class_name": cls, "seed": seed, "id": cls + str(index),
                                 "label": int(index >= 2), "arm": arm,
                                 "image_score": score, "image_alarm": score > 1.5})
    result = image_bootstrap(rows, ["a", "b"], [0, 1, 2])
    assert set(result["contrasts"]) == {CANDIDATE + "_minus_" + arm for arm in CONTROLS}
    assert result["contrasts"]["delta_mean_minus_official"]["image_auroc_delta"] == -.25
    assert result["contrasts"]["delta_mean_minus_shuffled_delta_mean"]["image_auroc_delta"] == -.5
    assert result["contrasts"]["delta_mean_minus_official"]["image_fnr"]["delta"] == .5
    assert exact_metrics([0, 1], [1., 1.])["auroc"] == .5
    rejected = []
    def expect_rejection(name, operation, message):
        try:
            operation()
        except ValueError as error:
            if message not in str(error):
                raise AssertionError((name, str(error))) from error
            rejected.append(name)
        else:
            raise AssertionError("Expected rejection: " + name)
    with tempfile.TemporaryDirectory(prefix="delta-evaluator-selftest-") as temporary:
        root = Path(temporary)
        pred_root = root / "predictions"
        pred_root.mkdir()
        row = {"file": "toy.npz", "_cohort_native_hw": [2, 3]}
        def save_toy(grids=None, scores=None, hw=(2, 3)):
            np.savez(pred_root / "toy.npz", grid_scores=np.zeros((5, 2, 3)) if grids is None else grids,
                     image_scores=np.zeros(5) if scores is None else scores, native_hw=hw, grid_hw=(2, 3))
        save_toy()
        assert load_prediction(row, pred_root)[2] == (2, 3)
        save_toy(scores=np.array([0., 0., 0., np.nan, 0.]))
        expect_rejection("nonfinite_prediction", lambda: load_prediction(row, pred_root), "Invalid prediction")
        save_toy(grids=np.full((5, 2, 3), 2.01))
        expect_rejection("histogram_domain_overflow", lambda: load_prediction(row, pred_root), "outside [0,2]")
        save_toy(scores=np.array([0., 0., 0., 2.01, 0.]))
        expect_rejection("image_domain_overflow", lambda: load_prediction(row, pred_root), "outside frozen [0,2]")
        save_toy(hw=(3, 2))
        expect_rejection("native_geometry_mismatch", lambda: load_prediction(row, pred_root), "native geometry")
        save_toy(grids=np.zeros((4, 2, 3)))
        expect_rejection("arm_count_mismatch", lambda: load_prediction(row, pred_root), "shape contract")
        p = {"status": "FROZEN", "evaluator_sha256": "wrong"}
        json_write(root / "protocol.json", p)
        expect_rejection("entry_source_hash", lambda: verify_inputs(root, root / "protocol.json"), "source is not bound")
        p.update(evaluator_sha256=sha256(__file__), base_evaluator_sha256="wrong")
        json_write(root / "protocol.json", p)
        expect_rejection("base_source_hash", lambda: verify_inputs(root, root / "protocol.json"), "base evaluator")
        p.update(base_evaluator_sha256=BASE_EVALUATOR_SHA256, arms=ARMS, primary_candidate=ARMS[-1],
                 primary_controls=CONTROLS, classes=["capsules", "cashew"], seeds=[0, 1, 2],
                 bootstrap_seed=BOOTSTRAP_SEED, bootstrap_repeats=BOOTSTRAP_REPEATS)
        json_write(root / "protocol.json", p)
        expect_rejection("last_arm_is_not_candidate", lambda: verify_inputs(root, root / "protocol.json"), "fixed Delta-Memory")
        parent = root / "parent"
        parent.mkdir()
        (parent / "predictions").mkdir()
        names = ("protocol.json", "cohort.json", "feature_manifest.json", "bank_manifest.json",
                 "prediction_seal.json", "parity.json", "execution.json", "predictions/manifest.json")
        for name in names:
            (parent / name).write_text("{}\n")
        hashes = {name: sha256(parent / name) for name in names}
        for name in ("cohort.json", "feature_manifest.json", "bank_manifest.json"):
            (root / name).write_bytes((parent / name).read_bytes())
        parent_protocol = {"source_run": str(parent), "parent_hashes": hashes}
        parent_seal = {"parent_hashes": hashes}
        assert verify_parent_bindings(root, parent_protocol, parent_seal)[1] == hashes
        expect_rejection("missing_parent_hashes", lambda: verify_parent_bindings(root, parent_protocol, {}), "parent hash binding")
        (parent / "execution.json").write_text('{"changed":true}\n')
        expect_rejection("mutated_parent", lambda: verify_parent_bindings(root, parent_protocol, parent_seal), "Parent source hash mismatch")
        (parent / "execution.json").write_text("{}\n")
        (root / "cohort.json").write_text('{"changed":true}\n')
        expect_rejection("mutated_metadata_copy", lambda: verify_parent_bindings(root, parent_protocol, parent_seal), "metadata copy changed")
    print(json.dumps({"status": "SELFTEST_PASS", "candidate_index": ARMS.index(CANDIDATE),
                      "contrasts": list(result["contrasts"]), "rejections": rejected,
                      "new_encoder_forwards": 0, "real_rgb_or_gt_read": 0}))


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
