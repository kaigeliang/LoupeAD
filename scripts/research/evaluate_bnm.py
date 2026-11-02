#!/usr/bin/env python3
"""Sealed BNM pilot evaluation; query-normal pixel thresholds are diagnostic oracles.

The prediction manifest is a list of {id, image, class_name, role, label, mask,
seed, file, sha256}. NPZ files contain grid_scores[A,Hg,Wg], image_scores[A],
native_hw[2], grid_hw[2]. Prediction and protocol hashes are verified before
any ground-truth mask is decoded. Native maps are streamed, never stacked.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
import traceback
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, label as connected_components

ARMS = ["official", "independent_mean", "independent_max", "joint_mean", "bnm"]
PIXEL_BINS = (65536, 131072)
PIXEL_ALPHA = 0.001
BOOTSTRAP_REPEATS = 2000
BOOTSTRAP_SEED = 20261102


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def json_write(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n")


def exact_metrics(labels, scores):
    """Exact tied-rank AUROC and grouped-threshold average precision."""
    y = np.asarray(labels, dtype=np.bool_).ravel()
    s = np.asarray(scores).ravel()
    if y.size != s.size or not np.all(np.isfinite(s)):
        raise ValueError("Invalid labels or nonfinite scores")
    if not y.any() or y.all():
        raise ValueError("Both label classes are required")
    order = np.argsort(s, kind="stable")
    ss, yy = s[order], y[order]
    starts = np.r_[0, np.flatnonzero(ss[1:] != ss[:-1]) + 1]
    positive = np.add.reduceat(yy.astype(np.int64), starts)
    count = np.diff(np.r_[starts, len(y)])
    return histogram_metrics(positive, count - positive)


def histogram_metrics(positive, negative):
    p = np.asarray(positive, dtype=np.float64)
    n = np.asarray(negative, dtype=np.float64)
    np_, nn = float(p.sum()), float(n.sum())
    if np_ <= 0 or nn <= 0:
        raise ValueError("Both pixel labels are required")
    auc = np.dot(p, np.cumsum(n) - 0.5 * n) / (np_ * nn)
    tp, fp = np.cumsum(p[::-1]), np.cumsum(n[::-1])
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=tp + fp > 0)
    ap = np.dot(p[::-1], precision) / np_
    return {"auroc": float(auc), "ap": float(ap)}


def score_histogram(scores, mask, bins):
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(mask, dtype=np.bool_)
    if s.shape != y.shape or not np.all(np.isfinite(s)):
        raise ValueError("Map/mask shape or finite-value failure")
    if s.min() < 0 or s.max() > 2:
        raise ValueError("Scores outside frozen [0,2] histogram domain")
    indices = np.minimum((s.ravel().astype(np.float64) * (bins / 2)).astype(np.int64), bins - 1)
    flat = y.ravel()
    return np.bincount(indices[flat], minlength=bins), np.bincount(indices[~flat], minlength=bins)


def render_map(grid, native_hw):
    """Official native bilinear resize then sigma=4 Gaussian; no per-image scaling."""
    import cv2
    height, width = map(int, native_hw)
    native = cv2.resize(np.asarray(grid, dtype=np.float64), (width, height),
                        interpolation=cv2.INTER_LINEAR)
    return gaussian_filter(native, sigma=4)


def tail_sample(scores, normal_count, alpha=PIXEL_ALPHA):
    """Keep a sufficient tail for an exact equal-image-weight FP oracle.

    If a single image exceeds alpha * normal_count, the pooled budget already
    fails. Thus no feasible threshold lies below this retained tail.
    """
    flat = np.asarray(scores, dtype=np.float64).ravel()
    k = min(flat.size, int(math.ceil(alpha * normal_count * flat.size)) + 1)
    return np.partition(flat, flat.size - k)[-k:].copy(), int(flat.size)


def oracle_threshold(tails, alpha=PIXEL_ALPHA):
    """Minimum nonnegative float64 threshold with mean normal FP <= alpha.

    tails are sufficient samples produced by tail_sample. Tied values form a
    single strict-'>' group. The predecessor is checked in the same weighting.
    """
    count = len(tails)
    if count == 0:
        raise ValueError("No normal images for diagnostic oracle")
    values = np.concatenate([part for part, _ in tails])
    weights = np.concatenate([np.full(len(part), 1.0 / (count * size), dtype=np.float64)
                              for part, size in tails])
    order = np.argsort(values, kind="stable")[::-1]
    sorted_values, weights = values[order], weights[order]
    starts = np.r_[0, np.flatnonzero(sorted_values[1:] != sorted_values[:-1]) + 1]
    unique = sorted_values[starts]
    mass = np.add.reduceat(weights, starts)
    cumulative = np.cumsum(mass)
    crossing = np.flatnonzero(cumulative > alpha + 1e-14)
    if not len(crossing):
        raise ValueError("Retained tails do not establish oracle threshold")
    threshold = np.float64(max(0.0, float(unique[crossing[0]])))
    predecessor = np.nextafter(threshold, np.float64(-np.inf))
    fp = float(sum(np.count_nonzero(part > threshold) / size for part, size in tails) / count)
    prior_fp = float(sum(np.count_nonzero(part > predecessor) / size for part, size in tails) / count)
    if fp > alpha + 1e-12 or (threshold > 0 and prior_fp <= alpha + 1e-12):
        raise ValueError("Oracle minimum-threshold certificate failed")
    return {"threshold": float(threshold), "predecessor": float(predecessor),
            "mean_normal_fp": fp, "predecessor_mean_normal_fp_lower_bound": prior_fp,
            "predecessor_certificate": "retained-tail FP lower bound; omitted ties can only raise full predecessor FP",
            "alpha": alpha, "normal_query_images_used": count,
            "threshold_precision": "float64; maps retain official float64 resize/Gaussian precision",
            "status": "QUERY_NORMAL_DIAGNOSTIC_ORACLE_NOT_DEPLOYABLE"}


def component_descriptors(mask):
    components, number = connected_components(mask, structure=np.ones((3, 3), dtype=np.uint8))
    areas = np.bincount(components.ravel(), minlength=number + 1)[1:]
    # Match shortest-side 448 preprocessing in the component size diagnostic.
    canonical_area_factor = (448.0 / min(mask.shape)) ** 2
    descriptors = [{"component_id": i + 1, "area_pixels": int(area),
                    "area_at_short_side_448": float(area * canonical_area_factor),
                    "small": bool(area * canonical_area_factor <= 196)}
                   for i, area in enumerate(areas)]
    return components, descriptors


def region_observations(scores, threshold, components, descriptors, image_alarm):
    selected = scores > threshold
    hit_counts = np.bincount(components[selected], minlength=len(descriptors) + 1)
    result = []
    for item in descriptors:
        coverage = float(hit_counts[item["component_id"]] / item["area_pixels"])
        result.append({**item, "coverage": coverage, "hit": coverage >= 0.1,
                       "joint_hit": bool(coverage >= 0.1 and image_alarm)})
    return result


def _resolve(data_root, value):
    path = Path(value)
    return path if path.is_absolute() else data_root / path


def load_mask(row, data_root, hw):
    if row["label"] == 0:
        return np.zeros(hw, dtype=bool)
    from PIL import Image
    if not row.get("mask"):
        raise ValueError("Missing abnormal mask")
    mask = np.asarray(Image.open(_resolve(data_root, row["mask"])))
    if mask.ndim == 3:
        if not np.all(mask == mask[..., :1]):
            raise ValueError("Unequal RGB mask channels")
        mask = mask[..., 0]
    if tuple(mask.shape) != tuple(hw):
        raise ValueError(f"GT geometry mismatch: {row['id']}")
    mask = mask > 0
    if not mask.any():
        raise ValueError("Abnormal mask is empty")
    return mask


def verify_inputs(run_root, protocol_path, seal_path=None):
    pred_root = run_root / "predictions"
    manifest_path = pred_root / "manifest.json"
    if seal_path is None:
        candidates = [pred_root / "prediction_seal.json", run_root / "prediction_seal.json"]
        found = [p for p in candidates if p.exists()]
        if len(found) != 1:
            raise ValueError("Expected exactly one prediction seal")
        seal_path = found[0]
    seal = json.loads(seal_path.read_text())
    if sha256(manifest_path) != seal["manifest_sha256"] or sha256(protocol_path) != seal["protocol_sha256"]:
        raise ValueError("Prediction manifest/protocol seal mismatch")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != "FROZEN" or protocol.get("evaluator_sha256") != sha256(__file__):
        raise ValueError("Evaluation source is not bound to a FROZEN protocol")
    rows = json.loads(manifest_path.read_text())
    companion_bindings = {}
    for key, filename in (("cohort_sha256", "cohort.json"), ("feature_manifest_sha256", "feature_manifest.json"),
                          ("bank_manifest_sha256", "bank_manifest.json"), ("parity_sha256", "parity.json")):
        if key in seal:
            actual = sha256(run_root / filename)
            if actual != seal[key]:
                raise ValueError(f"Prediction companion seal mismatch: {filename}")
            companion_bindings[filename] = actual
    if seal.get("gt_masks_decoded", 0) != 0:
        raise ValueError("Prediction producer decoded GT before seal")
    if protocol["arms"] != ARMS or protocol["seeds"] != [0, 1, 2] or sorted(protocol["classes"]) != ["capsules", "cashew"]:
        raise ValueError("Protocol differs from frozen two-class pilot")
    if not isinstance(rows, list):
        raise ValueError("Prediction manifest must be a list")
    keys = set()
    groups = {}
    verified_masks = {}
    for row in rows:
        key = (row["class_name"], int(row["seed"]), row["role"], row["id"])
        if key in keys or row["role"] not in ("cal", "query") or row["label"] not in (0, 1):
            raise ValueError("Duplicate or invalid prediction row")
        keys.add(key)
        if row["class_name"] not in protocol["classes"] or row["seed"] not in protocol["seeds"]:
            raise ValueError("Unexpected class/seed")
        file_path = pred_root / row["file"]
        if not file_path.resolve().is_relative_to(pred_root.resolve()):
            raise ValueError("Prediction file escaped prediction directory")
        if sha256(file_path) != row["sha256"]:
            raise ValueError(f"Prediction SHA mismatch: {row['file']}")
        if row["label"]:
            if not row.get("mask") or not row.get("mask_sha256"):
                raise ValueError("Abnormal mask is not bound to prediction manifest")
            mask_path = _resolve(Path(protocol["data_root"]), row["mask"])
            if str(mask_path) not in verified_masks:
                verified_masks[str(mask_path)] = sha256(mask_path)
            if verified_masks[str(mask_path)] != row["mask_sha256"]:
                raise ValueError(f"Mask SHA mismatch before GT decoding: {row['id']}")
        groups.setdefault((row["class_name"], row["seed"], row["role"]), []).append(row)
    for cls in protocol["classes"]:
        role_ids = {}
        for role in ("cal", "query"):
            identities = []
            for seed in protocol["seeds"]:
                group = groups.get((cls, seed, role), [])
                counts = [sum(r["label"] == lab for r in group) for lab in (0, 1)]
                if counts != ([20, 0] if role == "cal" else [32, 32]):
                    raise ValueError(f"Incorrect cohort counts {cls}/{seed}/{role}: {counts}")
                if len({r["image"] for r in group}) != len(group):
                    raise ValueError("Duplicate image paths inside a source group")
                identities.append({(r["id"], r["image"], r["label"], r.get("mask")) for r in group})
            if identities[0] != identities[1] or identities[0] != identities[2]:
                raise ValueError("Reference seeds do not share source identities")
            role_ids[role] = {r[0] for r in identities[0]}
        if role_ids["cal"] & role_ids["query"]:
            raise ValueError("Calibration/query source overlap")
        cal_images = {r["image"] for r in rows if r["class_name"] == cls and r["role"] == "cal"}
        query_images = {r["image"] for r in rows if r["class_name"] == cls and r["role"] == "query"}
        if cal_images & query_images:
            raise ValueError("Calibration/query image path overlap")
    return protocol, rows, {"seal_path": str(seal_path), "seal_sha256": sha256(seal_path),
                            "protocol_sha256": sha256(protocol_path),
                            "manifest_sha256": sha256(manifest_path), "npz_files_verified": len(rows),
                            "sealed_companions_verified": companion_bindings,
                            "mask_hashes_verified_before_gt_decode": verified_masks}


def load_prediction(row, pred_root):
    with np.load(pred_root / row["file"], allow_pickle=False) as saved:
        grids = np.asarray(saved["grid_scores"], dtype=np.float64)
        scores = np.asarray(saved["image_scores"], dtype=np.float64)
        native_hw = tuple(map(int, saved["native_hw"]))
        grid_hw = tuple(map(int, saved["grid_hw"]))
    if grids.shape != (len(ARMS), *grid_hw) or scores.shape != (len(ARMS),) or len(native_hw) != 2:
        raise ValueError("Prediction shape contract failure")
    if min(native_hw) <= 0 or not np.all(np.isfinite(grids)) or not np.all(np.isfinite(scores)):
        raise ValueError("Invalid prediction values")
    if grids.min() < 0 or grids.max() > 2:
        raise ValueError("Grid values outside [0,2]")
    return grids, scores, native_hw


def image_bootstrap(per_image, classes, seeds):
    """Source bootstrap stratified by class/label, keeping all seeds paired."""
    lookup = {(r["class_name"], r["seed"], r["id"], r["arm"]): r for r in per_image}
    by_class = {}
    for cls in classes:
        sources = sorted({r["id"] for r in per_image if r["class_name"] == cls})
        labels = np.array([lookup[(cls, seeds[0], source, ARMS[0])]["label"] for source in sources])
        score = np.array([[[lookup[(cls, seed, source, arm)]["image_score"] for source in sources]
                            for arm in ARMS] for seed in seeds])
        alarms = np.array([[[lookup[(cls, seed, source, arm)]["image_alarm"] for source in sources]
                             for arm in ARMS] for seed in seeds], dtype=np.float64)
        positive, negative = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
        # Exact tied AUROC through a P-by-N wins matrix; resampling uses counts.
        delta = score[..., positive, None] - score[..., None, negative]
        wins = (delta > 0).astype(float) + 0.5 * (delta == 0)
        by_class[cls] = (positive, negative, wins, alarms[..., positive], alarms[..., negative])
    point = np.mean([entry[2].mean(axis=(-2, -1)) for entry in by_class.values()], axis=0).mean(axis=0)
    fpr_point = np.mean([entry[4].mean(axis=(0, 2)) for entry in by_class.values()], axis=0)
    fnr_point = np.mean([(1 - entry[3]).mean(axis=(0, 2)) for entry in by_class.values()], axis=0)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = np.zeros((BOOTSTRAP_REPEATS, len(ARMS)), dtype=np.float64)
    fpr_draws, fnr_draws = np.zeros_like(draws), np.zeros_like(draws)
    for cls in classes:
        positive, negative, wins, positive_alarms, negative_alarms = by_class[cls]
        pcounts = np.array([np.bincount(rng.integers(len(positive), size=len(positive)), minlength=len(positive))
                           for _ in range(BOOTSTRAP_REPEATS)], dtype=np.float64)
        ncounts = np.array([np.bincount(rng.integers(len(negative), size=len(negative)), minlength=len(negative))
                           for _ in range(BOOTSTRAP_REPEATS)], dtype=np.float64)
        draws += np.einsum("bp,sapn,bn->ba", pcounts, wins, ncounts, optimize=True) / (
            len(positive) * len(negative) * len(seeds) * len(classes))
        fpr_draws += np.einsum("bn,san->ba", ncounts, negative_alarms, optimize=True) / (
            len(negative) * len(seeds) * len(classes))
        fnr_draws += np.einsum("bp,sap->ba", pcounts, 1 - positive_alarms, optimize=True) / (
            len(positive) * len(seeds) * len(classes))
    contrasts = {}
    for index, arm in enumerate(ARMS[:-1]):
        diff = draws[:, -1] - draws[:, index]
        contrasts["bnm_minus_" + arm] = {
            "image_auroc_delta": float(point[-1] - point[index]),
            "ci95": np.quantile(diff, [0.025, 0.975]).tolist(),
            "ci98_75_bonferroni_four": np.quantile(diff, [0.00625, 0.99375]).tolist(),
            "bootstrap_positive_fraction_descriptive": float(np.mean(diff > 0)),
            "image_fpr": {"delta": float(fpr_point[-1] - fpr_point[index]),
                          "ci95": np.quantile(fpr_draws[:, -1] - fpr_draws[:, index], [.025, .975]).tolist()},
            "image_fnr": {"delta": float(fnr_point[-1] - fnr_point[index]),
                          "ci95": np.quantile(fnr_draws[:, -1] - fnr_draws[:, index], [.025, .975]).tolist()},
        }
    return {"repeats": BOOTSTRAP_REPEATS, "rng_seed": BOOTSTRAP_SEED,
            "unit": "source image; class/label stratified; reference seeds paired",
            "conditional_on": "fixed references, calibration, selected historical development cohort",
            "multiple_comparison_family": "four BNM image-AUROC contrasts",
            "fpr_fnr_intervals": "marginal 95%; same source bootstrap weights as AUROC; negative deltas favor BNM",
            "interval_method": "percentile; marginal 95% and familywise Bonferroni 98.75%",
            "contrasts": contrasts}


def _mean(values):
    return float(np.mean(values)) if len(values) else None


def evaluate(run_root, protocol_path, output, seal_path=None):
    started = time.monotonic()
    def check_wall_budget():
        if time.monotonic() - started > 3600:
            raise TimeoutError("Frozen evaluator wall budget of 3600 seconds exceeded")
    if output.exists():
        raise ValueError("Output directory exists; frozen evaluations may not be overwritten")
    protocol, rows, binding = verify_inputs(run_root, protocol_path, seal_path)
    output.mkdir(parents=True)
    json_write(output / "input_verification.json", binding)
    data_root, pred_root = Path(protocol["data_root"]), run_root / "predictions"
    image_rows, metrics, regions, oracle_rows, exact_checks = [], [], [], [], []
    calibration_rows = []
    input_mask_hashes = {}
    for cls in protocol["classes"]:
        for seed in protocol["seeds"]:
            check_wall_budget()
            selected = sorted([r for r in rows if r["class_name"] == cls and r["seed"] == seed], key=lambda r: r["id"])
            calibration_source = [r for r in selected if r["role"] == "cal"]
            calibration = [load_prediction(r, pred_root)[1] for r in calibration_source]
            thresholds = np.quantile(np.stack(calibration), 0.95, axis=0, method="linear")
            for source, scores in zip(calibration_source, calibration):
                for index, arm in enumerate(ARMS):
                    calibration_rows.append({"class_name": cls, "seed": seed, "id": source["id"],
                                             "arm": arm, "image_score": float(scores[index]),
                                             "image_threshold_cal20_q95_linear": float(thresholds[index])})
            query = [r for r in selected if r["role"] == "query"]
            hist = np.zeros((len(ARMS), 2, max(PIXEL_BINS)), dtype=np.int64)
            tails = [[] for _ in ARMS]
            exact_samples = [[] for _ in ARMS]
            exact_ids = {next(r["id"] for r in query if r["label"] == lab) for lab in (0, 1)}
            local_images = []
            for row in query:
                check_wall_budget()
                grids, scores, hw = load_prediction(row, pred_root)
                mask = load_mask(row, data_root, hw)
                if row["label"]:
                    mask_file = _resolve(data_root, row["mask"])
                    input_mask_hashes[str(mask_file)] = sha256(mask_file)
                for arm_index, arm in enumerate(ARMS):
                    native = render_map(grids[arm_index], hw)
                    positive, negative = score_histogram(native, mask, max(PIXEL_BINS))
                    hist[arm_index, 0] += positive
                    hist[arm_index, 1] += negative
                    item = {"class_name": cls, "seed": seed, "id": row["id"], "label": row["label"],
                            "arm": arm, "image_score": float(scores[arm_index]),
                            "image_threshold_cal20_q95_linear": float(thresholds[arm_index]),
                            "image_alarm": bool(scores[arm_index] > thresholds[arm_index]),
                            "native_height": hw[0], "native_width": hw[1],
                            "bnm_mid_dominance": row.get("bnm_mid_dominance"),
                            "map_q999": float(np.quantile(native, .999)), "map_max": float(native.max())}
                    if row["label"] == 0:
                        tails[arm_index].append(tail_sample(native, normal_count=32))
                    if row["id"] in exact_ids:
                        exact_samples[arm_index].append((native.copy(), mask.copy()))
                    local_images.append(item)
            certificates = [oracle_threshold(tail) for tail in tails]
            del tails
            for index, arm in enumerate(ARMS):
                check_wall_budget()
                oracle_rows.append({"class_name": cls, "seed": seed, "arm": arm, **certificates[index]})
                fine = histogram_metrics(hist[index, 0], hist[index, 1])
                coarse = histogram_metrics(hist[index, 0].reshape(-1, 2).sum(axis=1),
                                           hist[index, 1].reshape(-1, 2).sum(axis=1))
                exact_maps = np.concatenate([v.ravel() for v, _ in exact_samples[index]])
                exact_labels = np.concatenate([v.ravel() for _, v in exact_samples[index]])
                exact = exact_metrics(exact_labels, exact_maps)
                subset_p, subset_n = score_histogram(exact_maps, exact_labels, max(PIXEL_BINS))
                subset_approx = histogram_metrics(subset_p, subset_n)
                exact_checks.append({"class_name": cls, "seed": seed, "arm": arm,
                                     "source_ids": sorted(exact_ids), "exact": exact,
                                     "histogram_131072": subset_approx,
                                     "abs_error": {k: abs(exact[k] - subset_approx[k]) for k in exact}})
                source_rows = [r for r in local_images if r["arm"] == arm]
                labels = np.array([r["label"] for r in source_rows])
                scores = np.array([r["image_score"] for r in source_rows])
                image = exact_metrics(labels, scores)
                alarms = scores > thresholds[index]
                record = {"class_name": cls, "seed": seed, "arm": arm,
                          "image_auroc": image["auroc"], "image_ap": image["ap"],
                          "image_tp": int(np.sum(alarms & (labels == 1))),
                          "image_fn": int(np.sum(~alarms & (labels == 1))),
                          "image_fp": int(np.sum(alarms & (labels == 0))),
                          "image_tn": int(np.sum(~alarms & (labels == 0))),
                          "image_recall": float(np.mean(alarms[labels == 1])),
                          "image_fpr": float(np.mean(alarms[labels == 0])),
                          "pixel_auroc": fine["auroc"], "pixel_ap": fine["ap"],
                          "pixel_auroc_coarse": coarse["auroc"], "pixel_ap_coarse": coarse["ap"],
                          "pixel_auroc_bin_sensitivity": abs(fine["auroc"] - coarse["auroc"]),
                          "pixel_ap_bin_sensitivity": abs(fine["ap"] - coarse["ap"]),
                          "normal_map_q999_mean": _mean([r["map_q999"] for r in source_rows if not r["label"]]),
                          "normal_map_q999_max": max(r["map_q999"] for r in source_rows if not r["label"]),
                          "normal_map_max": max(r["map_max"] for r in source_rows if not r["label"]),
                          "image_threshold_cal20_q95_linear": float(thresholds[index])}
                metrics.append(record)
            del exact_samples, hist
            # A second streaming pass applies the query-normal diagnostic oracle.
            local_lookup = {(r["id"], r["arm"]): r for r in local_images}
            for row in query:
                check_wall_budget()
                grids, _, hw = load_prediction(row, pred_root)
                mask = load_mask(row, data_root, hw)
                components, descriptors = component_descriptors(mask)
                for index, arm in enumerate(ARMS):
                    native = render_map(grids[index], hw)
                    threshold = certificates[index]["threshold"]
                    item = local_lookup[(row["id"], arm)]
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
                               "oracle_region_coverage_mean": _mean([r["coverage"] for r in rr]),
                               "oracle_region_count": len(rr), "oracle_region_hits": sum(r["hit"] for r in rr),
                               "oracle_small_count": len(small), "oracle_small_hits": sum(r["hit"] for r in small),
                               "oracle_small_joint_hits": sum(r["joint_hit"] for r in small)})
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
    with (output / "per_image.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(image_rows[0]))
        writer.writeheader()
        writer.writerows(image_rows)
    json_write(output / "mask_input_hashes.json", input_mask_hashes)
    outputs = {p.name: sha256(p) for p in output.iterdir() if p.is_file()}
    json_write(output / "receipt.json", {"status": "COMPLETE", "input_binding": binding,
               "evaluator_sha256": sha256(__file__), "elapsed_seconds": time.monotonic() - started,
               "image_records": len(image_rows), "metric_groups": len(metrics), "outputs": outputs,
               "new_encoder_forwards": 0, "interpretation": "historically exposed development pilot; oracle metrics are not deployable"})
    return summary


def summarize(metrics, regions, image_rows, protocol):
    score_fields = ["image_auroc", "image_ap", "image_recall", "image_fpr", "pixel_auroc", "pixel_ap",
                    "oracle_normal_fp_mean", "oracle_normal_fp_max", "oracle_gt_recall_image_mean",
                    "oracle_region_coverage_mean"]
    arms = {}
    for arm in ARMS:
        matched = [r for r in metrics if r["arm"] == arm]
        per_seed = {str(seed): {field: _mean([r[field] for r in matched if r["seed"] == seed and r[field] is not None])
                                for field in score_fields} for seed in protocol["seeds"]}
        macro = {}
        for field in score_fields:
            values = [per_seed[str(seed)][field] for seed in protocol["seeds"]]
            macro[field] = {"mean": float(np.mean(values)), "std_across_reference_seeds_ddof1": float(np.std(values, ddof=1))}
        arms[arm] = {"macro": macro, "per_seed_class_macro": per_seed,
                     "pooled_repeated_seed_counts": {f: sum(r[f] for r in matched) for f in
                        ["image_tp", "image_fn", "image_fp", "image_tn", "oracle_small_count", "oracle_small_hits", "oracle_small_joint_hits"]}}
    region_lookup = {(r["class_name"], r["seed"], r["id"], r["component_id"], r["arm"]): r for r in regions}
    image_lookup = {(r["class_name"], r["seed"], r["id"], r["arm"]): r for r in image_rows}
    contrasts = {}
    for control in ARMS[:-1]:
        counts = {"region_gained": 0, "region_lost": 0, "small_gained": 0, "small_lost": 0,
                  "small_joint_gained": 0, "small_joint_lost": 0,
                  "image_fn_rescued": 0, "image_fn_added": 0, "image_fp_removed": 0, "image_fp_added": 0}
        for row in regions:
            if row["arm"] != "bnm":
                continue
            key = (row["class_name"], row["seed"], row["id"], row["component_id"], control)
            other = region_lookup[key]
            gained, lost = row["hit"] and not other["hit"], other["hit"] and not row["hit"]
            counts["region_gained"] += int(gained)
            counts["region_lost"] += int(lost)
            if row["small"]:
                counts["small_gained"] += int(gained)
                counts["small_lost"] += int(lost)
                counts["small_joint_gained"] += int(row["joint_hit"] and not other["joint_hit"])
                counts["small_joint_lost"] += int(other["joint_hit"] and not row["joint_hit"])
        for row in image_rows:
            if row["arm"] != "bnm":
                continue
            other = image_lookup[(row["class_name"], row["seed"], row["id"], control)]
            up, down = row["image_alarm"] and not other["image_alarm"], other["image_alarm"] and not row["image_alarm"]
            counts["image_fn_rescued" if row["label"] else "image_fp_added"] += int(up)
            counts["image_fn_added" if row["label"] else "image_fp_removed"] += int(down)
        contrasts["bnm_minus_" + control] = counts
    return {"status": "EVALUATED_DEVELOPMENT_PILOT", "arms": arms, "paired_gain_loss": contrasts,
            "macro_definition": "equal class mean within each reference seed, then mean and sample std across three seeds",
            "pixel_metrics": "all normal and abnormal query pixels, within each class, no per-image score normalization",
            "image_threshold": "cal20 q95 linear, strict >; demonstration only, not a 5% population FPR guarantee",
            "oracle_warning": "Pixel thresholds use 32 query-normal images per class. Diagnostic only; never deployment or method selection.",
            "counts_warning": "Source images and GT components repeat across reference seeds; pooled events are not independent samples."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seal", type=Path)
    args = parser.parse_args()
    output_existed = args.output.exists()
    try:
        evaluate(args.run_root, args.protocol, args.output, args.seal)
    except Exception:
        if not output_existed and args.output.exists() and not (args.output / "failure.json").exists():
            json_write(args.output / "failure.json", {"status": "FAILED_PRESERVED", "traceback": traceback.format_exc(),
                       "evaluator_sha256": sha256(__file__)})
        raise


if __name__ == "__main__":
    main()
