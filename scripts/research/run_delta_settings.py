#!/usr/bin/env python3
"""Reference-only scale fit, then sealed-cache Delta fusion settings on CPU.

No encoder, CUDA call, RGB reader or GT decoder is used. The original four
reference images fit each scale before any calibration/query prediction arrays
are loaded. All previous experiment files remain read-only.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import time
import traceback

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_key] = "2"

import numpy as np


ARMS = ["official", "independent_mean", "delta_mean_v1", "delta_late_v1",
        "delta_unit_map", "delta_balanced_map", "delta_balanced_late",
        "shuffled_balanced_late", "independent_balanced_late"]
BRANCHES = ("deep", "mid", "delta", "shuffled_delta")
PARENT_FILES = {"protocol.json", "cohort.json", "prediction_seal.json", "feature_manifest.json",
                "bank_manifest.json", "parity.json", "execution.json", "predictions/manifest.json"}
DELTA_FILES = {"protocol.json", "prediction_seal.json", "predictions/manifest.json"}
NEGATIVE_TOLERANCE = 1e-12


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def save(path, value):
    with Path(path).open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def child(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    require(not Path(relative).is_absolute() and path.is_relative_to(root), "Path escapes source root")
    return path


def import_checked(path, expected, module_name):
    require(sha(path) == expected, "Dependency source hash mismatch: " + str(path))
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def identity(row):
    return row["class_name"], int(row["seed"]), row["role"], row["id"]


def top1(grid):
    values = np.asarray(grid, dtype=np.float64).reshape(-1)
    count = int(len(values) * .01)
    return float(values.max() if count == 0 else np.sort(values)[-count:].mean())


def feature_branches(deep, mid, perm, sign):
    """Preserve v1's FP32 difference and signed permutation before FP64 moments."""
    require(deep.dtype == mid.dtype == np.float32 and deep.shape == mid.shape
            and deep.ndim == 2 and deep.shape[1] == 384, "Invalid reference layer features")
    require(sign.dtype == np.float32, "Q signs must preserve v1 FP32 subtraction")
    return {"deep": deep.astype(np.float64), "mid": mid.astype(np.float64),
            "delta": (deep - mid).astype(np.float64),
            "shuffled_delta": (deep - mid[:, perm] * sign).astype(np.float64)}


def source_moments(values):
    require(values.ndim == 2 and len(values) > 0 and np.isfinite(values).all(), "Invalid moment input")
    mean = values.mean(axis=0, dtype=np.float64)
    second = float(np.mean(np.sum(values * values, axis=1), dtype=np.float64))
    norm2 = float(np.dot(mean, mean))
    compact = {"mean_squared_norm": second, "mean_norm_squared": norm2,
               "within_source_variance": second - norm2,
               "mean_vector_sha256": hashlib.sha256(mean.astype("<f8").tobytes()).hexdigest()}
    return mean, second, compact


def equal_source_moments(moments):
    """Each original image has weight 1/K regardless of its retained token count."""
    mean = np.stack([entry[0] for entry in moments]).mean(axis=0)
    second = float(np.mean([entry[1] for entry in moments], dtype=np.float64))
    norm2 = float(np.dot(mean, mean))
    return {"mean_squared_norm": second, "global_mean_norm_squared": norm2, "variance": second - norm2}


def get_scales(variances, floor):
    require(floor == 1e-12, "Variance floor differs from the fixed numeric guard")
    require(all(np.isfinite(v) and v > floor for v in variances.values()),
            "Reference variance is numerically degenerate; no epsilon or weight clipping")
    scales = {"delta": 4 * variances["deep"] / variances["delta"],
              "shuffled_delta": 4 * variances["deep"] / variances["shuffled_delta"],
              "mid": variances["deep"] / variances["mid"]}
    require(all(np.isfinite(x) and x > 0 for x in scales.values()), "Invalid reference scale")
    return scales


def recover_nonnegative(values, name):
    require(np.isfinite(values).all(), "Nonfinite reconstructed branch: " + name)
    minimum = float(values.min())
    require(minimum >= -NEGATIVE_TOLERANCE, "Material negative reconstructed branch: " + name)
    require(float(values.max()) <= 2 + NEGATIVE_TOLERANCE, "Reconstructed branch exceeds theoretical range")
    return np.maximum(values, 0), {"negative_entries_clamped": int(np.sum(values < 0)),
                                  "maximum_clamp_correction": max(0., -minimum)}


def fuse(bnm_grids, bnm_scores, delta_grids, delta_scores, scales):
    """Separate pixel maps and image readouts; late arms intentionally differ."""
    deep = np.asarray(bnm_grids[0], dtype=np.float64)
    middle, middle_clamp = recover_nonnegative(2 * bnm_grids[1] - deep, "mid")
    delta = np.asarray(delta_grids[2], dtype=np.float64)
    shuffled, shuffled_clamp = recover_nonnegative(2 * delta_grids[4] - deep, "shuffled_delta")
    alpha, beta, gamma = (scales[k] for k in ("delta", "shuffled_delta", "mid"))
    balanced = (deep + alpha * delta) / (1 + alpha)
    balanced_q = (deep + beta * shuffled) / (1 + beta)
    balanced_mid = (deep + gamma * middle) / (1 + gamma)
    maps = np.stack((deep, bnm_grids[1], delta_grids[3], delta_grids[3],
                     (deep + 4 * delta) / 5, balanced, balanced, balanced_q, balanced_mid))
    scores = np.array([top1(grid) for grid in maps], dtype=np.float64)
    require(np.max(np.abs(scores[:2] - bnm_scores[:2])) < 1e-14
            and abs(scores[2] - delta_scores[3]) < 1e-14, "Inherited image readout changed")
    scores[:2], scores[2] = bnm_scores[:2], delta_scores[3]
    sd, sa, sq, sm = top1(deep), top1(delta), top1(shuffled), top1(middle)
    scores[3] = (sd + sa) / 2
    scores[6] = (sd + alpha * sa) / (1 + alpha)
    scores[7] = (sd + beta * sq) / (1 + beta)
    scores[8] = (sd + gamma * sm) / (1 + gamma)
    require(np.isfinite(maps).all() and np.isfinite(scores).all()
            and maps.min() >= 0 and maps.max() <= 2 + NEGATIVE_TOLERANCE
            and scores.min() >= 0 and scores.max() <= 2 + NEGATIVE_TOLERANCE, "Fused outputs outside [0,2]")
    require(scores[3] + 1e-12 >= scores[2] and scores[6] + 1e-12 >= scores[5],
            "Late-vs-map convexity check failed")
    return maps, scores, {"mid": middle_clamp, "shuffled_delta": shuffled_clamp}


def verify_metadata(p, source, delta_root, guard):
    require(set(p["parent_hashes"]) == PARENT_FILES and set(p["delta_parent_hashes"]) == DELTA_FILES,
            "Unexpected parent metadata binding")
    for root, bindings in ((source, p["parent_hashes"]), (delta_root, p["delta_parent_hashes"])):
        for relative, expected in bindings.items():
            guard()
            require(sha(child(root, relative)) == expected, "Parent metadata hash mismatch: " + relative)
    old_seal, delta_seal = read(source / "prediction_seal.json"), read(delta_root / "prediction_seal.json")
    for rel, key in (("protocol.json", "protocol_sha256"), ("cohort.json", "cohort_sha256"),
                     ("feature_manifest.json", "feature_manifest_sha256"), ("bank_manifest.json", "bank_manifest_sha256"),
                     ("parity.json", "parity_sha256"), ("predictions/manifest.json", "manifest_sha256")):
        require(old_seal[key] == p["parent_hashes"][rel], "BNM seal binding mismatch")
    require(old_seal["gt_masks_decoded"] == delta_seal["gt_masks_decoded"] == 0, "Unsealed GT boundary")
    require(delta_seal["protocol_sha256"] == p["delta_parent_hashes"]["protocol.json"]
            and delta_seal["manifest_sha256"] == p["delta_parent_hashes"]["predictions/manifest.json"]
            and delta_seal["parent_hashes"] == p["parent_hashes"], "Delta parent lineage mismatch")
    old_p, delta_p = read(source / "protocol.json"), read(delta_root / "protocol.json")
    for key in ("classes", "seeds", "shots", "layers_one_based", "data_root"):
        require(p[key] == old_p[key] == delta_p[key], "Parent experimental scope mismatch: " + key)
    require(p["q_transform"] == delta_p["q_transform"], "Q differs from frozen Delta run")
    cohort, banks = read(source / "cohort.json"), read(source / "bank_manifest.json")
    features = read(source / "feature_manifest.json")
    rows, delta_rows = read(source / "predictions/manifest.json"), read(delta_root / "predictions/manifest.json")
    require(len(cohort["samples"]) == 168 and len(features) == 360 and len(banks) == 6
            and len(rows) == len(delta_rows) == 504, "Unexpected parent cohort/cache dimensions")
    return cohort, banks, features, rows, delta_rows


def fit_references(p, source, cohort, banks, features, official, base, perm, sign, guard):
    feature_index = {row["file"]: row for row in features}
    require(len(feature_index) == 360, "Duplicate parent feature file")
    sample_ids = {row["id"] for row in cohort["samples"]}
    wrapper = official.DINOv2Wrapper.__new__(official.DINOv2Wrapper)
    groups, used_refs = [], set()
    for bank_row in sorted(banks, key=lambda b: (b["class_name"], b["seed"])):
        guard()
        cls, seed = bank_row["class_name"], bank_row["seed"]
        reference_ids = cohort["references"][cls][str(seed)]
        require(len(reference_ids) == len(set(reference_ids)) == 4 and not set(reference_ids) & sample_ids,
                "Reference/calibration/query budget overlap")
        expected_blocks = [(name, angle) for name in reference_ids for angle in range(0, 360, 45)]
        require([(b["image"], b["angle"]) for b in bank_row["blocks"]] == expected_blocks, "Reference block order differs")
        bank_path = child(source, bank_row["file"])
        require(sha(bank_path) == bank_row["sha256"], "Reference bank hash mismatch")
        with np.load(bank_path, allow_pickle=False) as saved:
            bank_deep, bank_mid = base.unit_pair(saved)
        sources, collected, offset = [], {name: [] for name in BRANCHES}, 0
        for block in bank_row["blocks"]:
            guard()
            relative = block["feature_file"]
            require(relative in feature_index, "Unverified reference feature")
            feature_path = child(source, relative)
            require(sha(feature_path) == feature_index[relative]["sha256"], "Reference feature hash mismatch")
            with np.load(feature_path, allow_pickle=False) as saved:
                grid = saved["grid_hw"]
                require(grid.shape == (2,) and grid.dtype.kind in "iu" and (grid > 0).all(), "Invalid reference grid")
                count = int(np.prod(grid))
                if block["angle"] != 0:
                    offset += count
                    continue
                deep, mid = base.unit_pair(saved)
                raw = saved["raw_deep"]
                require(deep.shape[0] == count and raw.shape == deep.shape and np.isfinite(raw).all(), "Invalid raw PCA features")
                require(np.array_equal(deep, bank_deep[offset:offset + count])
                        and np.array_equal(mid, bank_mid[offset:offset + count]), "Original reference and bank block disagree")
                require(feature_index[relative]["reason"] == "reference|" + block["image"] + "|0", "Reference provenance differs")
                np.random.seed(0)
                keep = np.asarray(wrapper.compute_background_mask(raw, tuple(grid), threshold=10, masking_type=True), dtype=bool)
                require(keep.shape == (count,) and keep.any(), "Empty or malformed reference PCA keep mask")
                values = feature_branches(deep[keep], mid[keep], perm, sign)
            compact = {}
            for name in BRANCHES:
                mean, second, compact[name] = source_moments(values[name])
                collected[name].append((mean, second))
            sources.append({"id": block["image"], "angle": 0, "feature_file": relative,
                            "feature_sha256": feature_index[relative]["sha256"], "grid_hw": grid.tolist(),
                            "keep_count": int(keep.sum()), "keep_sha256": hashlib.sha256(keep.tobytes()).hexdigest(),
                            "source_weight": .25, "moments": compact})
            used_refs.add(block["image"])
            offset += count
        require(offset == len(bank_deep) == bank_row["rows"] and len(sources) == 4
                and [r["id"] for r in sources] == reference_ids, "Reference fit coverage mismatch")
        moments = {name: equal_source_moments(collected[name]) for name in BRANCHES}
        variances = {name: value["variance"] for name, value in moments.items()}
        groups.append({"class_name": cls, "seed": seed, "reference_ids": reference_ids,
                       "bank_file": bank_row["file"], "bank_sha256": bank_row["sha256"],
                       "sources": sources, "moments": moments, "variances": variances,
                       "scales": get_scales(variances, p["variance_floor"])})
    require(len(groups) == 6 and len(used_refs) == 24, "Incomplete reference-only fit")
    return {"schema": "delta-settings-reference-moments-v1", "scope": "strict_K_reference_only_original_0deg",
            "classes": p["classes"], "seeds": p["seeds"], "shots": 4, "reference_source_count": 24,
            "additional_normal_fit": 0, "calibration_sources_used": 0, "query_sources_used": 0,
            "prediction_arrays_read": 0, "gt_masks_decoded": 0, "new_encoder_forwards": 0,
            "feature_arithmetic": "Deep/mid remain source FP32 units; Delta/QDelta subtract in FP32 exactly as v1, then FP64 moments.",
            "variance_definition": "mean_over_sources(mean_over_kept_tokens(||x||^2)) - ||mean_over_sources(mean_over_kept_tokens(x))||^2",
            "mask_definition": "Unchanged official compute_background_mask(raw_deep, grid, threshold=10, masking_type=True); numpy seed0 each image",
            "official_backbone_sha256": p["official_backbone_sha256"], "q_transform_sha256": p["q_transform"]["sha256"],
            "variance_floor": p["variance_floor"], "groups": groups}


def infer(protocol_path, run):
    started = time.monotonic()
    protocol_path, run = Path(protocol_path).resolve(), Path(run).resolve()
    p = read(protocol_path)
    protocol_hash = sha(protocol_path)
    require(p["status"] == "FROZEN" and p["arms"] == ARMS and p["runner_sha256"] == sha(__file__), "Unfrozen source/protocol")
    require(p["forward_cap"] == 0 and p["cpu_producer_seconds"] == 600 and p["shots"] == 4,
            "Unexpected compute/reference budget")
    require(p["classes"] == ["capsules", "cashew"] and p["seeds"] == [0, 1, 2], "Unexpected pilot scope")
    require(sha(run / "protocol.json") == protocol_hash, "Run protocol differs")
    source, delta_root = Path(p["source_run"]).resolve(), Path(p["delta_run"]).resolve()
    require(len({run, source, delta_root}) == 3, "Run must be separate from both frozen parents")
    for name in ("predictions", "fit.json", "fit_seal.json", "events.jsonl", "execution.json", "prediction_seal.json"):
        require(not (run / name).exists(), "Refusing to overwrite prior output: " + name)

    def guard():
        if time.monotonic() - started > p["cpu_producer_seconds"]:
            raise TimeoutError("CPU producer wall budget exceeded")

    def event(name, **fields):
        with (run / "events.jsonl").open("a") as handle:
            handle.write(json.dumps({"event": name, "elapsed_seconds": time.monotonic() - started,
                                     "unix_time": time.time(), **fields}, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    base_path = Path(__file__).resolve().with_name("run_delta_memory.py")
    base = import_checked(base_path, p["base_runner_sha256"], "_frozen_delta_settings_base")
    official_path = Path(p["official_backbone_path"])
    official = import_checked(official_path, p["official_backbone_sha256"], "_frozen_delta_settings_backbones")
    cohort, banks, features, rows, delta_rows = verify_metadata(p, source, delta_root, guard)
    perm, sign = base.transform(p)
    require(p["q_transform"]["seed"] == 20261103, "Unexpected Q seed")
    for name in ("cohort.json", "feature_manifest.json", "bank_manifest.json"):
        require(not (run / name).exists(), "Refusing to overwrite copied source metadata")
        shutil.copyfile(source / name, run / name)
    event("fit_start", prediction_arrays_read=0)
    fit = fit_references(p, source, cohort, banks, features, official, base, perm, sign, guard)
    save(run / "fit.json", fit)
    fit_hash = sha(run / "fit.json")
    save(run / "fit_seal.json", {"status": "SEALED_REFERENCE_FIT", "protocol_sha256": protocol_hash,
         "fit_sha256": fit_hash, "parent_hashes": p["parent_hashes"], "delta_parent_hashes": p["delta_parent_hashes"],
         "prediction_arrays_read_before_fit_seal": 0, "gt_masks_decoded": 0, "new_encoder_forwards": 0})
    fit_seal_hash = sha(run / "fit_seal.json")
    event("fit_sealed", fit_sha256=fit_hash, fit_seal_sha256=fit_seal_hash, prediction_arrays_read=0)

    # Only after the reference-fit seal may calibration/query NPZ blobs be read.
    guard()
    _, _, checked_rows, _, parent_count = base.verify_parent(p)
    require(checked_rows == rows, "Parent manifest changed after reference fit")
    old_index, delta_index = {identity(r): r for r in rows}, {identity(r): r for r in delta_rows}
    require(len(old_index) == len(delta_index) == 504 and set(old_index) == set(delta_index), "Prediction identities differ")
    for key, row in delta_index.items():
        guard()
        require(sha(child(delta_root / "predictions", row["file"])) == row["sha256"], "Delta prediction hash mismatch")
        for field in ("id", "image", "class_name", "role", "label", "mask", "mask_sha256", "seed", "feature_file"):
            require(row[field] == old_index[key][field], "Parent identity mismatch: " + field)
    save(run / "input_verification.json", {"status": "PASS", "parent_hashes": p["parent_hashes"],
         "delta_parent_hashes": p["delta_parent_hashes"], "parent_artifacts_verified": parent_count,
         "delta_prediction_artifacts_verified": 504, "fit_sha256": fit_hash, "fit_seal_sha256": fit_seal_hash,
         "prediction_arrays_read_before_fit_seal": 0, "gt_masks_decoded": 0, "new_encoder_forwards": 0})
    scale_index = {(g["class_name"], g["seed"]): g["scales"] for g in fit["groups"]}
    pred = run / "predictions"
    pred.mkdir()
    records, parity, costs = [], [], []
    clamp_stats = {k: {"negative_entries_clamped": 0, "maximum_clamp_correction": 0.} for k in ("mid", "shuffled_delta")}
    event("prediction_arrays_start", fit_sha256=fit_hash, fit_seal_sha256=fit_seal_hash)
    for key, row in sorted(old_index.items()):
        guard()
        tick = time.monotonic()
        other = delta_index[key]
        with np.load(child(source / "predictions", row["file"]), allow_pickle=False) as old, \
                np.load(child(delta_root / "predictions", other["file"]), allow_pickle=False) as delta:
            old_grids, old_scores = old["grid_scores"], old["image_scores"]
            delta_grids, delta_scores = delta["grid_scores"], delta["image_scores"]
            keep, native_hw, grid_hw = old["keep"], old["native_hw"], old["grid_hw"]
            require(np.array_equal(old_grids[:2], delta_grids[:2]) and np.array_equal(old_scores[:2], delta_scores[:2]),
                    "Frozen parent baseline arrays disagree")
            for name in ("keep", "native_hw", "grid_hw"):
                require(np.array_equal(old[name], delta[name]), "Parent geometry/mask mismatch")
            require(old_grids.shape == delta_grids.shape == (5, *grid_hw)
                    and old_scores.shape == delta_scores.shape == (5,) and keep.dtype == np.bool_
                    and keep.shape == (int(np.prod(grid_hw)),) and keep.any(), "Invalid parent prediction shape")
            maps, scores, clamps = fuse(old_grids, old_scores, delta_grids, delta_scores, scale_index[key[:2]])
        require(np.all(maps.reshape(9, -1)[:, ~keep] == 0), "Nonzero outside frozen keep mask")
        require(np.array_equal(maps[:2], old_grids[:2]) and np.array_equal(scores[:2], old_scores[:2])
                and np.array_equal(maps[2], delta_grids[3]) and scores[2] == delta_scores[3], "Inherited arms are not exact")
        for branch, info in clamps.items():
            clamp_stats[branch]["negative_entries_clamped"] += info["negative_entries_clamped"]
            clamp_stats[branch]["maximum_clamp_correction"] = max(clamp_stats[branch]["maximum_clamp_correction"], info["maximum_clamp_correction"])
        path = pred / row["file"]
        np.savez_compressed(path, grid_scores=maps, image_scores=scores, native_hw=native_hw, grid_hw=grid_hw, keep=keep)
        records.append({**row, "sha256": sha(path), "parent_prediction_sha256": row["sha256"],
                        "delta_parent_prediction_sha256": other["sha256"]})
        parity.append({"id": row["id"], "class_name": row["class_name"], "seed": row["seed"],
                       "official_grid_error": 0., "official_score_error": 0.,
                       "independent_mean_grid_error": 0., "independent_mean_score_error": 0.,
                       "delta_mean_v1_grid_error": 0., "delta_mean_v1_score_error": 0.})
        costs.append({"id": row["id"], "class_name": row["class_name"], "seed": row["seed"], "role": row["role"],
                      "cpu_recombination_and_write_seconds": time.monotonic() - tick})
        if len(records) % 84 == 0:
            print(json.dumps({"completed": len(records), "total": 504, "seconds": time.monotonic() - started}), flush=True)
    guard()
    require(len(records) == 504, "Incomplete output coverage")
    require(sha(__file__) == p["runner_sha256"] and sha(base_path) == p["base_runner_sha256"]
            and sha(official_path) == p["official_backbone_sha256"], "Source changed during execution")
    require(sha(run / "fit.json") == fit_hash and sha(run / "fit_seal.json") == fit_seal_hash, "Reference fit changed")
    require(sha(protocol_path) == protocol_hash == sha(run / "protocol.json"), "Run protocol changed")
    verify_metadata(p, source, delta_root, guard)
    for name in ("cohort.json", "feature_manifest.json", "bank_manifest.json"):
        require(sha(run / name) == p["parent_hashes"][name], "Copied metadata changed")
    save(pred / "manifest.json", records)
    save(run / "parity.json", parity)
    save(run / "costs.json", costs)
    save(run / "execution.json", {"status": "COMPLETE_PREDICTIONS", "forwards": 0, "training_updates": 0,
         "gt_masks_decoded": 0, "records": 504, "device": "cpu", "cpu_threads": 2,
         "elapsed_seconds": time.monotonic() - started, "fit_sha256": fit_hash, "fit_seal_sha256": fit_seal_hash,
         "reconstruction_clamps": clamp_stats, "note": "Cached-feature/reference-fit and nine-arm recombination; not full method inference latency."})
    event("predictions_sealed", records=504, manifest_sha256=sha(pred / "manifest.json"))
    save(run / "prediction_seal.json", {"protocol_sha256": protocol_hash, "cohort_sha256": sha(run / "cohort.json"),
         "manifest_sha256": sha(pred / "manifest.json"), "feature_manifest_sha256": sha(run / "feature_manifest.json"),
         "bank_manifest_sha256": sha(run / "bank_manifest.json"), "parity_sha256": sha(run / "parity.json"),
         "fit_sha256": fit_hash, "fit_seal_sha256": fit_seal_hash, "events_sha256": sha(run / "events.jsonl"),
         "parent_hashes": p["parent_hashes"], "delta_parent_hashes": p["delta_parent_hashes"],
         "gt_masks_decoded": 0, "new_encoder_forwards": 0})
    print(json.dumps({"status": "SEALED", "records": 504, "new_encoder_forwards": 0, "fit_sha256": fit_hash}), flush=True)


def selftest():
    # Unequal token counts must not make one source dominate the scale fit.
    one, many = np.zeros((1, 384)), np.full((9, 384), 2.)
    a, b = source_moments(one), source_moments(many)
    pooled = equal_source_moments([(a[0], a[1]), (b[0], b[1])])
    require(abs(pooled["variance"] - 384.) < 1e-12, "Equal-source weighting")
    duplicate = source_moments(np.repeat(many, 7, axis=0))
    repeated = equal_source_moments([(a[0], a[1]), (duplicate[0], duplicate[1])])
    require(pooled == repeated, "Duplicating within-source tokens changed its weight")
    scales = get_scales({"deep": 2., "mid": 4., "delta": 1., "shuffled_delta": 2.}, 1e-12)
    require(scales == {"delta": 8., "shuffled_delta": 4., "mid": .5}, "Scale formula")
    d, m, e, q = [np.zeros((10, 20)) for _ in range(4)]
    d.flat[:2], m.flat[4:6], e.flat[2:4], q.flat[6:8] = 1., 1.2, .5, .75
    old = np.stack((d, (d + m) / 2, d, d, d))
    delta = np.stack((d, old[1], e, (d + e) / 2, (d + q) / 2))
    old_scores, delta_scores = np.array([top1(x) for x in old]), np.array([top1(x) for x in delta])
    maps, scores, _ = fuse(old, old_scores, delta, delta_scores, scales)
    require(np.array_equal(maps[2], maps[3]) and np.array_equal(maps[5], maps[6]), "Early/late maps differ")
    require(scores[3] == .75 and scores[2] == .5 and scores[6] > scores[5], "Late-vs-early distinction")
    require(np.array_equal(scores[:2], old_scores[:2]) and scores[2] == delta_scores[3], "Exact inherited scores")
    require(maps.min() >= 0 and maps.max() <= 2 and scores.min() >= 0 and scores.max() <= 2, "Convex fusion range")
    value, clamp = recover_nonnegative(np.array([-1e-13, .2]), "toy")
    require(value[0] == 0 and clamp["negative_entries_clamped"] == 1, "Tiny negative clamp")
    for operation in (lambda: recover_nonnegative(np.array([-1e-8]), "toy"),
                      lambda: get_scales({"deep": 2., "mid": 4., "delta": 0., "shuffled_delta": 2.}, 1e-12)):
        try:
            operation()
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid negative/degenerate input accepted")
    require(top1(np.arange(200)) == 198.5 and top1(np.arange(12)) == 11., "Official full-grid top1 definition")
    print("PASS: equal-source moments, replication invariance, scales, early/late algebra, range, inherited parity, numeric refusal")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("selftest", "infer"))
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    if args.stage == "selftest":
        selftest()
    else:
        if not args.protocol or not args.run:
            parser.error("infer requires --protocol and --run")
        try:
            infer(args.protocol, args.run)
        except Exception as exc:
            if args.run.is_dir() and not (args.run / "failure.json").exists():
                save(args.run / "failure.json", {"status": "FAILED", "error": repr(exc),
                     "traceback": traceback.format_exc(), "new_encoder_forwards": 0,
                     "policy": "Preserve partial outputs and both parents; no automatic retry or parameter change"})
            raise
