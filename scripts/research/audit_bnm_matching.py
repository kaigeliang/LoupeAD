#!/usr/bin/env python3
"""Independent CPU audit of sealed BNM features, matches, and image scores.

This module never imports the producer, an encoder, or image/GT readers.  It
uses full-bank scipy.cdist in float64 on eight fixed kept tokens per record.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "2"

import numpy as np
from scipy.spatial.distance import cdist


ARMS = ("official", "independent_mean", "independent_max", "joint_mean", "bnm")
TOLERANCE = 2e-5


def read_json(path):
    return json.loads(Path(path).read_text())


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def child(root, relative):
    root = Path(root).resolve()
    result = (root / relative).resolve()
    if not result.is_relative_to(root):
        raise ValueError(f"Artifact path escapes run directory: {relative}")
    return result


def write_json(path, value):
    with Path(path).open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def independent_scores(grids):
    """Full-grid top floor(1%) mean, independently of official/producer code."""
    flat = np.asarray(grids, dtype=np.float64).reshape(len(ARMS), -1)
    count = int(flat.shape[1] * 0.01)
    if count == 0:
        return flat.max(axis=1)
    return np.sort(flat, axis=1)[:, -count:].mean(axis=1)


def fixed_tokens(keep):
    kept = np.flatnonzero(keep)
    if not len(kept):
        raise ValueError("No kept tokens")
    ordinals = np.linspace(0, len(kept) - 1, 8, dtype=int)
    return ordinals, kept[ordinals]


def summarize(values):
    x = np.asarray(values, dtype=np.float64)
    if not len(x):
        return {"count": 0}
    return {"count": int(x.size), "mean": float(x.mean()),
            "median": float(np.median(x)), "min": float(x.min()),
            "max": float(x.max()), "q95": float(np.quantile(x, .95)),
            "fraction_above_match_tolerance": float(np.mean(x > TOLERANCE))}


def audit(run, output, budget_seconds=600):
    started = time.monotonic()
    run, output = Path(run).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError("Audit output already exists; use a fresh directory")
    output.mkdir(parents=True)
    receipt = {
        "schema": "bnm-independent-matching-audit-v1",
        "status": "RUNNING", "audit_script_sha256": sha256(__file__),
        "run_root": str(run), "tolerance": TOLERANCE,
        "cpu_threads": 2, "budget_seconds": budget_seconds,
        "encoder_forwards": 0, "gt_masks_decoded": 0,
        "distance_oracle": "scipy.spatial.distance.cdist sqeuclidean float64 / 2; full bank",
        "token_rule": "np.linspace(0, nkept-1, 8, dtype=int), in flattened kept-token order",
        "feature_files_verified": 0, "bank_files_verified": 0,
        "prediction_files_verified": 0, "bank_blocks_verified": 0,
        "records_audited": 0, "sampled_token_occurrences": 0,
        "all_image_scores_recomputed": 0,
        "max_grid_error": {arm: 0.0 for arm in ARMS},
        "max_image_score_error": {arm: 0.0 for arm in ARMS},
        "max_saved_bnm_objective_excess": 0.0,
        "saved_index_differs_from_float64_argmin": 0,
        "different_index_within_objective_tolerance": 0,
        "active_mid_disagreements": 0,
        "active_mid_disagreements_outside_tolerance": 0,
        "error_count": 0,
    }
    errors = []
    diagnostics = {}

    def guard():
        if time.monotonic() - started > budget_seconds:
            raise TimeoutError("Independent audit CPU wall-clock budget exceeded")

    def error(kind, **details):
        receipt["error_count"] += 1
        if len(errors) < 200:
            errors.append({"kind": kind, **details})

    try:
        seal_path = run / "prediction_seal.json"
        seal = read_json(seal_path)
        manifests = {
            "features": (run / "feature_manifest.json", "feature_manifest_sha256"),
            "banks": (run / "bank_manifest.json", "bank_manifest_sha256"),
            "predictions": (run / "predictions/manifest.json", "manifest_sha256"),
        }
        loaded = {}
        receipt["prediction_seal_sha256"] = sha256(seal_path)
        receipt["manifest_sha256"] = {}
        for name, (path, seal_key) in manifests.items():
            guard()
            digest = sha256(path)
            if digest != seal[seal_key]:
                raise ValueError(f"Sealed {name} manifest hash mismatch")
            receipt["manifest_sha256"][name] = digest
            loaded[name] = read_json(path)

        # Verify every file before reading numerical arrays or reporting results.
        for name in ("features", "banks", "predictions"):
            base = run / "predictions" if name == "predictions" else run
            field = {"features": "feature_files_verified", "banks": "bank_files_verified",
                     "predictions": "prediction_files_verified"}[name]
            paths = set()
            for row in loaded[name]:
                guard()
                file = row["file"]
                if file in paths:
                    raise ValueError(f"Duplicate file in {name} manifest: {file}")
                paths.add(file)
                if sha256(child(base, file)) != row["sha256"]:
                    raise ValueError(f"Artifact hash mismatch: {name}/{file}")
                receipt[field] += 1
        receipt["all_artifact_hashes_verified_before_arithmetic"] = True
        feature_index = {row["file"]: row for row in loaded["features"]}
        bank_index = {}
        for row in loaded["banks"]:
            key = (row["class_name"], int(row["seed"]))
            if key in bank_index:
                raise ValueError(f"Duplicate bank identity: {key}")
            bank_index[key] = row
        records_by_bank = {}
        identities = set()
        for row in loaded["predictions"]:
            key = (row["class_name"], int(row["seed"]))
            identity = (*key, row["role"], row["id"])
            if identity in identities or key not in bank_index:
                raise ValueError(f"Duplicate prediction or missing bank: {identity}")
            identities.add(identity)
            if row["feature_file"] not in feature_index:
                raise ValueError("Prediction feature file is not in verified manifest")
            records_by_bank.setdefault(key, []).append(row)

        for bank_key, records in sorted(records_by_bank.items()):
            guard()
            bank_row = bank_index[bank_key]
            with np.load(child(run, bank_row["file"]), allow_pickle=False) as saved:
                raw_bd, raw_bm = saved["deep"], saved["mid"]
            if (raw_bd.shape != raw_bm.shape or raw_bd.ndim != 2
                    or len(raw_bd) != bank_row["rows"] or not len(raw_bd)
                    or not np.isfinite(raw_bd).all() or not np.isfinite(raw_bm).all()):
                raise ValueError(f"Invalid paired bank shape/data: {bank_key}")
            # Independently establish the paired-token block order from features.
            offset = 0
            for block in bank_row["blocks"]:
                guard()
                relative = block["feature_file"]
                if relative not in feature_index:
                    raise ValueError("Bank block feature is not in verified manifest")
                with np.load(child(run, relative), allow_pickle=False) as saved:
                    fd, fm = saved["deep"], saved["mid"]
                end = offset + len(fd)
                if (fd.shape != fm.shape or not np.array_equal(raw_bd[offset:end], fd)
                        or not np.array_equal(raw_bm[offset:end], fm)):
                    raise ValueError(f"Bank feature pairing/order mismatch: {bank_key}/{offset}")
                offset = end
                receipt["bank_blocks_verified"] += 1
            if offset != len(raw_bd):
                raise ValueError("Bank block sizes do not cover the full bank")
            bd = np.ascontiguousarray(raw_bd, dtype=np.float64)
            bm = np.ascontiguousarray(raw_bm, dtype=np.float64)
            del raw_bd, raw_bm

            for row in sorted(records, key=lambda r: (r["role"], r["id"])):
                guard()
                receipt["last_record"] = {k: row[k] for k in ("class_name", "seed", "role", "id")}
                with np.load(child(run / "predictions", row["file"]), allow_pickle=False) as saved:
                    grids = np.asarray(saved["grid_scores"], dtype=np.float64)
                    saved_scores = np.asarray(saved["image_scores"], dtype=np.float64)
                    keep = np.asarray(saved["keep"], dtype=bool).ravel()
                    saved_indices = np.asarray(saved["bnm_index"], dtype=np.int64)
                    saved_active = np.asarray(saved["bnm_active_mid"], dtype=bool)
                    grid_hw = tuple(int(v) for v in saved["grid_hw"])
                if (grids.shape != (len(ARMS), *grid_hw) or saved_scores.shape != (len(ARMS),)
                        or keep.shape != (int(np.prod(grid_hw)),)
                        or saved_indices.shape != (int(keep.sum()),)
                        or saved_active.shape != saved_indices.shape
                        or not np.isfinite(grids).all() or not np.isfinite(saved_scores).all()):
                    raise ValueError(f"Invalid prediction arrays: {row['id']}")
                flat = grids.reshape(len(ARMS), -1)
                if np.any(flat[:, ~keep] != 0):
                    error("nonzero_outside_keep_mask", **receipt["last_record"])
                rescored = independent_scores(grids)
                score_errors = np.abs(rescored - saved_scores)
                for i, arm in enumerate(ARMS):
                    receipt["max_image_score_error"][arm] = max(
                        receipt["max_image_score_error"][arm], float(score_errors[i]))
                    if score_errors[i] > 1e-12:
                        error("image_score", arm=arm, error=float(score_errors[i]), **receipt["last_record"])
                receipt["all_image_scores_recomputed"] += len(ARMS)
                ordinals, token_indices = fixed_tokens(keep)
                with np.load(child(run, row["feature_file"]), allow_pickle=False) as saved:
                    qd, qm = saved["deep"], saved["mid"]
                if qd.shape != qm.shape or qd.shape != (len(keep), bd.shape[1]):
                    raise ValueError("Query and paired bank feature shapes disagree")
                dd = cdist(np.asarray(qd[token_indices], dtype=np.float64), bd, metric="sqeuclidean") / 2
                dm = cdist(np.asarray(qm[token_indices], dtype=np.float64), bm, metric="sqeuclidean") / 2
                guard()
                dmin, mmin = dd.min(axis=1), dm.min(axis=1)
                paired_objective = np.maximum(dd, dm)
                oracle_index = paired_objective.argmin(axis=1)
                bnm = paired_objective[np.arange(len(ordinals)), oracle_index]
                independent_max = np.maximum(dmin, mmin)
                oracle = np.stack((dmin, (dmin + mmin) / 2, independent_max,
                                   ((dd + dm) / 2).min(axis=1), bnm))
                grid_errors = np.abs(oracle - flat[:, token_indices])
                for i, arm in enumerate(ARMS):
                    maximum = float(grid_errors[i].max())
                    receipt["max_grid_error"][arm] = max(receipt["max_grid_error"][arm], maximum)
                    for position in np.flatnonzero(grid_errors[i] > TOLERANCE):
                        error("grid_distance", arm=arm, token=int(token_indices[position]),
                              error=float(grid_errors[i, position]), **receipt["last_record"])
                chosen = saved_indices[ordinals]
                if np.any(chosen < 0) or np.any(chosen >= len(bd)):
                    raise ValueError("Saved BNM bank index is out of bounds")
                positions = np.arange(len(ordinals))
                saved_dd, saved_dm = dd[positions, chosen], dm[positions, chosen]
                excess = np.maximum(saved_dd, saved_dm) - bnm
                receipt["max_saved_bnm_objective_excess"] = max(
                    receipt["max_saved_bnm_objective_excess"], float(excess.max()))
                different = chosen != oracle_index
                receipt["saved_index_differs_from_float64_argmin"] += int(different.sum())
                receipt["different_index_within_objective_tolerance"] += int(
                    np.count_nonzero(different & (excess <= TOLERANCE)))
                for position in np.flatnonzero(excess > TOLERANCE):
                    error("saved_bnm_index_objective", token=int(token_indices[position]),
                          excess=float(excess[position]), saved_index=int(chosen[position]),
                          oracle_index=int(oracle_index[position]), **receipt["last_record"])
                active64 = saved_dm >= saved_dd
                mismatch = active64 != saved_active[ordinals]
                material = mismatch & (np.abs(saved_dm - saved_dd) > TOLERANCE)
                receipt["active_mid_disagreements"] += int(mismatch.sum())
                receipt["active_mid_disagreements_outside_tolerance"] += int(material.sum())
                for position in np.flatnonzero(material):
                    error("active_mid", token=int(token_indices[position]),
                          margin=float(saved_dm[position] - saved_dd[position]), **receipt["last_record"])

                if row["role"] == "cal" and row["label"] == 0:
                    role = "calibration_normal"
                elif row["role"] == "query" and row["label"] in (0, 1):
                    role = "query_anomaly" if row["label"] else "query_normal"
                else:
                    raise ValueError("Unexpected diagnostic role/label")
                group = diagnostics.setdefault(f"{row['class_name']}/{role}",
                    {"records": 0, "gaps": [], "active_mid_saved_match": [], "active_mid_oracle_match": [],
                     "saved_all_kept_mid_fraction": []})
                group["records"] += 1
                group["gaps"].extend((bnm - independent_max).tolist())
                group["active_mid_saved_match"].extend(active64.tolist())
                group["active_mid_oracle_match"].extend((dm[positions, oracle_index] >= dd[positions, oracle_index]).tolist())
                group["saved_all_kept_mid_fraction"].append(float(saved_active.mean()))
                receipt["records_audited"] += 1
                receipt["sampled_token_occurrences"] += len(ordinals)
            del bd, bm
        guard()
        if receipt["records_audited"] != len(loaded["predictions"]):
            raise ValueError("Not all prediction records were audited")
        receipt["status"] = "PASS" if receipt["error_count"] == 0 else "FAIL"
    except Exception as exc:
        receipt["status"] = "BUDGET_EXCEEDED" if isinstance(exc, TimeoutError) else "FAIL"
        error("exception", exception_type=type(exc).__name__, message=str(exc),
              traceback=traceback.format_exc(limit=5))
    receipt["elapsed_seconds"] = time.monotonic() - started
    receipt["diagnostics"] = {}
    for name, group in diagnostics.items():
        receipt["diagnostics"][name] = {
            "records": group["records"], "bnm_minus_independent_max": summarize(group["gaps"]),
            "float64_active_mid_fraction_at_saved_match": float(np.mean(group["active_mid_saved_match"])),
            "float64_active_mid_fraction_at_oracle_match": float(np.mean(group["active_mid_oracle_match"])),
            "producer_all_kept_active_mid_fraction_mean": float(np.mean(group["saved_all_kept_mid_fraction"])),
        }
    receipt["diagnostic_scope"] = (
        "Eight fixed kept tokens per source/reference-seed; repeated sources across seeds are not independent. "
        "Normal/anomaly labels only stratify diagnostics. No GT pixels, threshold selection, or causal claim. "
        "Producer all-kept dominance is descriptive; only the fixed sampled tokens are independently recomputed.")
    if errors:
        write_json(output / "errors.json", {"error_count": receipt["error_count"],
                   "recorded_errors": errors, "details_capped_at": 200})
    write_json(output / "compactreceipt.json", receipt)
    print(json.dumps({"status": receipt["status"], "records_audited": receipt["records_audited"],
                      "max_grid_error": receipt["max_grid_error"], "error_count": receipt["error_count"],
                      "elapsed_seconds": receipt["elapsed_seconds"]}), flush=True)
    return receipt["status"] == "PASS"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget-seconds", type=int, default=600)
    args = parser.parse_args()
    if args.budget_seconds <= 0 or args.budget_seconds > 600:
        parser.error("CPU budget must be in 1..600 seconds")
    raise SystemExit(0 if audit(args.run, args.output, args.budget_seconds) else 1)
