#!/usr/bin/env python3
"""Audit sealed Delta-memory predictions using only saved arrays on CPU.

Example: python source/audit_delta_memory.py --run NEW --source-run OLD
         --output NEW/audit_matching --budget-seconds 1200

No producer, encoder, RGB or GT reader is imported. All inputs are hashed before
arithmetic. Eight fixed kept tokens per record use full-bank scipy.cdist in
float64; every image score and both inherited arms are checked in full.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                  "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_variable] = "2"

import numpy as np
from scipy.spatial.distance import cdist


ARMS = ("official", "independent_mean", "delta_only", "delta_mean",
        "shuffled_delta_mean")
TOLERANCE = 2e-5
SCORE_TOLERANCE = 1e-12
PARENT_FILES = ("protocol.json", "cohort.json", "prediction_seal.json",
                "feature_manifest.json", "bank_manifest.json", "parity.json",
                "execution.json", "predictions/manifest.json")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    with Path(path).open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def child(root, relative):
    root = Path(root).resolve()
    result = (root / relative).resolve()
    require(result.is_relative_to(root), f"Artifact path escapes root: {relative}")
    return result


def identity(row):
    return row["class_name"], int(row["seed"]), row["role"], row["id"]


def independent_scores(grids):
    flat = np.asarray(grids, dtype=np.float64).reshape(len(ARMS), -1)
    count = int(flat.shape[1] * .01)
    return flat.max(axis=1) if count == 0 else np.sort(flat, axis=1)[:, -count:].mean(axis=1)


def fixed_tokens(keep):
    kept = np.flatnonzero(keep)
    require(len(kept) >= 8, "Fewer than eight kept tokens")
    ordinals = np.linspace(0, len(kept) - 1, 8, dtype=int)
    return ordinals, kept[ordinals]


def signed_permutation(protocol):
    """Verify the explicit Q and independently regenerate its declared sequence."""
    transform = protocol["q_transform"]
    require(transform["seed"] == 20261103, "Unexpected signed-permutation seed")
    perm, sign = np.asarray(transform["perm"]), np.asarray(transform["sign"])
    require(perm.shape == sign.shape == (384,), "Invalid Q dimensions")
    require(perm.dtype.kind in "iu" and sign.dtype.kind in "iu", "Q entries must be integers")
    require(np.array_equal(np.sort(perm), np.arange(384)), "Q is not a permutation")
    require(np.isin(sign, [-1, 1]).all(), "Invalid Q signs")
    canonical = json.dumps({"perm": transform["perm"], "sign": transform["sign"]},
                           sort_keys=True, separators=(",", ":")).encode()
    require(hashlib.sha256(canonical).hexdigest() == transform["sha256"], "Q hash mismatch")
    rng = np.random.default_rng(20261103)
    expected_perm, expected_sign = rng.permutation(384), rng.choice([-1, 1], size=384)
    require(np.array_equal(perm, expected_perm) and np.array_equal(sign, expected_sign),
            "Explicit Q differs from independently regenerated seed sequence")
    return perm.astype(np.int64), sign.astype(np.float64), transform["sha256"]


def paired_features(path, expected_rows=None):
    with np.load(path, allow_pickle=False) as saved:
        deep, mid = np.asarray(saved["deep"]), np.asarray(saved["mid"])
    require(deep.shape == mid.shape and deep.ndim == 2 and deep.shape[1] == 384
            and len(deep) > 0, "Invalid paired feature shape")
    require(expected_rows is None or len(deep) == expected_rows, "Feature row count mismatch")
    require(np.isfinite(deep).all() and np.isfinite(mid).all(), "Nonfinite features")
    return deep, mid


def audit(run, source_run, output, budget_seconds=1200):
    started = time.monotonic()
    run, source_run, output = (Path(p).resolve() for p in (run, source_run, output))
    require(run != source_run, "New and source runs must differ")
    require(output != run and output != source_run and not output.exists(),
            "Audit requires a fresh output directory")
    output.mkdir(parents=True)
    receipt = {
        "schema": "delta-memory-independent-matching-audit-v1", "status": "RUNNING",
        "audit_script_sha256": sha256(__file__), "run_root": str(run),
        "source_run": str(source_run), "tolerance": TOLERANCE,
        "image_score_tolerance": SCORE_TOLERANCE, "cpu_threads": 2,
        "budget_seconds": budget_seconds, "encoder_forwards": 0,
        "gt_masks_decoded": 0, "rgb_files_read": 0,
        "distance_oracle": "full-bank float64 scipy.cdist sqeuclidean; original layers /2, unnormalized Delta /8",
        "token_rule": "np.linspace(0, nkept-1, 8, dtype=int), flattened kept-token order",
        "feature_files_verified": 0, "bank_files_verified": 0,
        "source_prediction_files_verified": 0, "prediction_files_verified": 0,
        "bank_blocks_verified": 0, "records_audited": 0,
        "sampled_token_occurrences": 0, "all_image_scores_recomputed": 0,
        "old_arm_full_grid_checks": 0, "old_arm_image_score_checks": 0,
        "max_grid_error": {arm: 0.0 for arm in ARMS},
        "max_image_score_error": {arm: 0.0 for arm in ARMS},
        "max_old_arm_grid_error": {arm: 0.0 for arm in ARMS[:2]},
        "max_old_arm_score_error": {arm: 0.0 for arm in ARMS[:2]},
        "max_delta_mean_algebra_error": 0.0,
        "index_checks": {name: {"max_objective_excess": 0.0, "different_from_fp64_argmin": 0,
                                "different_within_objective_tolerance": 0}
                         for name in ("delta", "shuffled_delta")},
        "error_count": 0,
    }
    errors, metadata_hashes = [], {}

    def guard():
        if time.monotonic() - started > budget_seconds:
            raise TimeoutError("Independent audit CPU wall-clock budget exceeded")

    def error(kind, **details):
        receipt["error_count"] += 1
        if len(errors) < 200:
            errors.append(dict(kind=kind, **details))

    def verify(path, expected):
        guard()
        require(sha256(path) == expected, f"Hash mismatch: {path}")
        metadata_hashes[str(path)] = expected

    try:
        protocol, seal = read_json(run / "protocol.json"), read_json(run / "prediction_seal.json")
        require(protocol.get("status") == "FROZEN", "Protocol is not FROZEN")
        require(seal.get("gt_masks_decoded") == 0, "Producer GT-before-seal declaration missing or nonzero")
        require(protocol["arms"] == list(ARMS), "Unexpected arm order")
        require(Path(protocol["source_run"]).resolve() == source_run, "Source-run path differs from protocol")
        require(protocol["auditor_sha256"] == receipt["audit_script_sha256"], "Auditor differs from frozen protocol")
        parents = protocol["parent_hashes"]
        require(set(parents) == set(PARENT_FILES), "Unexpected parent hash contract")
        require(seal["parent_hashes"] == parents, "New seal and protocol disagree about parent inputs")
        verify(run / "protocol.json", seal["protocol_sha256"])
        receipt["prediction_seal_sha256"] = sha256(run / "prediction_seal.json")
        metadata_hashes[str(run / "prediction_seal.json")] = receipt["prediction_seal_sha256"]
        for name, digest in parents.items():
            verify(child(source_run, name), digest)
        receipt["parent_hashes"] = parents
        old_seal = read_json(source_run / "prediction_seal.json")
        for name, key in (("protocol.json", "protocol_sha256"), ("cohort.json", "cohort_sha256"),
                          ("feature_manifest.json", "feature_manifest_sha256"),
                          ("bank_manifest.json", "bank_manifest_sha256"),
                          ("parity.json", "parity_sha256"), ("predictions/manifest.json", "manifest_sha256")):
            require(old_seal[key] == parents[name], f"Parent seal binding mismatch: {name}")
        for name, key in (("cohort.json", "cohort_sha256"),
                          ("feature_manifest.json", "feature_manifest_sha256"),
                          ("bank_manifest.json", "bank_manifest_sha256")):
            require(seal[key] == parents[name], f"Copied source manifest binding differs: {name}")
            verify(run / name, parents[name])
        verify(run / "parity.json", seal["parity_sha256"])
        verify(run / "predictions/manifest.json", seal["manifest_sha256"])
        perm, sign, receipt["q_transform_sha256"] = signed_permutation(protocol)

        features = read_json(source_run / "feature_manifest.json")
        banks = read_json(source_run / "bank_manifest.json")
        old_records = read_json(source_run / "predictions/manifest.json")
        records = read_json(run / "predictions/manifest.json")
        require((len(features), len(banks), len(old_records), len(records)) == (360, 6, 504, 504),
                "Unexpected frozen pilot dimensions")
        for rows, base, counter in (
                (features, source_run, "feature_files_verified"),
                (banks, source_run, "bank_files_verified"),
                (old_records, source_run / "predictions", "source_prediction_files_verified"),
                (records, run / "predictions", "prediction_files_verified")):
            names = set()
            for row in rows:
                guard()
                require(row["file"] not in names, "Duplicate manifest filename")
                names.add(row["file"])
                require(sha256(child(base, row["file"])) == row["sha256"],
                        f"Artifact hash mismatch: {base / row['file']}")
                receipt[counter] += 1
        receipt["all_artifact_hashes_verified_before_arithmetic"] = True

        feature_index = {r["file"]: r for r in features}
        bank_index = {(r["class_name"], int(r["seed"])): r for r in banks}
        previous = {identity(r): r for r in old_records}
        current = {identity(r): r for r in records}
        require(len(bank_index) == 6 and len(previous) == len(current) == 504
                and set(previous) == set(current), "Missing or duplicate record/bank identity")
        by_bank = {}
        for key, row in current.items():
            old = previous[key]
            for field in ("id", "image", "class_name", "role", "label", "mask", "mask_sha256", "seed", "feature_file"):
                require(row[field] == old[field], f"New record differs from frozen source: {field}/{key}")
            require(row["feature_file"] in feature_index, "Unverified query feature path")
            require(key[:2] in bank_index, "Missing bank")
            by_bank.setdefault(key[:2], []).append(row)

        for bank_key, bank_records in sorted(by_bank.items()):
            guard()
            bank = bank_index[bank_key]
            bd0, bm0 = paired_features(child(source_run, bank["file"]), bank["rows"])
            offset = 0
            for block in bank["blocks"]:
                guard()
                require(block["feature_file"] in feature_index, "Unverified bank block feature")
                fd, fm = paired_features(child(source_run, block["feature_file"]))
                end = offset + len(fd)
                require(np.array_equal(bd0[offset:end], fd) and np.array_equal(bm0[offset:end], fm),
                        "Bank block feature pairing/order mismatch")
                offset = end
                receipt["bank_blocks_verified"] += 1
            require(offset == len(bd0), "Bank blocks do not cover full bank")
            bd, bm = np.asarray(bd0, dtype=np.float64), np.asarray(bm0, dtype=np.float64)
            require(np.max(np.abs(np.sum(bd * bd, axis=1) - 1)) < TOLERANCE
                    and np.max(np.abs(np.sum(bm * bm, axis=1) - 1)) < TOLERANCE,
                    "Source bank layer features are not unit-normalized")
            bdelta, bshuffled = bd - bm, bd - bm[:, perm] * sign
            del bd0, bm0, fd, fm

            for row in sorted(bank_records, key=lambda r: (r["role"], r["id"])):
                guard()
                details = {k: row[k] for k in ("class_name", "seed", "role", "id")}
                receipt["last_record"] = details
                with np.load(child(run / "predictions", row["file"]), allow_pickle=False) as saved:
                    grids = np.asarray(saved["grid_scores"], dtype=np.float64)
                    scores = np.asarray(saved["image_scores"], dtype=np.float64)
                    keep = np.asarray(saved["keep"])
                    grid_hw, native_hw = np.asarray(saved["grid_hw"]), np.asarray(saved["native_hw"])
                    indices = {name: np.asarray(saved[name + "_index"])
                               for name in ("delta", "shuffled_delta")}
                require(grid_hw.shape == native_hw.shape == (2,) and grid_hw.dtype.kind in "iu"
                        and native_hw.dtype.kind in "iu" and (grid_hw > 0).all() and (native_hw > 0).all(),
                        "Invalid grid/native geometry")
                require(grids.shape == (5, *grid_hw) and scores.shape == (5,)
                        and keep.dtype.kind == "b" and keep.shape == (int(np.prod(grid_hw)),)
                        and np.isfinite(grids).all() and np.isfinite(scores).all(), "Invalid prediction arrays")
                flat = grids.reshape(5, -1)
                require(all(v.dtype.kind in "iu" and v.shape == (int(keep.sum()),)
                            and (v >= 0).all() and (v < len(bd)).all() for v in indices.values()),
                        "Invalid saved bank indices")
                if np.any(flat[:, ~keep] != 0):
                    error("nonzero_outside_keep", **details)
                if flat.min() < -TOLERANCE or flat.max() > 2 + TOLERANCE:
                    error("score_outside_theoretical_range", minimum=float(flat.min()), maximum=float(flat.max()), **details)
                old = previous[identity(row)]
                with np.load(child(source_run / "predictions", old["file"]), allow_pickle=False) as saved:
                    require(np.array_equal(keep, saved["keep"]) and np.array_equal(grid_hw, saved["grid_hw"])
                            and np.array_equal(native_hw, saved["native_hw"]), "New/source mask or geometry differs")
                    old_grids, old_scores = saved["grid_scores"][:2], saved["image_scores"][:2]
                for index, arm in enumerate(ARMS[:2]):
                    ge = float(np.max(np.abs(grids[index] - old_grids[index])))
                    se = float(abs(scores[index] - old_scores[index]))
                    receipt["max_old_arm_grid_error"][arm] = max(receipt["max_old_arm_grid_error"][arm], ge)
                    receipt["max_old_arm_score_error"][arm] = max(receipt["max_old_arm_score_error"][arm], se)
                    if ge != 0 or se != 0:
                        error("inherited_arm_not_exact", arm=arm, grid_error=ge, score_error=se, **details)
                receipt["old_arm_full_grid_checks"] += 2
                receipt["old_arm_image_score_checks"] += 2
                score_error = np.abs(independent_scores(grids) - scores)
                for index, arm in enumerate(ARMS):
                    value = float(score_error[index])
                    receipt["max_image_score_error"][arm] = max(receipt["max_image_score_error"][arm], value)
                    if value > SCORE_TOLERANCE:
                        error("image_score", arm=arm, error=value, **details)
                receipt["all_image_scores_recomputed"] += 5
                ae = float(np.max(np.abs(flat[3] - (flat[0] + flat[2]) / 2)))
                receipt["max_delta_mean_algebra_error"] = max(receipt["max_delta_mean_algebra_error"], ae)
                if ae > TOLERANCE:
                    error("delta_mean_algebra", error=ae, **details)

                ordinal, tokens = fixed_tokens(keep)
                qd0, qm0 = paired_features(child(source_run, row["feature_file"]), len(keep))
                qd, qm = np.asarray(qd0[tokens], dtype=np.float64), np.asarray(qm0[tokens], dtype=np.float64)
                require(np.max(np.abs(np.sum(qd * qd, axis=1) - 1)) < TOLERANCE
                        and np.max(np.abs(np.sum(qm * qm, axis=1) - 1)) < TOLERANCE,
                        "Sampled query layer features are not unit-normalized")
                dmin = (cdist(qd, bd, metric="sqeuclidean") / 2).min(axis=1)
                mmin = (cdist(qm, bm, metric="sqeuclidean") / 2).min(axis=1)
                objectives = {"delta": cdist(qd - qm, bdelta, metric="sqeuclidean") / 8,
                              "shuffled_delta": cdist(qd - qm[:, perm] * sign, bshuffled, metric="sqeuclidean") / 8}
                guard()
                delta, shuffled = (objectives[name].min(axis=1) for name in ("delta", "shuffled_delta"))
                oracle = np.stack((dmin, (dmin + mmin) / 2, delta,
                                   (dmin + delta) / 2, (dmin + shuffled) / 2))
                grid_error = np.abs(oracle - flat[:, tokens])
                for index, arm in enumerate(ARMS):
                    value = float(grid_error[index].max())
                    receipt["max_grid_error"][arm] = max(receipt["max_grid_error"][arm], value)
                    for position in np.flatnonzero(grid_error[index] > TOLERANCE):
                        error("grid_distance", arm=arm, token=int(tokens[position]),
                              error=float(grid_error[index, position]), **details)
                for name, objective in objectives.items():
                    chosen, best = indices[name][ordinal], objective.argmin(axis=1)
                    positions = np.arange(len(tokens))
                    excess = objective[positions, chosen] - objective[positions, best]
                    stats = receipt["index_checks"][name]
                    stats["max_objective_excess"] = max(stats["max_objective_excess"], float(excess.max()))
                    different = chosen != best
                    stats["different_from_fp64_argmin"] += int(different.sum())
                    stats["different_within_objective_tolerance"] += int(np.sum(different & (excess <= TOLERANCE)))
                    for position in np.flatnonzero(excess > TOLERANCE):
                        error("saved_index_objective", method=name, token=int(tokens[position]),
                              excess=float(excess[position]), saved_index=int(chosen[position]),
                              oracle_index=int(best[position]), **details)
                receipt["sampled_token_occurrences"] += len(tokens)
                receipt["records_audited"] += 1
            del bd, bm, bdelta, bshuffled
        require(receipt["records_audited"] == 504 and receipt["sampled_token_occurrences"] == 4032
                and receipt["bank_blocks_verified"] == 192, "Audit did not cover the complete frozen pilot")
        for path, expected in metadata_hashes.items():
            guard()
            require(sha256(path) == expected, f"Metadata changed during audit: {path}")
        receipt["input_metadata_unchanged"] = True
        guard()
        receipt["status"] = "PASS" if receipt["error_count"] == 0 else "FAIL"
    except Exception as exc:
        receipt["status"] = "BUDGET_EXCEEDED" if isinstance(exc, TimeoutError) else "FAIL"
        error("exception", exception_type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc(limit=5))
    receipt["elapsed_seconds"] = time.monotonic() - started
    receipt["limitations"] = [
        "Full prediction arithmetic is checked; feature-distance oracle covers eight fixed kept tokens per record.",
        "Different argmin indices are accepted only when the saved index objective is within 2e-5 of the FP64 minimum.",
        "No new encoder invocation, GT decoding, pixel metric, calibration fitting, or method selection.",
        "All array hashes are verified before arithmetic; bound input metadata is rehashed at completion.",
    ]
    if errors:
        write_json(output / "errors.json", dict(error_count=receipt["error_count"], recorded_errors=errors, details_capped_at=200))
    write_json(output / "compactreceipt.json", receipt)
    print(json.dumps({key: receipt[key] for key in ("status", "records_audited", "max_grid_error", "error_count", "elapsed_seconds")}), flush=True)
    return receipt["status"] == "PASS"


def selftest():
    """Small independent arithmetic checks; no saved run or model is required."""
    grid = np.arange(1000, dtype=np.float64).reshape(5, 10, 20)
    require(np.array_equal(independent_scores(grid), np.array([198.5, 398.5, 598.5, 798.5, 998.5])),
            "Full-grid top floor-one-percent score")
    require(np.array_equal(independent_scores(np.arange(30).reshape(5, 2, 3)), [5, 11, 17, 23, 29]),
            "Small-grid max fallback")
    keep = np.ones(17, dtype=bool)
    keep[[0, 3, 9]] = False
    ordinal, tokens = fixed_tokens(keep)
    require(np.array_equal(tokens, np.flatnonzero(keep)[ordinal]) and len(tokens) == 8, "Kept ordinal mapping")
    rng = np.random.default_rng(20261103)
    perm, sign = rng.permutation(384), rng.choice([-1, 1], size=384)
    payload = {"perm": perm.tolist(), "sign": sign.tolist()}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    p, s, _ = signed_permutation({"q_transform": {**payload, "seed": 20261103, "sha256": digest}})
    generator = np.random.default_rng(7)
    raw = generator.normal(size=(8, 384))
    raw /= np.linalg.norm(raw, axis=1, keepdims=True)
    qd, qm, bd, bm = raw[:2], raw[2:4], raw[4:6], raw[6:8]
    require(np.allclose(cdist(qm, bm, "sqeuclidean"), cdist(qm[:, p] * s, bm[:, p] * s, "sqeuclidean"), atol=1e-14),
            "Q preserves middle-layer distances")
    for middle_q, middle_b in ((qm, bm), (qm[:, p] * s, bm[:, p] * s)):
        oracle = cdist(qd - middle_q, bd - middle_b, "sqeuclidean") / 8
        for i in range(2):
            for j in range(2):
                a, b = qd[i] - bd[j], middle_q[i] - middle_b[j]
                expanded = (np.dot(a, a) + np.dot(b, b) - 2 * np.dot(a, b)) / 8
                require(abs(oracle[i, j] - expanded) < 1e-14, "Delta cross-term oracle")
    objective = np.array([[.1, .1 + 1e-7, .3]])
    require(objective[0, 1] - objective.min() <= TOLERANCE
            and objective[0, 2] - objective.min() > TOLERANCE, "Near-tie objective criterion")
    print("PASS: top1%, max fallback, kept ordinals, explicit Q, orthogonality, Delta cross-term, near ties")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--source-run", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--budget-seconds", type=int, default=1200)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        selftest()
        raise SystemExit(0)
    if not all((args.run, args.source_run, args.output)):
        parser.error("--run, --source-run and --output are required unless --selftest is used")
    if not 1 <= args.budget_seconds <= 1200:
        parser.error("CPU budget must be in 1..1200 seconds")
    raise SystemExit(0 if audit(args.run, args.source_run, args.output, args.budget_seconds) else 1)
