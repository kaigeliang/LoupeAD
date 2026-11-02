#!/usr/bin/env python3
"""Independent CPU audit for the frozen fixed-normal-KV pilot.

No producer, encoder, or evaluator algorithms are imported.  The prediction
stage checks saved unit features against full-bank FP64 distances and recomputes
every image score.  The metrics stage uses integer rank wins and source-index
bootstrap resampling; it never reads RGB images or ground-truth masks.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time
import traceback

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "2"
import numpy as np

ARMS = ["official", "independent_mean", "self_only", "shuffled_value", "normal_context"]
NEW_ARMS = ARMS[2:]
CANDIDATE = "normal_context"
CONTROLS = ["official", "self_only", "shuffled_value"]
PARENT_FILES = {"protocol.json", "cohort.json", "prediction_seal.json", "feature_manifest.json",
                "bank_manifest.json", "parity.json", "execution.json", "predictions/manifest.json"}
DISTANCE_TOLERANCE = 2e-5
SCALAR_TOLERANCE = 2e-12
UNIT_TOLERANCE = 2e-5


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def write(path, value):
    with Path(path).open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def child(root, relative):
    root = Path(root).resolve()
    target = (root / relative).resolve()
    require(not Path(relative).is_absolute() and target.is_relative_to(root), "Path escaped input root")
    return target


def identity(row):
    return row["class_name"], int(row["seed"]), row["role"], row["id"]


class Checks:
    def __init__(self, seconds=1200):
        self.started, self.seconds = time.monotonic(), seconds
        self.count, self.max_error = 0, 0.0
        self.tracked = {}
        self.max_errors = {}

    def guard(self):
        require(time.monotonic() - self.started <= self.seconds, "AUDIT_WALL_BUDGET")

    def equal(self, actual, expected, name):
        require(actual == expected, name + ": mismatch")
        self.count += 1

    def exact(self, actual, expected, name):
        require(np.array_equal(actual, expected), name + ": arrays differ")
        self.count += 1

    def close(self, actual, expected, name, tolerance=SCALAR_TOLERANCE, family="scalar"):
        actual, expected = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
        require(actual.shape == expected.shape and actual.size > 0
                and np.isfinite(actual).all() and np.isfinite(expected).all(), name + ": invalid arrays")
        error = float(np.max(np.abs(actual - expected)))
        require(error <= tolerance, f"{name}: maximum error {error:.17g} > {tolerance:.17g}")
        self.max_error = max(self.max_error, error)
        self.max_errors[family] = max(self.max_errors.get(family, 0.0), error)
        self.count += 1

    def verify(self, path, expected):
        self.guard()
        self.equal(sha(path), expected, "SHA " + str(path))
        self.tracked[str(Path(path).resolve())] = expected

    def unchanged(self):
        for path, expected in self.tracked.items():
            self.guard()
            self.equal(sha(path), expected, "unchanged " + path)


def top1(grid):
    values = np.asarray(grid, dtype=np.float64).ravel()
    require(values.size > 0 and np.isfinite(values).all(), "Invalid top1 input")
    return float(np.sort(values)[-max(1, int(.01 * len(values))):].mean())


def quantile(values, probability):
    ordered = sorted(float(value) for value in values)
    require(ordered and all(math.isfinite(value) for value in ordered), "Invalid quantile")
    require(0 <= probability <= 1, "Invalid quantile probability")
    position = (len(ordered) - 1) * probability
    lo, hi = math.floor(position), math.ceil(position)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def twice_wins(positive, negative):
    a, b = np.asarray(positive)[:, None], np.asarray(negative)[None, :]
    return 2 * (a > b).astype(np.int64) + (a == b).astype(np.int64)


def average_precision(scores, labels):
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    total, found, seen, start = sum(labels), 0, 0, 0
    require(total > 0, "No positives for AP")
    terms = []
    while start < len(order):
        end = start + 1
        while end < len(order) and scores[order[end]] == scores[order[start]]:
            end += 1
        gained = sum(labels[order[i]] for i in range(start, end))
        found, seen = found + gained, seen + end - start
        terms.append(gained * found / seen)
        start = end
    return math.fsum(terms) / total


def read_prediction(path):
    with np.load(path, allow_pickle=False) as saved:
        arrays = {key: saved[key].copy() for key in ("grid_scores", "image_scores", "grid_hw", "native_hw", "keep")}
    grid, native, keep = arrays["grid_hw"], arrays["native_hw"], arrays["keep"]
    require(grid.shape == native.shape == (2,) and grid.dtype.kind in "iu" and native.dtype.kind in "iu"
            and (grid > 0).all() and (native > 0).all(), "Invalid saved geometry")
    require(arrays["grid_scores"].shape == (5, *grid) and arrays["image_scores"].shape == (5,), "Invalid prediction shape")
    require(keep.dtype == np.bool_ and keep.shape == (int(np.prod(grid)),) and keep.any(), "Invalid keep mask")
    for key in ("grid_scores", "image_scores"):
        require(arrays[key].dtype == np.float64 and np.isfinite(arrays[key]).all(), "Invalid prediction dtype or values")
        require(arrays[key].min() >= 0 and arrays[key].max() <= 2, "Prediction outside [0,2]")
    require(np.count_nonzero(arrays["grid_scores"].reshape(5, -1)[:, ~keep]) == 0, "Nonzero masked score")
    return arrays


def read_unit(path, check):
    with np.load(path, allow_pickle=False) as saved:
        unit, raw = saved["unit"].copy(), saved["raw"].copy()
    require(unit.dtype == raw.dtype == np.float32 and unit.ndim == 2 and unit.shape[1] == 384
            and unit.shape == raw.shape and len(unit) > 0, "Invalid feature shape or dtype")
    require(np.isfinite(unit).all() and np.isfinite(raw).all(), "Nonfinite feature")
    norms = np.linalg.norm(raw.astype(np.float64), axis=1, keepdims=True)
    require((norms > 0).all(), "Zero raw feature norm")
    check.close(np.linalg.norm(unit.astype(np.float64), axis=1), np.ones(len(unit)),
                "unit feature norms", UNIT_TOLERANCE, "unit")
    check.close(unit, raw.astype(np.float64) / norms, "raw-to-unit features", UNIT_TOLERANCE, "unit")
    return unit


def independent_nearest(query, bank):
    from scipy.spatial.distance import cdist
    query, bank = np.asarray(query, dtype=np.float64), np.asarray(bank, dtype=np.float64)
    require(query.ndim == bank.ndim == 2 and query.shape[1] == bank.shape[1] and len(bank) > 0,
            "Invalid independent distance input")
    # Direct coordinate differences in scipy, not the producer's dot-product identity.
    distances = cdist(query, bank, metric="sqeuclidean") / 2
    return distances.min(axis=1), distances.argmin(axis=1)


def bootstrap(index, protocol, saved, check):
    repeats, seed = 2000, 20261102
    check.equal(protocol["bootstrap_repeats"], repeats, "bootstrap repeats")
    check.equal(protocol["bootstrap_seed"], seed, "bootstrap seed")
    check.equal(saved["repeats"], repeats, "saved bootstrap repeats")
    check.equal(saved["rng_seed"], seed, "saved bootstrap RNG")
    check.equal(saved["candidate"], CANDIDATE, "bootstrap candidate")
    check.equal(saved["controls"], CONTROLS, "bootstrap controls")
    rng = np.random.default_rng(seed)
    totals = np.zeros((4, repeats, len(ARMS)), dtype=np.int64)
    points = np.zeros((4, len(ARMS)), dtype=np.int64)
    for cls in protocol["classes"]:
        ids = sorted({key[3] for key in index if key[0] == cls})
        positive = [i for i in ids if index[cls, 0, ARMS[0], i]["label"] == 1]
        negative = [i for i in ids if index[cls, 0, ARMS[0], i]["label"] == 0]
        require(len(positive) == len(negative) == 32, "Bootstrap class label counts")
        ps = np.stack([rng.integers(32, size=32) for _ in range(repeats)])
        ns = np.stack([rng.integers(32, size=32) for _ in range(repeats)])
        for ai, arm in enumerate(ARMS):
            check.guard()
            wins = np.zeros((32, 32), dtype=np.int64)
            fp, fn = np.zeros(32, dtype=np.int64), np.zeros(32, dtype=np.int64)
            for reference_seed in protocol["seeds"]:
                pos = [index[cls, reference_seed, arm, source] for source in positive]
                neg = [index[cls, reference_seed, arm, source] for source in negative]
                wins += twice_wins([row["image_score"] for row in pos], [row["image_score"] for row in neg])
                fp += [int(row["image_alarm"]) for row in neg]
                fn += [int(not row["image_alarm"]) for row in pos]
                positive_scores = np.array([row["image_score"] for row in pos])
                negative_scores = np.array([row["image_score"] for row in neg])
                cutoff = np.sort(negative_scores)[-2]
                points[3, ai] += int(np.count_nonzero(positive_scores > cutoff))
                cutoffs = np.partition(negative_scores[ns], 30, axis=1)[:, 30]
                totals[3, :, ai] += np.count_nonzero(positive_scores[ps] > cutoffs[:, None], axis=1)
            points[:3, ai] += [int(wins.sum()), int(fp.sum()), int(fn.sum())]
            for b in range(repeats):
                totals[0, b, ai] += int(wins[np.ix_(ps[b], ns[b])].sum())
            totals[1, :, ai] += fp[ns].sum(axis=1)
            totals[2, :, ai] += fn[ps].sum(axis=1)
    denominators = np.array([2 * 3 * 32 * 32 * 2, 2 * 3 * 32, 2 * 3 * 32, 2 * 3 * 32])
    expected_keys = {CANDIDATE + "_minus_" + arm for arm in CONTROLS}
    check.equal(set(saved["contrasts"]), expected_keys, "primary contrast identities")
    confidence, tail = 1 - .05 / len(CONTROLS), .05 / (2 * len(CONTROLS))
    check.close(saved["familywise_interval_confidence"], confidence, "familywise confidence")
    result = {}
    for control in CONTROLS:
        name = CANDIDATE + "_minus_" + control
        ci, bi = ARMS.index(CANDIDATE), ARMS.index(control)
        draws = (totals[:, :, ci] - totals[:, :, bi]) / denominators[:, None]
        point = (points[:, ci] - points[:, bi]) / denominators
        target = saved["contrasts"][name]
        value = {"image_auroc_delta": float(point[0]), "ci95": [quantile(draws[0], q) for q in (.025, .975)],
                 "ci_familywise_bonferroni": [quantile(draws[0], q) for q in (tail, 1 - tail)],
                 "familywise_interval_confidence": confidence,
                 "image_fpr": {"delta": float(point[1]), "ci95": [quantile(draws[1], q) for q in (.025, .975)]},
                 "image_fnr": {"delta": float(point[2]), "ci95": [quantile(draws[2], q) for q in (.025, .975)]},
                 "image_recall_at_fpr_le_0_05": {"delta": float(point[3]),
                     "ci95": [quantile(draws[3], q) for q in (.025, .975)],
                     "ci_familywise_bonferroni": [quantile(draws[3], q) for q in (tail, 1-tail)]}}
        for field in ("image_auroc_delta", "ci95", "ci_familywise_bonferroni"):
            check.close(value[field], target[field], name + "/" + field)
        for field in ("image_fpr", "image_fnr"):
            for sub in ("delta", "ci95"):
                check.close(value[field][sub], target[field][sub], name + "/" + field + "/" + sub)
        for sub in ("delta", "ci95", "ci_familywise_bonferroni"):
            field = "image_recall_at_fpr_le_0_05"
            check.close(value[field][sub], target[field][sub], name + "/" + field + "/" + sub)
        lower = float(np.mean(draws[0] > SCALAR_TOLERANCE))
        upper = float(np.mean(draws[0] >= -SCALAR_TOLERANCE))
        reported = target["bootstrap_positive_fraction_descriptive"]
        require(lower - 1e-12 <= reported <= upper + 1e-12, "Bootstrap positive fraction differs away from zero ties")
        value["exact_integer_positive_fraction"] = float(np.mean(draws[0] > 0))
        value["reported_positive_fraction"] = reported
        value["zero_boundary_bounds"] = [lower, upper]
        result[name] = value
    return {"repeats": repeats, "seed": seed, "contrasts": result,
            "method": "direct source-index resampling with integer doubled rank wins"}


def low_fpr(labels, scores):
    # At most floor(Nnegative / 20) normal scores may be strictly exceeded.
    # The next descending normal order statistic is the boundary; ties must
    # remain excluded. This independently reproduces grouped ROC endpoints.
    labels, scores = np.asarray(labels, dtype=np.int64), np.asarray(scores, dtype=np.float64)
    require(labels.shape == scores.shape and set(labels.tolist()) == {0, 1}, "Invalid low-FPR input")
    positives, negatives = int(labels.sum()), int((labels == 0).sum())
    cutoff = np.sort(scores[labels == 0])[-(negatives // 20 + 1)]
    return float(np.count_nonzero(scores[labels == 1] > cutoff) / positives), float(np.count_nonzero(scores[labels == 0] > cutoff) / negatives)


def metric_audit(run, protocol, seal, source, cohort, rows, check, output):
    evaluation = run / "evaluation"
    receipt = read(evaluation / "receipt.json")
    check.equal(receipt["status"], "COMPLETE", "evaluation status")
    check.equal(receipt["evaluator_sha256"], protocol["evaluator_sha256"], "evaluator binding")
    check.equal(receipt["primary_candidate"], CANDIDATE, "evaluated candidate")
    check.equal(receipt["primary_controls"], CONTROLS, "evaluated controls")
    check.equal(receipt["input_binding"]["protocol_sha256"], seal["protocol_sha256"], "evaluated protocol")
    check.equal(receipt["input_binding"]["seal_sha256"], sha(run / "prediction_seal.json"), "evaluated seal")
    check.equal(receipt["input_binding"]["parent_hashes_verified"], protocol["parent_hashes"], "evaluated parent bindings")
    check.verify(evaluation / "receipt.json", sha(evaluation / "receipt.json"))
    for name in ("per_image.csv", "calibration_scores.json", "metrics.json", "summary.json", "paired_bootstrap.json"):
        check.verify(evaluation / name, receipt["outputs"][name])
    with (evaluation / "per_image.csv").open(newline="") as handle:
        images = list(csv.DictReader(handle))
    calibration = read(evaluation / "calibration_scores.json")
    check.equal(len(images), 384 * len(ARMS), "query metric rows")
    check.equal(len(calibration), 120 * len(ARMS), "calibration metric rows")
    for row in images:
        row["seed"], row["label"] = int(row["seed"]), int(row["label"])
        row["image_score"] = float(row["image_score"])
        require(row["image_alarm"] in ("True", "False"), "Invalid saved alarm")
        row["image_alarm"] = row["image_alarm"] == "True"
    def key(row):
        return row["class_name"], int(row["seed"]), row["arm"], row["id"]
    image_index, cal_index = {key(row): row for row in images}, {key(row): row for row in calibration}
    check.equal(len(image_index), len(images), "unique query metric keys")
    check.equal(len(cal_index), len(calibration), "unique calibration metric keys")
    source_index = {sample["id"]: sample for sample in cohort["samples"]}
    for row in rows:
        check.guard()
        with np.load(child(run / "predictions", row["file"]), allow_pickle=False) as saved:
            scores = saved["image_scores"].copy()
        require(scores.shape == (5,) and np.isfinite(scores).all(), "Invalid image score payload")
        index = cal_index if row["role"] == "cal" else image_index
        for ai, arm in enumerate(ARMS):
            item = index[row["class_name"], row["seed"], arm, row["id"]]
            check.close(float(item["image_score"]), scores[ai], "saved metric score")
            if row["role"] == "query":
                check.equal(item["label"], source_index[row["id"]]["label"], "metric label")
    reported_rows = read(evaluation / "metrics.json")
    reported = {(row["class_name"], row["seed"], row["arm"]): row for row in reported_rows}
    check.equal(len(reported), 30, "unique metric groups")
    check.equal(len(reported_rows), 30, "metric group rows")
    recomputed = {}
    for cls in protocol["classes"]:
        normal_ids = sorted(sample["id"] for sample in cohort["samples"] if sample["class_name"] == cls and sample["role"] == "cal")
        query_ids = sorted(sample["id"] for sample in cohort["samples"] if sample["class_name"] == cls and sample["role"] == "query")
        check.equal((len(normal_ids), len(query_ids)), (20, 64), "source cohort counts")
        for reference_seed in protocol["seeds"]:
            for arm in ARMS:
                group = cls, reference_seed, arm
                threshold = quantile([cal_index[group + (i,)]["image_score"] for i in normal_ids], .95)
                for source_id in normal_ids:
                    check.close(cal_index[group + (source_id,)]["image_threshold_cal20_q95_linear"], threshold, "calibration threshold")
                items = [image_index[group + (i,)] for i in query_ids]
                for item in items:
                    check.close(item["image_threshold_cal20_q95_linear"], threshold, "query threshold")
                    check.equal(item["image_alarm"], item["image_score"] > threshold, "strict threshold decision")
                positive, negative = ([item for item in items if item["label"] == label] for label in (1, 0))
                check.equal((len(positive), len(negative)), (32, 32), "query strata counts")
                tp, fp = sum(item["image_alarm"] for item in positive), sum(item["image_alarm"] for item in negative)
                labels, scores = [item["label"] for item in items], [item["image_score"] for item in items]
                recall_low, actual_low_fpr = low_fpr(labels, scores)
                values = {"image_auroc": int(twice_wins([item["image_score"] for item in positive],
                                                       [item["image_score"] for item in negative]).sum()) / 2048,
                          "image_ap": average_precision(scores, labels),
                          "image_tp": tp, "image_fn": 32 - tp, "image_fp": fp, "image_tn": 32 - fp,
                          "image_recall": tp / 32, "image_fpr": fp / 32, "image_fnr": (32 - tp) / 32,
                          "image_threshold_cal20_q95_linear": threshold,
                          "image_recall_at_fpr_le_0_05": recall_low,
                          "low_fpr_roc_actual_fpr": actual_low_fpr}
                for field, value in values.items():
                    check.close(value, reported[group][field], "metric " + field)
                recomputed[group] = values
    summary = read(evaluation / "summary.json")
    check.equal(summary["candidate"], CANDIDATE, "summary candidate")
    check.equal(summary["controls"], CONTROLS, "summary controls")
    for arm in ARMS:
        target = summary["arms"][arm]
        for field in ("image_auroc", "image_ap", "image_recall", "image_fpr", "image_fnr", "image_recall_at_fpr_le_0_05"):
            values = [math.fsum(recomputed[cls, seed, arm][field] for cls in protocol["classes"]) / 2 for seed in protocol["seeds"]]
            for seed, value in zip(protocol["seeds"], values):
                check.close(value, target["per_seed_class_macro"][str(seed)][field], "seed macro")
            check.close(statistics.mean(values), target["macro"][field]["mean"], "macro mean")
            check.close(statistics.stdev(values), target["macro"][field]["std_across_reference_seeds_ddof1"], "reference seed SD")
        for field in ("image_tp", "image_fn", "image_fp", "image_tn"):
            check.equal(sum(recomputed[cls, seed, arm][field] for cls in protocol["classes"] for seed in protocol["seeds"]),
                        target["pooled_repeated_seed_counts"][field], "pooled image count " + field)
    changes = {}
    for control in ARMS[:-1]:
        counts = dict(image_fn_rescued=0, image_fn_added=0, image_fp_removed=0, image_fp_added=0)
        for item in images:
            if item["arm"] != CANDIDATE:
                continue
            other = image_index[item["class_name"], item["seed"], control, item["id"]]
            up, down = item["image_alarm"] and not other["image_alarm"], other["image_alarm"] and not item["image_alarm"]
            counts["image_fn_rescued" if item["label"] else "image_fp_added"] += int(up)
            counts["image_fn_added" if item["label"] else "image_fp_removed"] += int(down)
        for field, value in counts.items():
            check.equal(value, summary["paired_gain_loss"][CANDIDATE + "_minus_" + control][field], "paired image changes " + control)
        changes[control] = counts
    replay = bootstrap(image_index, protocol, read(evaluation / "paired_bootstrap.json"), check)
    write(output / "group_metrics.json", [{"class_name": key[0], "seed": key[1], "arm": key[2], **value}
                                         for key, value in recomputed.items()])
    write(output / "paired_bootstrap.json", replay)
    write(output / "paired_image_changes.json", changes)
    return {"query_records": len(images), "calibration_records": len(calibration), "npz_score_checks": 504 * len(ARMS),
            "evaluation_receipt_sha256": sha(evaluation / "receipt.json"), "group_metrics": len(recomputed),
            "independently_recomputed_pixel_metrics": False}


def bindings(run, check):
    protocol, seal = read(run / "protocol.json"), read(run / "prediction_seal.json")
    fixed = dict(status="FROZEN", arms=ARMS, primary_candidate=CANDIDATE, primary_controls=CONTROLS,
                 classes=["capsules", "cashew"], seeds=[0, 1, 2], shots=4, cal_per_class=20,
                 additional_normal_fit=0, auditor_sha256=sha(__file__), distance_tolerance=DISTANCE_TOLERANCE,
                 normalization_tolerance=UNIT_TOLERANCE)
    for key, expected in fixed.items():
        check.equal(protocol[key], expected, "protocol " + key)
    require(0 < protocol["audit_seconds"] <= 1200, "Invalid audit budget")
    check.seconds = protocol["audit_seconds"]
    check.verify(run / "protocol.json", seal["protocol_sha256"])
    check.verify(run / "prediction_seal.json", sha(run / "prediction_seal.json"))
    check.equal(seal["gt_masks_decoded"], 0, "GT-before-seal boundary")
    check.equal(seal["parent_hashes"], protocol["parent_hashes"], "parent seal bindings")
    check.equal(set(protocol["parent_hashes"]), PARENT_FILES, "exact parent metadata set")
    source = Path(protocol["source_run"]).resolve()
    require(source != run, "Run and parent roots coincide")
    for name, expected in protocol["parent_hashes"].items():
        check.verify(child(source, name), expected)
    for name, expected in protocol["code_sha256"].items():
        check.verify(child(Path(__file__).parent, name), expected)
    check.equal(protocol["code_sha256"][Path(__file__).name], sha(__file__), "auditor code table binding")
    for name in ("cohort", "feature_manifest", "bank_manifest", "context_manifest", "context_seal", "parity", "execution"):
        check.verify(run / (name + ".json"), seal[name + "_sha256"])
    check.verify(run / "predictions/manifest.json", seal["manifest_sha256"])
    check.verify(run / "events.jsonl", seal["events_sha256"])
    check.equal(sha(run / "cohort.json"), protocol["parent_hashes"]["cohort.json"], "immutable parent cohort")
    cohort, parent_protocol, parent_seal = read(run / "cohort.json"), read(source / "protocol.json"), read(source / "prediction_seal.json")
    check.equal(cohort["protocol_sha256"], protocol["parent_hashes"]["protocol.json"], "historical cohort protocol")
    for key in ("classes", "seeds", "shots", "data_root"):
        check.equal(protocol[key], parent_protocol[key], "parent protocol " + key)
    for name, field in (("protocol.json", "protocol_sha256"), ("cohort.json", "cohort_sha256"),
                        ("predictions/manifest.json", "manifest_sha256"), ("feature_manifest.json", "feature_manifest_sha256"),
                        ("bank_manifest.json", "bank_manifest_sha256"), ("parity.json", "parity_sha256")):
        check.equal(parent_seal[field], protocol["parent_hashes"][name], "parent own seal " + field)
    check.equal(parent_seal["gt_masks_decoded"], 0, "parent GT boundary")
    samples = {row["id"]: row for row in cohort["samples"]}
    check.equal(len(samples), 168, "unique source samples")
    reference_ids = {image for groups in cohort["references"].values() for images in groups.values() for image in images}
    require(len(reference_ids) == 24 and reference_ids.isdisjoint(samples), "Reference/sample leakage")
    rows = read(run / "predictions/manifest.json")
    old_rows = {identity(row): row for row in read(source / "predictions/manifest.json")}
    check.equal(len(rows), 504, "prediction count")
    check.equal(len(old_rows), 504, "parent prediction count")
    check.equal(len({identity(row) for row in rows}), 504, "unique predictions")
    expected = {(item["class_name"], seed, item["role"], item["id"]) for item in samples.values() for seed in protocol["seeds"]}
    check.equal({identity(row) for row in rows}, expected, "prediction cohort product")
    check.equal(set(old_rows), expected, "parent prediction cohort product")
    for row in rows:
        sample, old = samples[row["id"]], old_rows[identity(row)]
        for key in ("id", "image", "class_name", "role", "label", "mask", "mask_sha256"):
            check.equal(row[key], sample[key], "cohort field " + key)
            check.equal(row[key], old[key], "parent field " + key)
        check.equal(set(row["feature_files"]), set(NEW_ARMS), "query feature arms")
        check.equal(row["inherited_prediction_sha256"], old["sha256"], "inherited payload hash")
        check.verify(child(run / "predictions", row["file"]), row["sha256"])
        check.verify(child(source / "predictions", old["file"]), old["sha256"])
    return protocol, seal, source, cohort, rows


def verify_contexts(run, protocol, seal, source, cohort, banks, check):
    # A tensor-only CPU deserialize is used solely to inspect saved constants.
    # It does not import the encoder, instantiate a model, or call a forward.
    import torch
    torch.set_num_threads(2)
    contexts, context_seal = read(run / "context_manifest.json"), read(run / "context_seal.json")
    groups = {(cls, seed) for cls in protocol["classes"] for seed in protocol["seeds"]}
    check.equal(len(contexts), 6, "context count")
    check.equal({(row["class_name"], row["seed"]) for row in contexts}, groups, "context groups")
    for key in ("protocol_sha256", "context_manifest_sha256", "bank_manifest_sha256"):
        check.equal(context_seal[key], seal[key], "context seal " + key)
    for key in ("gt_masks_decoded", "query_forwards", "calibration_forwards"):
        check.equal(context_seal[key], 0, "context boundary " + key)
    old_features = {row["reason"]: row for row in read(source / "feature_manifest.json")}
    bank_index = {(row["class_name"], row["seed"]): row for row in banks}

    def inspect(tensor, description, shape, dtype):
        require(isinstance(tensor, torch.Tensor) and tensor.device.type == "cpu", "Expected CPU context tensor")
        check.equal(list(tensor.shape), list(shape), "context tensor shape")
        check.equal(str(tensor.dtype), dtype, "context tensor dtype")
        require(bool(torch.isfinite(tensor).all()), "Nonfinite context tensor")
        array = tensor.detach().contiguous().numpy()
        check.equal(description, dict(shape=list(shape), dtype=dtype, sha256=array_sha(array)), "context tensor metadata")
        return array

    for item in contexts:
        check.guard()
        cls, seed = item["class_name"], item["seed"]
        reference_ids = cohort["references"][cls][str(seed)]
        check.equal(item["reference_ids"], reference_ids, "context reference membership/order")
        check.equal(item["angles"], [0] * 4, "context original angles")
        check.verify(child(run, item["file"]), item["sha256"])
        state = torch.load(child(run, item["file"]), map_location="cpu", weights_only=True)
        metadata = item["metadata"]
        counts = [block["rows"] for block in bank_index[cls, seed]["blocks"] if block["angle"] == 0]
        total = sum(counts)
        for payload in (state, metadata):
            for key, value in dict(schema="normal-context-kv-v1", reference_ids=reference_ids,
                                   reference_token_counts=counts, shuffle_seed=protocol["shuffle_seed"],
                                   same_permutation_all_heads=True, prefix_context_rows=0,
                                   permutation_algorithm="numpy.default_rng(seed), one permutation per layer in order").items():
                check.equal(payload[key], value, "context " + key)
        check.equal(metadata["token_count"], total, "context token count")
        check.equal(metadata["source_forward"], "original_standard", "context capture source")
        check.equal(metadata["context_rows"], "all_reference_patch_rows_without_masking", "context masking policy")
        check.equal([len(state[key]) for key in ("keys", "values", "value_permutations")], [12, 12, 12], "context depth")
        check.equal(len(metadata["layers"]), 12, "context metadata depth")
        check.equal(len(state["standard_reference_features"]), 4, "standard reference feature count")
        check.equal(len(metadata["standard_reference_features"]), 4, "standard reference feature metadata count")
        rng = np.random.default_rng(protocol["shuffle_seed"])
        for layer in range(12):
            layer_meta = metadata["layers"][layer]
            check.equal(layer_meta["index"], layer, "context layer order")
            inspect(state["keys"][layer], layer_meta["key"], (1, 6, total, 64), "torch.float32")
            inspect(state["values"][layer], layer_meta["value"], (1, 6, total, 64), "torch.float32")
            permutation = inspect(state["value_permutations"][layer], layer_meta["value_permutation"], (total,), "torch.int64")
            check.exact(permutation, rng.permutation(total), "value-only permutation RNG/order")
        for image, count, tensor, description in zip(reference_ids, counts, state["standard_reference_features"], metadata["standard_reference_features"]):
            actual = inspect(tensor, description, (1, count, 384), "torch.float32")[0]
            original = old_features["reference|" + image + "|0"]
            path = child(source, original["file"])
            check.verify(path, original["sha256"])
            with np.load(path, allow_pickle=False) as saved:
                check.close(actual, saved["raw_deep"], "standard context feature parity",
                            protocol["raw_feature_tolerance"], "encoder_parity")
        del state
    return context_seal


def verify_execution(run, protocol, seal, cohort, context_seal, check):
    from collections import Counter
    execution = read(run / "execution.json")
    check.equal(execution["status"], "COMPLETE_PREDICTIONS", "execution status")
    for key in ("training_updates", "gt_masks_decoded"):
        check.equal(execution[key], 0, "execution " + key)
    check.equal(execution["model_state_unchanged"], True, "model state unchanged")
    check.equal(execution["inherited_baseline_records"], 504, "inherited baseline count")
    expected = Counter()
    for cls in protocol["classes"]:
        for seed in protocol["seeds"]:
            expected[f"context_standard|{cls}|{seed}"] += 4
            expected[f"manual_standard_parity|{cls}|{seed}"] += 1
            for image in cohort["references"][cls][str(seed)]:
                for angle in range(0, 360, 45):
                    for arm in NEW_ARMS:
                        expected[f"reference|{arm}|{image}|{seed}|{angle}"] += 1
            for row in cohort["samples"]:
                if row["class_name"] != cls:
                    continue
                for arm in NEW_ARMS:
                    if arm == "self_only" and seed != 0:
                        continue
                    expected[f"{row['role']}|{arm}|{row['image']}|{seed}|None"] += 1
            for arm in ["official", *NEW_ARMS]:
                for intervention in ("remote", "local", "both"):
                    expected[f"probe|{cls}|{seed}|{arm}|{intervention}"] += 1
            expected[f"joint_permutation|{cls}|{seed}"] += 1
    check.equal(sum(expected.values()), 1860, "expected forward count")
    check.equal(execution["forwards"], 1860, "prediction forward count")
    lines = (run / "forward_ledger.jsonl").read_bytes().splitlines(keepends=True)
    require(len(lines) >= execution["forwards"], "Incomplete forward ledger")
    check.equal(hashlib.sha256(b"".join(lines[:execution["forwards"]])).hexdigest(),
                seal["prediction_forward_ledger_sha256"], "immutable prediction forward ledger prefix")
    ledger = [json.loads(line) for line in lines]
    check.equal([row["number"] for row in ledger], list(range(1, len(ledger) + 1)), "ledger ordinal sequence")
    check.equal(Counter(row["reason"] for row in ledger[:1860]), expected, "exact reserved forward reasons")
    require(all(row["reason"].startswith("benchmark|") for row in ledger[1860:]), "Unexpected post-prediction forwards")
    require(len(ledger) <= protocol["forward_cap"], "Forward cap exceeded")
    check.equal(context_seal["completed_forward_reservations"], 606, "reference stage forward count")
    require(all(row["reason"].startswith(("context_standard|", "manual_standard_parity|", "reference|"))
                for row in ledger[:606]), "Query/calibration used before context seal")
    events = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()]
    check.equal([row["event"] for row in events], ["REFERENCE_STAGE_START"] + ["REFERENCE_GROUP_COMPLETE"] * 6
                + ["CONTEXT_SEALED", "PREDICTIONS_COMPLETE"], "reference/query event ordering")
    check.equal(events[7]["sha256"], seal["context_seal_sha256"], "context event seal")
    times = [row["elapsed_seconds"] for row in events]
    require(all(math.isfinite(x) and x >= 0 for x in times) and times == sorted(times), "Invalid event times")
    check.equal(events[-1]["forwards"], 1860, "completion event forward count")
    return {"verified_prediction_forwards": 1860, "reference_stage_forwards": 606,
            "observed_benchmark_reservations": len(ledger) - 1860,
            "prediction_forward_ledger_sha256": seal["prediction_forward_ledger_sha256"]}


def prediction_audit(run, protocol, seal, source, cohort, rows, check, output):
    feature_rows, banks = read(run / "feature_manifest.json"), read(run / "bank_manifest.json")
    features = {row["file"]: row for row in feature_rows}
    check.equal(len(features), len(feature_rows), "unique feature files")
    check.equal(len(features), 1752, "feature count including shared self-only")
    check.equal(len(banks), 6, "bank count")
    groups = {(cls, seed) for cls in protocol["classes"] for seed in protocol["seeds"]}
    check.equal({(row["class_name"], row["seed"]) for row in banks}, groups, "bank identities")
    for row in feature_rows:
        check.verify(child(run, row["file"]), row["sha256"])
    for bank in banks:
        check.verify(child(run, bank["file"]), bank["sha256"])
    context_seal = verify_contexts(run, protocol, seal, source, cohort, banks, check)
    execution = verify_execution(run, protocol, seal, cohort, context_seal, check)
    old_rows = {identity(row): row for row in read(source / "predictions/manifest.json")}
    old_banks = {(row["class_name"], row["seed"]): row for row in read(source / "bank_manifest.json")}
    used, query_reuse = set(), {}
    detail, distance_count, score_count = [], 0, 0

    def feature_file(relative, arm, cls, seed, image, role, angle):
        item = features[relative]
        expected = dict(arm=arm, class_name=cls, seed=None if arm == "self_only" else seed,
                        id=image, image=image, role=role, angle=angle)
        for key, value in expected.items():
            check.equal(item[key], value, "feature identity " + key)
        used.add(relative)
        return read_unit(child(run, relative), check)

    for bank in sorted(banks, key=lambda row: (row["class_name"], row["seed"])):
        check.guard()
        cls, seed = bank["class_name"], bank["seed"]
        expected_blocks = [(image, angle) for image in cohort["references"][cls][str(seed)] for angle in range(0, 360, 45)]
        check.equal([(block["image"], block["angle"]) for block in bank["blocks"]], expected_blocks, "bank original/rotation order")
        check.equal([(block["image"], block["angle"]) for block in old_banks[cls, seed]["blocks"]], expected_blocks, "parent bank original/rotation order")
        with np.load(child(run, bank["file"]), allow_pickle=False) as saved:
            check.equal(set(saved.files), set(NEW_ARMS), "bank feature arms")
            arrays = {arm: saved[arm].copy() for arm in NEW_ARMS}
        for arm, array in arrays.items():
            require(array.dtype == np.float32 and array.shape == (bank["rows"], 384)
                    and np.isfinite(array).all(), "Invalid bank array")
        offset = 0
        for block in bank["blocks"]:
            check.equal(set(block["feature_files"]), set(NEW_ARMS), "bank block arms")
            for arm in NEW_ARMS:
                value = feature_file(block["feature_files"][arm], arm, cls, seed, block["image"], "reference", block["angle"])
                check.equal(len(value), block["rows"], "bank block row count")
                check.exact(value, arrays[arm][offset:offset + len(value)], "reference-to-bank rows")
            offset += block["rows"]
        check.equal(offset, bank["rows"], "bank total rows")
        group_rows = [row for row in rows if row["class_name"] == cls and row["seed"] == seed]
        check.equal(len(group_rows), 84, "class/seed prediction count")
        for row in group_rows:
            check.guard()
            current = read_prediction(child(run / "predictions", row["file"]))
            previous = read_prediction(child(source / "predictions", old_rows[identity(row)]["file"]))
            for key in ("keep", "grid_hw", "native_hw"):
                check.exact(current[key], previous[key], "shared official " + key)
            check.equal(current["native_hw"].tolist(), cohort["identities"][row["image"]]["native_hw"], "source native geometry")
            check.exact(current["grid_scores"][:2], previous["grid_scores"][:2], "inherited baseline grids")
            check.exact(current["image_scores"][:2], previous["image_scores"][:2], "inherited baseline scores")
            for arm_index, arm in enumerate(ARMS):
                check.close(top1(current["grid_scores"][arm_index]), current["image_scores"][arm_index], "full-grid top1 " + arm)
                score_count += 1
            kept = np.flatnonzero(current["keep"])
            selected = kept[np.linspace(0, len(kept) - 1, 8, dtype=int)]
            for arm_index, arm in enumerate(NEW_ARMS, 2):
                relative = row["feature_files"][arm]
                query = feature_file(relative, arm, cls, seed, row["image"], row["role"], None)
                check.equal(len(query), len(current["keep"]), "query feature geometry")
                if arm == "self_only":
                    key = cls, row["image"]
                    if key in query_reuse:
                        check.equal(relative, query_reuse[key], "self-only features shared across seeds")
                    query_reuse[key] = relative
                distance, indices = independent_nearest(query[selected], arrays[arm])
                saved = current["grid_scores"][arm_index].ravel()[selected]
                check.close(distance, saved, "FP64 full-bank distance " + arm, DISTANCE_TOLERANCE, "distance")
                distance_count += len(selected)
                detail.append(dict(class_name=cls, seed=seed, id=row["id"], role=row["role"], arm=arm,
                                   grid_token_indices=selected.tolist(), oracle_bank_indices=indices.tolist(),
                                   maximum_absolute_error=float(np.max(np.abs(distance - saved)))))
        del arrays
    check.equal(used, set(features), "no unknown/unused features")
    check.equal(len(query_reuse), 168, "unique self-only query/cal sources")
    parity = read(run / "parity.json")
    counts = {kind: sum(row["kind"] == kind for row in parity) for kind in ("standard_reference", "manual_standard", "locality", "joint_permutation")}
    check.equal(counts, dict(standard_reference=24, manual_standard=6, locality=24, joint_permutation=6), "parity record counts")
    check.equal(sum(counts.values()), len(parity), "known parity record kinds")
    for item in parity:
        if item["kind"] == "locality":
            check.verify(child(run, item["file"]), item["sha256"])
            with np.load(child(run, item["file"]), allow_pickle=False) as saved:
                vectors = {name: saved[name].astype(np.float64) for name in ("clean", "remote", "local", "both")}
            require(all(value.shape == (384,) and np.isfinite(value).all() for value in vectors.values()), "Invalid locality vectors")
            remote = float(np.max(np.abs(vectors["clean"] - vectors["remote"])))
            combined = float(np.max(np.abs(vectors["local"] - vectors["both"])))
            local = float(np.linalg.norm(vectors["clean"] - vectors["local"]))
            check.close(remote, item["max_abs"], "locality saved remote residual", protocol["raw_feature_tolerance"], "probe")
            check.close(combined, item["local_remote_max_abs"], "locality saved combined residual", protocol["raw_feature_tolerance"], "probe")
            check.close(local, item["local_response_l2"], "locality saved local response", protocol["raw_feature_tolerance"], "probe")
            check.equal(item["input_locality_exact"], True, "declared input locality")
            if item["arm"] != "official":
                require(max(remote, combined) <= protocol["raw_feature_tolerance"], "Candidate locality failed")
        else:
            require(math.isfinite(item["max_abs"]) and 0 <= item["max_abs"] <= protocol["raw_feature_tolerance"], "Declared feature parity failed")
    write(output / "distance_checks.json", detail)
    return {"prediction_records": len(rows), "feature_files": len(features), "bank_files": 6,
            "full_bank_fp64_token_distances": distance_count, "all_image_score_checks": score_count,
            "exact_inherited_arm_map_score_pairs": len(rows) * 2, "context_groups": 6,
            "context_tensors_checked": 6 * (12 * 3 + 4), "parity_record_counts": counts, **execution}


def audit(run, output, stage):
    run, output = Path(run).resolve(), Path(output).resolve()
    require(not output.exists(), "Audit output exists; refusing to overwrite")
    output.mkdir(parents=True)
    check = Checks()
    check.tracked[str(Path(__file__).resolve())] = sha(__file__)
    try:
        protocol, seal, source, cohort, rows = bindings(run, check)
        details = (prediction_audit if stage == "predictions" else metric_audit)(run, protocol, seal, source, cohort, rows, check, output)
        check.unchanged()
        result = {"status": "PASS_PREDICTIONS" if stage == "predictions" else "PASS_METRICS", "stage": stage,
                  "checks": check.count, "maximum_absolute_error": check.max_error, "maximum_errors_by_family": check.max_errors,
                  "distance_tolerance": DISTANCE_TOLERANCE, "scalar_tolerance": SCALAR_TOLERANCE,
                  "auditor_sha256": sha(__file__), "protocol_sha256": sha(run / "protocol.json"),
                  "manifest_sha256": sha(run / "predictions/manifest.json"), "prediction_seal_sha256": sha(run / "prediction_seal.json"),
                  "parent_hashes": protocol["parent_hashes"],
                  **{name + "_sha256": sha(run / (name + ".json")) for name in
                     ("cohort", "feature_manifest", "bank_manifest", "context_manifest", "context_seal", "parity", "execution")},
                  "elapsed_seconds": time.monotonic() - check.started, "gt_masks_decoded": 0,
                  "new_encoder_forwards": 0, "new_training_steps": 0, "input_metadata_sha256": check.tracked,
                  "outputs": {path.name: sha(path) for path in output.iterdir() if path.is_file()}, **details,
                  "limitations": ["No RGB/GT-mask decoding or encoder reexecution; saved unit features are the independent distance inputs.",
                                  "Context tensors are inspected using CPU weights_only deserialization; no encoder module is imported.",
                                  "Only eight predetermined kept tokens per record/new arm receive full-bank FP64 NN checks.",
                                  "Every image score and every inherited baseline grid is checked.",
                                  "Source-index bootstrap is conditional on the fixed references/cal20/development cohort.",
                                  "AUROC and low-FPR recall intervals each adjust three contrasts, not their joint six-test family.",
                                  "Pixel metrics and end-to-end timing are not independently recomputed here.",
                                  "Events and ledger establish internal ordering, not independently trusted timestamps."]}
        write(output / "receipt.json", result)
        print(json.dumps({key: result[key] for key in ("status", "checks", "maximum_absolute_error", "elapsed_seconds")}), flush=True)
        return result
    except Exception:
        write(output / "failure.json", dict(status="FAIL_PRESERVED", stage=stage, auditor_sha256=sha(__file__),
              checks=check.count, elapsed_seconds=time.monotonic()-check.started, traceback=traceback.format_exc()))
        raise


def selftest():
    check = Checks(60)
    check.close(quantile(range(20), .95), 18.05, "hand q95")
    check.close(int(twice_wins([1, 2], [0, 1]).sum()) / 8, .875, "tied rank wins")
    check.close(average_precision([1, 1, 0], [1, 0, 0]), .5, "tied AP")
    check.close(top1(np.arange(200)), 198.5, "floor top1 mean")
    check.close(top1(np.arange(12)), 11, "small-grid max fallback")
    # With 32 negatives only one FP is permitted. Duplicating the largest
    # negative changes the cutoff and must exclude all positive ties with it.
    labels = [0] * 32 + [1] * 32
    check.close(low_fpr(labels, list(range(32)) + [30.5] * 32), (1., 1 / 32), "low FPR second largest")
    check.close(low_fpr(labels, list(range(30)) + [31, 31] + [31] * 32), (0., 0.), "low FPR duplicated maximum/ties")
    rng = np.random.default_rng(10)
    q, b = rng.normal(size=(8, 9)), rng.normal(size=(25, 9))
    oracle = np.empty((8, 25))
    for qi in range(8):
        for bi in range(25):
            oracle[qi, bi] = math.fsum((float(x) - float(y)) ** 2 for x, y in zip(q[qi], b[bi])) / 2
    distance, index = independent_nearest(q, b)
    check.close(distance, oracle.min(1), "direct distance sum oracle")
    check.exact(index, oracle.argmin(1), "distance argmin")
    # All bootstrap draws have a known exact outcome, including tied arms.
    table, expected = {}, {}
    constants = [(0., 2.), (2., 0.), (1., 1.), (0., 0.), (0., 2.)]
    for arm, (negative, positive) in zip(ARMS, constants):
        expected[arm] = np.array([float(positive > negative) + .5*(positive == negative),
                                  float(negative > 1), float(positive <= 1), float(positive > negative)])
        for cls in ("capsules", "cashew"):
            for seed in (0, 1, 2):
                for label in (0, 1):
                    for i in range(32):
                        score = (negative, positive)[label]
                        table[cls, seed, arm, f"{label}_{i:02d}"] = dict(label=label, image_score=score, image_alarm=score > 1)
    saved = dict(candidate=CANDIDATE, controls=CONTROLS, repeats=2000, rng_seed=20261102,
                 familywise_interval_confidence=1-.05/3, contrasts={})
    for control in CONTROLS:
        diff = expected[CANDIDATE] - expected[control]
        saved["contrasts"][CANDIDATE + "_minus_" + control] = dict(image_auroc_delta=diff[0], ci95=[diff[0]]*2,
            ci_familywise_bonferroni=[diff[0]]*2, bootstrap_positive_fraction_descriptive=float(diff[0] > 0),
            image_fpr=dict(delta=diff[1], ci95=[diff[1]]*2), image_fnr=dict(delta=diff[2], ci95=[diff[2]]*2),
            image_recall_at_fpr_le_0_05=dict(delta=diff[3], ci95=[diff[3]]*2, ci_familywise_bonferroni=[diff[3]]*2))
    protocol = dict(bootstrap_repeats=2000, bootstrap_seed=20261102, classes=["capsules", "cashew"], seeds=[0, 1, 2])
    bootstrap(table, protocol, saved, check)
    rejected = 0
    for function in (lambda: child(Path("/tmp/normal_context_audit"), "../escape"),
                     lambda: top1([math.nan]), lambda: quantile([], .95),
                     lambda: check.close([0.], [DISTANCE_TOLERANCE*2], "deliberate distance error", DISTANCE_TOLERANCE)):
        try:
            function()
        except ValueError:
            rejected += 1
        else:
            raise AssertionError("Missing selftest rejection")
    print(json.dumps(dict(status="SELFTEST_PASS", checks=check.count, rejected=rejected,
                         cases=["q95", "tied_AUROC_AP", "full_grid_top1", "low_FPR_order_statistic_ties", "FP64_distance",
                                "three_paired_bootstrap_families", "path_nonfinite_and_tolerance_rejections"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stage", choices=("predictions", "metrics"))
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        selftest()
    else:
        require(args.run_root is not None and args.output is not None and args.stage is not None, "Missing audit arguments")
        audit(args.run_root, args.output, args.stage)
