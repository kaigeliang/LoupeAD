#!/usr/bin/env python3
"""Independently replay sealed Delta-Memory image metrics; no models, pixels or GT masks.

Uses direct positive/negative comparison matrices, explicit linear quantiles,
and sampled source indices rather than the producer's count/einsum bootstrap.
Only the requested fresh output directory is written. Input artifacts remain
read-only. This audits arithmetic and identities, not encoder or pixel metrics.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import time
import traceback
from pathlib import Path

import numpy as np

ARMS = ["official", "independent_mean", "delta_only", "delta_mean", "shuffled_delta_mean"]
CANDIDATE = "delta_mean"
CONTROLS = [arm for arm in ARMS if arm != CANDIDATE]
BASE_EVALUATOR_SHA256 = "da4cc7b5a801dde851fe8c05cee378f83d03df226b03b7b55e95fd29f8c5026d"
TOLERANCE = 2e-12


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    with Path(path).open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def require(condition, message):
    if not condition:
        raise AssertionError(message)


class Checks:
    def __init__(self):
        self.count = 0
        self.maximum_absolute_error = 0.0

    def equal(self, actual, expected, name):
        require(actual == expected, f"{name}: {actual!r} != {expected!r}")
        self.count += 1

    def close(self, actual, expected, name):
        actual, expected = float(actual), float(expected)
        require(math.isfinite(actual) and math.isfinite(expected), f"{name}: nonfinite")
        error = abs(actual - expected)
        require(error <= TOLERANCE, f"{name}: error {error:.17g}")
        self.maximum_absolute_error = max(self.maximum_absolute_error, error)
        self.count += 1


def boolean(value):
    if value is True or value == "True":
        return True
    if value is False or value == "False":
        return False
    raise ValueError(f"Invalid boolean {value!r}")


def linear_quantile(values, probability):
    ordered = sorted(float(x) for x in values)
    require(bool(ordered) and all(math.isfinite(x) for x in ordered), "Invalid quantile input")
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def twice_wins(positives, negatives):
    a = np.asarray(positives, dtype=np.float64)[:, None]
    n = np.asarray(negatives, dtype=np.float64)[None, :]
    return 2 * (a > n).astype(np.int16) + (a == n).astype(np.int16)


def grouped_average_precision(scores, labels):
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    total_positive = sum(labels)
    require(total_positive > 0, "AP without positives")
    found = seen = 0
    contributions = []
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and scores[order[stop]] == scores[order[start]]:
            stop += 1
        new_positive = sum(labels[order[j]] for j in range(start, stop))
        found += new_positive
        seen += stop - start
        contributions.append(new_positive * found / seen)
        start = stop
    return math.fsum(contributions) / total_positive


def group_key(row):
    return row["class_name"], int(row["seed"]), row["arm"]


def source_key(row):
    return (*group_key(row), row["id"])


def audit(run_root, protocol_path, evaluation, output):
    started = time.monotonic()
    source_bytes = Path(__file__).read_bytes()
    source_hash = hashlib.sha256(source_bytes).hexdigest()
    require(not output.exists(), "Audit output exists; refusing to overwrite")
    output.mkdir(parents=True)
    check = Checks()
    protocol = read_json(protocol_path)
    cohort = read_json(run_root / "cohort.json")
    seal = read_json(run_root / "prediction_seal.json")
    receipt = read_json(evaluation / "receipt.json")
    check.equal(protocol["status"], "FROZEN", "protocol status")
    check.equal(protocol["arms"], ARMS, "arms")
    check.equal(protocol["primary_candidate"], CANDIDATE, "candidate")
    check.equal(protocol["primary_controls"], CONTROLS, "controls")
    check.equal(protocol["bootstrap_repeats"], 2000, "fixed bootstrap repeats")
    check.equal(protocol["bootstrap_seed"], 20261102, "fixed bootstrap seed")
    check.equal(protocol["base_evaluator_sha256"], BASE_EVALUATOR_SHA256, "base evaluator binding")
    check.equal(protocol["seeds"], [0, 1, 2], "reference seeds")
    check.equal(protocol["classes"], ["capsules", "cashew"], "class/bootstrap ordering")
    check.equal(receipt["status"], "COMPLETE", "evaluation status")
    check.equal(receipt["evaluator_sha256"], protocol["evaluator_sha256"], "evaluator source binding")
    protocol_hash = digest(protocol_path)
    for name, value in (("prediction", seal["protocol_sha256"]),
                        ("evaluation", receipt["input_binding"]["protocol_sha256"])):
        check.equal(value, protocol_hash, f"{name} protocol binding")
    check.equal(receipt["primary_candidate"], CANDIDATE, "evaluated candidate")
    check.equal(receipt["primary_controls"], CONTROLS, "evaluated controls")
    check.equal(receipt["base_evaluator_sha256"], BASE_EVALUATOR_SHA256, "evaluated base source")
    check.equal(receipt["input_binding"]["seal_sha256"], digest(run_root / "prediction_seal.json"), "evaluated seal")
    check.equal(receipt["input_binding"]["manifest_sha256"], digest(run_root / "predictions/manifest.json"), "evaluated manifest")
    check.equal(digest(run_root / "predictions/manifest.json"), seal["manifest_sha256"], "sealed manifest")
    parent = protocol["parent_hashes"]
    required = {"protocol.json", "cohort.json", "feature_manifest.json", "bank_manifest.json",
                "prediction_seal.json", "parity.json", "execution.json", "predictions/manifest.json"}
    require(isinstance(parent, dict) and required.issubset(parent), "Incomplete parent bindings")
    check.equal(seal["parent_hashes"], parent, "prediction parent bindings")
    check.equal(receipt["input_binding"]["parent_hashes_verified"], parent, "evaluated parent bindings")
    source_root = Path(protocol["source_run"]).resolve()
    require(source_root != run_root.resolve(), "Separate parent and Delta run required")
    tracked = {str(protocol_path.resolve()): protocol_hash}
    for relative, expected in parent.items():
        path = (source_root / relative).resolve()
        require(not Path(relative).is_absolute() and path.is_relative_to(source_root), "Parent path escape")
        check.equal(digest(path), expected, "parent SHA " + relative)
        tracked[str(path)] = expected
    check.equal(cohort["protocol_sha256"], parent["protocol.json"], "historical cohort protocol")
    for field, filename in (("cohort_sha256", "cohort.json"), ("feature_manifest_sha256", "feature_manifest.json"),
                            ("bank_manifest_sha256", "bank_manifest.json"), ("parity_sha256", "parity.json")):
        actual = digest(run_root / filename)
        check.equal(actual, seal[field], "sealed companion " + filename)
        if filename != "parity.json":
            check.equal(actual, parent[filename], "unchanged parent copy " + filename)
        tracked[str((run_root / filename).resolve())] = actual
    for path in (run_root / "prediction_seal.json", run_root / "predictions/manifest.json", evaluation / "receipt.json"):
        tracked[str(path.resolve())] = digest(path)
    check.equal(cohort["gt_masks_decoded"], 0, "preparation GT boundary")
    check.equal(seal["gt_masks_decoded"], 0, "prediction GT boundary")
    filenames = ["per_image.csv", "calibration_scores.json", "paired_bootstrap.json", "summary.json", "metrics.json"]
    hashes = {}
    for filename in filenames:
        hashes[filename] = digest(evaluation / filename)
        check.equal(hashes[filename], receipt["outputs"][filename], f"evaluation SHA {filename}")
        tracked[str((evaluation / filename).resolve())] = hashes[filename]
    with (evaluation / "per_image.csv").open(newline="") as handle:
        images = list(csv.DictReader(handle))
    calibration = read_json(evaluation / "calibration_scores.json")
    metric_rows = read_json(evaluation / "metrics.json")
    reported_metrics = {group_key(r): r for r in metric_rows}
    check.equal(len(reported_metrics), len(metric_rows), "unique metric group keys")
    reported_summary = read_json(evaluation / "summary.json")
    reported_bootstrap = read_json(evaluation / "paired_bootstrap.json")
    for name, value in (("bootstrap", reported_bootstrap), ("summary", reported_summary)):
        check.equal(value["candidate"], CANDIDATE, name + " candidate")
        check.equal(value["controls"], CONTROLS, name + " controls")
    check.equal(len(images), 1920, "query score rows")
    check.equal(len(calibration), 600, "calibration score rows")
    check.equal(len(reported_metrics), 30, "metric groups")
    for row in images:
        row["seed"], row["label"] = int(row["seed"]), int(row["label"])
        row["image_score"] = float(row["image_score"])
        row["image_alarm"] = boolean(row["image_alarm"])
        require(math.isfinite(row["image_score"]) and 0 <= row["image_score"] <= 2, "Invalid query score")
    for row in calibration:
        row["seed"] = int(row["seed"])
        row["image_score"] = float(row["image_score"])
        require(math.isfinite(row["image_score"]) and 0 <= row["image_score"] <= 2, "Invalid calibration score")
    image_index = {source_key(r): r for r in images}
    cal_index = {source_key(r): r for r in calibration}
    check.equal(len(image_index), len(images), "unique query keys")
    check.equal(len(cal_index), len(calibration), "unique calibration keys")
    original = {(r["class_name"], r["id"]): r for r in cohort["samples"]}
    check.equal(len(original), 168, "unique cohort source ids")
    check.equal(len(cohort["samples"]), 168, "cohort record count")
    for row in cohort["samples"]:
        require(row["role"] in ("cal", "query") and row["label"] in (0, 1), "Invalid cohort label/role")
        require(row["role"] != "cal" or row["label"] == 0, "Non-normal demo calibration")
    groups, group_records, thresholds = {}, [], {}
    for cls in protocol["classes"]:
        query_ids = sorted(r["id"] for r in cohort["samples"] if r["class_name"] == cls and r["role"] == "query")
        cal_ids = sorted(r["id"] for r in cohort["samples"] if r["class_name"] == cls and r["role"] == "cal")
        check.equal(len(query_ids), 64, f"{cls} query count")
        check.equal(len(cal_ids), 20, f"{cls} calibration count")
        for seed in protocol["seeds"]:
            for arm in ARMS:
                key = cls, seed, arm
                vals = [float(cal_index[(*key, source)]["image_score"]) for source in cal_ids]
                threshold = linear_quantile(vals, .95)
                thresholds[key] = threshold
                for source in cal_ids:
                    check.close(cal_index[(*key, source)]["image_threshold_cal20_q95_linear"], threshold,
                                f"cal threshold {key}/{source}")
                rows = [image_index[(*key, source)] for source in query_ids]
                for row in rows:
                    origin = original[cls, row["id"]]
                    check.equal(row["label"], origin["label"], "source label")
                    check.close(row["image_threshold_cal20_q95_linear"], threshold, "query threshold")
                    check.equal(row["image_alarm"], row["image_score"] > threshold, "strict image alarm")
                positive = [r for r in rows if r["label"] == 1]
                negative = [r for r in rows if r["label"] == 0]
                check.equal((len(positive), len(negative)), (32, 32), "class/label counts")
                wins = twice_wins([r["image_score"] for r in positive], [r["image_score"] for r in negative])
                tp = sum(r["image_alarm"] for r in positive)
                fp = sum(r["image_alarm"] for r in negative)
                result = {"class_name": cls, "seed": seed, "arm": arm,
                          "image_auroc": int(wins.sum()) / 2048,
                          "image_ap": grouped_average_precision([r["image_score"] for r in rows], [r["label"] for r in rows]),
                          "image_tp": tp, "image_fn": 32 - tp, "image_fp": fp, "image_tn": 32 - fp,
                          "image_recall": tp / 32, "image_fpr": fp / 32, "image_fnr": (32 - tp) / 32,
                          "image_threshold_cal20_q95_linear": threshold}
                for field, value in result.items():
                    if field not in ("class_name", "seed", "arm"):
                        check.close(value, reported_metrics[key][field], f"group {key}/{field}")
                groups[key] = result
                group_records.append(result)
    # Reused old arms must preserve their historical image and pixel metrics.
    # Parent evaluation is read-only source evidence, never fitting input.
    parent_evaluation = source_root / "evaluation"
    parent_receipt_path, parent_metrics_path = parent_evaluation / "receipt.json", parent_evaluation / "metrics.json"
    parent_receipt = read_json(parent_receipt_path)
    check.equal(parent_receipt["status"], "COMPLETE", "parent evaluation status")
    check.equal(parent_receipt["input_binding"]["protocol_sha256"], parent["protocol.json"], "parent evaluation protocol")
    check.equal(digest(parent_metrics_path), parent_receipt["outputs"]["metrics.json"], "parent metric output SHA")
    for path in (parent_receipt_path, parent_metrics_path):
        tracked[str(path.resolve())] = digest(path)
    parent_metric_rows = read_json(parent_metrics_path)
    parent_metrics = {group_key(row): row for row in parent_metric_rows}
    check.equal(len(parent_metrics), len(parent_metric_rows), "unique parent metric groups")
    parent_comparisons = []
    required_fields = {"image_auroc", "image_ap", "image_tp", "image_fn", "image_fp", "image_tn",
                       "image_recall", "image_fpr", "image_threshold_cal20_q95_linear"}
    for cls in protocol["classes"]:
        for seed in protocol["seeds"]:
            for arm in ("official", "independent_mean"):
                key = cls, seed, arm
                old, current = parent_metrics[key], reported_metrics[key]
                common = sorted((set(old) & set(current)) - {"class_name", "seed", "arm"})
                require(required_fields.issubset(common), "Parent metric record lacks required image metrics")
                for field in common:
                    if isinstance(old[field], (int, float)) and not isinstance(old[field], bool):
                        check.close(current[field], old[field], f"reused parent metric {key}/{field}")
                    else:
                        check.equal(current[field], old[field], f"reused parent metric {key}/{field}")
                check.close(groups[key]["image_fnr"], 1 - old["image_recall"], f"parent derived FNR {key}")
                parent_comparisons.append({"class_name": cls, "seed": seed, "arm": arm,
                                           "compared_fields": common, "derived_image_fnr": 1 - old["image_recall"]})
    checked_summary = {}
    for arm in ARMS:
        fields = ("image_auroc", "image_ap", "image_recall", "image_fpr", "image_fnr")
        aggregate = {}
        for field in fields:
            values = [math.fsum(groups[cls, seed, arm][field] for cls in protocol["classes"]) / 2
                      for seed in protocol["seeds"]]
            for seed, value in zip(protocol["seeds"], values):
                check.close(value, reported_summary["arms"][arm]["per_seed_class_macro"][str(seed)][field], f"seed macro {arm}/{seed}/{field}")
            mean, sd = statistics.mean(values), statistics.stdev(values)
            saved = reported_summary["arms"][arm]["macro"][field]
            check.close(mean, saved["mean"], f"macro mean {arm}/{field}")
            check.close(sd, saved["std_across_reference_seeds_ddof1"], f"reference SD {arm}/{field}")
            aggregate[field] = {"mean": mean, "reference_sd_ddof1": sd}
        counts = {field: sum(groups[cls, seed, arm][field] for cls in protocol["classes"] for seed in protocol["seeds"])
                  for field in ("image_tp", "image_fn", "image_fp", "image_tn")}
        for field, value in counts.items():
            check.equal(value, reported_summary["arms"][arm]["pooled_repeated_seed_counts"][field], f"pooled {arm}/{field}")
        checked_summary[arm] = {"macro": aggregate, "repeated_reference_group_counts": counts}
    for control in CONTROLS:
        flips = {"image_fn_rescued": 0, "image_fn_added": 0, "image_fp_removed": 0, "image_fp_added": 0}
        for row in images:
            if row["arm"] != CANDIDATE:
                continue
            other = image_index[row["class_name"], row["seed"], control, row["id"]]
            if row["image_alarm"] != other["image_alarm"]:
                if row["label"]:
                    field = "image_fn_rescued" if row["image_alarm"] else "image_fn_added"
                else:
                    field = "image_fp_added" if row["image_alarm"] else "image_fp_removed"
                flips[field] += 1
        for field, value in flips.items():
            check.equal(value, reported_summary["paired_gain_loss"][CANDIDATE + "_minus_" + control][field], f"paired changes {control}/{field}")
    bootstrap = replay_bootstrap(image_index, protocol, reported_bootstrap, check)
    for path, expected in tracked.items():
        check.equal(digest(path), expected, "input unchanged " + path)
    check.equal(digest(__file__), source_hash, "auditor source unchanged")
    with (output / "audit_delta_metrics.py").open("xb") as handle:
        handle.write(source_bytes)
    write_json(output / "group_metrics.json", group_records)
    write_json(output / "summary.json", checked_summary)
    write_json(output / "parent_arm_comparison.json", parent_comparisons)
    write_json(output / "paired_bootstrap.json", bootstrap)
    result = {"status": "PASS_INDEPENDENT_IMAGE_METRICS", "checks": check.count,
              "maximum_absolute_error": check.maximum_absolute_error, "tolerance": TOLERANCE,
              "protocol_sha256": protocol_hash, "cohort_sha256": digest(run_root / "cohort.json"),
              "prediction_seal_sha256": digest(run_root / "prediction_seal.json"),
              "evaluation_receipt_sha256": digest(evaluation / "receipt.json"), "input_sha256": hashes,
              "auditor_sha256": source_hash, "parent_hashes_verified": parent,
              "all_inputs_sha256": tracked, "primary_candidate": CANDIDATE, "primary_controls": CONTROLS,
              "outputs": {p.name: digest(p) for p in output.iterdir() if p.is_file()}, "elapsed_seconds": time.monotonic() - started,
              "query_source_images": 128, "calibration_source_images": 40, "reference_groups": 3,
              "new_model_forwards": 0, "training_steps": 0, "gt_masks_decoded": 0,
              "limitations": ["Audits saved image-score arithmetic and identities; does not re-encode RGB or recompute pixel metrics.",
                              "Shares NumPy PCG64 random-number implementation only; no producer functions are imported.",
                              "Bootstrap conditions on fixed references/calibration and historical development identities.",
                              "Bonferroni intervals are percentile-bootstrap approximations; FPR/FNR intervals are marginal."]}
    write_json(output / "receipt.json", result)
    return result


def replay_bootstrap(index, protocol, saved, check):
    repeats = 2000
    seed = int(protocol["bootstrap_seed"])
    check.equal(saved["repeats"], repeats, "bootstrap repetitions")
    check.equal(saved["rng_seed"], seed, "bootstrap RNG seed")
    rng = np.random.default_rng(seed)
    # Integer rank-win sums avoid cancellation at exact-zero AUROC contrasts.
    auc_numerators = np.zeros((repeats, len(ARMS)), dtype=np.int64)
    fp_numerators = np.zeros_like(auc_numerators)
    fn_numerators = np.zeros_like(auc_numerators)
    points = np.zeros((3, len(ARMS)), dtype=np.int64)
    for cls in protocol["classes"]:
        ids = sorted({key[3] for key in index if key[0] == cls})
        positive = [s for s in ids if index[cls, 0, ARMS[0], s]["label"] == 1]
        negative = [s for s in ids if index[cls, 0, ARMS[0], s]["label"] == 0]
        # Match the frozen draw ordering; apply indices directly, never counts.
        ps = np.stack([rng.integers(32, size=32) for _ in range(repeats)])
        ns = np.stack([rng.integers(32, size=32) for _ in range(repeats)])
        for arm_index, arm in enumerate(ARMS):
            rank_sum = np.zeros((32, 32), dtype=np.int64)
            fp_sum = np.zeros(32, dtype=np.int64)
            fn_sum = np.zeros(32, dtype=np.int64)
            for reference_seed in protocol["seeds"]:
                pos = [index[cls, reference_seed, arm, source] for source in positive]
                neg = [index[cls, reference_seed, arm, source] for source in negative]
                rank_sum += twice_wins([r["image_score"] for r in pos], [r["image_score"] for r in neg])
                fp_sum += [int(r["image_alarm"]) for r in neg]
                fn_sum += [int(not r["image_alarm"]) for r in pos]
            points[:, arm_index] += [int(rank_sum.sum()), int(fp_sum.sum()), int(fn_sum.sum())]
            for draw in range(repeats):
                auc_numerators[draw, arm_index] += int(rank_sum[np.ix_(ps[draw], ns[draw])].sum())
            fp_numerators[:, arm_index] += fp_sum[ns].sum(axis=1)
            fn_numerators[:, arm_index] += fn_sum[ps].sum(axis=1)
    denominators = [2 * 3 * 32 * 32 * 2, 2 * 3 * 32, 2 * 3 * 32]
    recomputed = {}
    candidate_index = ARMS.index(CANDIDATE)
    for control in CONTROLS:
        i = ARMS.index(control)
        name = CANDIDATE + "_minus_" + control
        target = saved["contrasts"][name]
        dauc = (auc_numerators[:, candidate_index] - auc_numerators[:, i]) / denominators[0]
        dfp = (fp_numerators[:, candidate_index] - fp_numerators[:, i]) / denominators[1]
        dfn = (fn_numerators[:, candidate_index] - fn_numerators[:, i]) / denominators[2]
        point = (points[:, candidate_index] - points[:, i]) / np.asarray(denominators)
        result = {"image_auroc_delta": float(point[0]),
                  "ci95": [linear_quantile(dauc, x) for x in (.025, .975)],
                  "ci98_75_bonferroni_four": [linear_quantile(dauc, x) for x in (.00625, .99375)],
                  "image_fpr": {"delta": float(point[1]), "ci95": [linear_quantile(dfp, x) for x in (.025, .975)]},
                  "image_fnr": {"delta": float(point[2]), "ci95": [linear_quantile(dfn, x) for x in (.025, .975)]},
                  "exact_integer_positive_fraction": float(np.mean(dauc > 0)),
                  "exact_zero_bootstrap_draws": int(np.count_nonzero(dauc == 0))}
        check.close(result["image_auroc_delta"], target["image_auroc_delta"], name + "/point")
        for field in ("ci95", "ci98_75_bonferroni_four"):
            for a, b in zip(result[field], target[field]):
                check.close(a, b, name + "/" + field)
        for field in ("image_fpr", "image_fnr"):
            check.close(result[field]["delta"], target[field]["delta"], name + "/" + field)
            for a, b in zip(result[field]["ci95"], target[field]["ci95"]):
                check.close(a, b, name + "/" + field + "/interval")
        # A descriptive strict-positive fraction can change only at floating-zero
        # cancellation. Bound it explicitly; it does not select or certify arms.
        fraction = float(target["bootstrap_positive_fraction_descriptive"])
        lower, upper = float(np.mean(dauc > TOLERANCE)), float(np.mean(dauc >= -TOLERANCE))
        require(lower - 1e-12 <= fraction <= upper + 1e-12, name + "/positive fraction outside zero-boundary range")
        result["reported_positive_fraction"] = fraction
        result["positive_fraction_numeric_zero_bounds"] = [lower, upper]
        check.count += 1
        recomputed[name] = result
    return {"rng_seed": seed, "repeats": repeats, "candidate": CANDIDATE, "controls": CONTROLS, "method": "direct source-index resampling; integer doubled-rank wins; explicit linear quantiles",
            "contrasts": recomputed}


def selftest():
    require(int(twice_wins([1, 2], [0, 1]).sum()) / 8 == .875, "tied AUROC")
    require(abs(linear_quantile(range(20), .95) - 18.05) < 1e-12, "q95 linear")
    require(grouped_average_precision([1, 1, 0], [1, 0, 0]) == .5, "tied AP")
    require(boolean("False") is False and boolean("True") is True, "CSV booleans")
    # All within-label scores are constant, so every resample has a hand-known
    # rank/FPR/FNR result. The candidate is deliberately not the last arm.
    scores = {"official": (2., 0.), "independent_mean": (0., 2.), "delta_only": (0., 0.),
              "delta_mean": (1., 1.), "shuffled_delta_mean": (0., 2.)}
    index = {}
    for cls in ("capsules", "cashew"):
        for seed in (0, 1, 2):
            for arm in ARMS:
                for label in (0, 1):
                    for number in range(32):
                        source = f"{label}_{number:02d}"
                        score = scores[arm][label]
                        index[cls, seed, arm, source] = {"label": label, "image_score": score, "image_alarm": score > 1.}
    # Columns are AUROC, FPR, FNR; ties produce AUROC exactly 1/2.
    constants = {"official": (0., 1., 1.), "independent_mean": (1., 0., 0.),
                 "delta_only": (.5, 0., 1.), "delta_mean": (.5, 0., 1.), "shuffled_delta_mean": (1., 0., 0.)}
    saved = {"repeats": 2000, "rng_seed": 20261102, "contrasts": {}}
    for control in CONTROLS:
        delta = [a - b for a, b in zip(constants[CANDIDATE], constants[control])]
        saved["contrasts"][CANDIDATE + "_minus_" + control] = {
            "image_auroc_delta": delta[0], "ci95": [delta[0]] * 2, "ci98_75_bonferroni_four": [delta[0]] * 2,
            "bootstrap_positive_fraction_descriptive": float(delta[0] > 0),
            "image_fpr": {"delta": delta[1], "ci95": [delta[1]] * 2},
            "image_fnr": {"delta": delta[2], "ci95": [delta[2]] * 2}}
    check = Checks()
    result = replay_bootstrap(index, {"bootstrap_seed": 20261102, "classes": ["capsules", "cashew"], "seeds": [0, 1, 2]}, saved, check)
    require(len(result["contrasts"]) == 4 and ARMS.index(CANDIDATE) == 3, "candidate/control trap")
    print(json.dumps({"status": "SELFTEST_PASS", "checks": check.count,
                      "cases": ["tied_rank_auc", "linear_quantile", "grouped_AP", "CSV_boolean",
                                "candidate_index_three", "four_paired_bootstrap_contrasts", "strict_alarm_FPR_FNR"]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--evaluation", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        selftest()
        return
    if args.run_root is None:
        parser.error("--run-root is required unless --selftest")
    protocol = args.protocol or args.run_root / "protocol.json"
    evaluation = args.evaluation or args.run_root / "evaluation"
    output = args.output or args.run_root / "audit_metrics"
    existed = output.exists()
    try:
        print(json.dumps(audit(args.run_root, protocol, evaluation, output), sort_keys=True))
    except Exception:
        if not existed and output.exists() and not (output / "failure.json").exists():
            write_json(output / "failure.json", {"status": "FAILED_PRESERVED", "traceback": traceback.format_exc(),
                                                "auditor_sha256": digest(__file__)})
        raise


if __name__ == "__main__":
    main()
