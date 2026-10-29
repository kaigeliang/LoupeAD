#!/usr/bin/env python3
"""Describe sealed GT-free matching signals on exposed development cases.

This consumer alone loads labels/GT. It neither selects tokens nor fits a
threshold/model. AUROC samples an eligible original image uniformly within
each class, then an eligible token uniformly within that image. Empty images
are reported as missing support, never assigned an artificial score.
"""
import argparse
import csv
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


SCOPES = ("TARGET458", "ALL_WINNERS")
SIGNALS = ("excess_loo_occupancy", "reverse_midrank", "ring_contradiction", "ring_mean")
RING_SIGNALS = frozenset(("ring_contradiction", "ring_mean"))
ORIGINAL_EVALUATOR_SHA256 = "1c2eb29692c4c4639f7d242aae5c2a70810476e72f90326c9d38eebb5d8dc14a"
ORIGINAL_PROTOCOL_SHA256 = "86ad4dcdf277a9688bf478f531dff68d56711f7aa074d7d148d99d7d3787f5e6"
AREA_UPPER_TOLERANCE = float(np.finfo(np.float32).eps)
LIMITATIONS = [
    "All images are exposed development data; no independent holdout or confirmation claim.",
    "Target458 and the stage gate originated in GT-based diagnosis. Signal computation is GT-free; target discovery is not.",
    "TARGET458 AUROC is conditional on the original K8 winner and keep mask; it is not full-image or full-map detection performance.",
    "Positive tokens intersect GT and may contain mostly normal pixels; anomalous-image non-GT tokens are not negatives.",
    "Images with zero eligible/valid tokens do not enter AUROC and remain explicit in coverage and source denominators.",
    "Correlated tokens are not independent observations. Image-equal weights do not establish statistical independence; no significance test or confidence interval is claimed.",
    "S1 is constant within one image and one winner token. Its query-side seven bank perturbations are correlated, unlike seven distinct normal query images.",
    "For a fixed image and reference token, S2 is a monotone rank transform of center similarity and adds no within-image local ranking information beyond d1.",
    "S3 excludes the center only from its ring readout. DINO contextual features are not independent of the center; S3=ring_mean-d1 is algebraically coupled to d1.",
    "Separate marginal AUROCs, including paired-support d1, do not prove conditional incremental information or a new method.",
    "Directions are fixed as high=more suspicious for every signal and d1; no sign reversal, threshold search, or anomaly-guided tuning.",
    "Only the declared eight normal references supply signal construction; this evaluation supplies labels for description only.",
]


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def write_csv(path, rows):
    need(bool(rows), "Refuse an empty CSV without schema")
    with Path(path).open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted({key for row in rows for key in row}))
        writer.writeheader()
        writer.writerows(rows)


def checked_count(value, name):
    need(type(value) is int and value >= 0, "Expected nonnegative integer: " + name)
    return value


def bound_file(bundle_path, record):
    base = Path(bundle_path).resolve().parent
    path = (base / record["npz"]).resolve()
    need(base in path.parents, "NPZ escapes its bundle directory")
    need(sha(path) == record["npz_sha256"], "NPZ SHA256 differs: " + str(path))
    return path


def evaluation_policy(args, protocol):
    """Permit only the separately bound, known INTER_AREA representation repair."""
    amendment_path = getattr(args, "evaluation_amendment", None)
    if amendment_path is None:
        need(sha(__file__) == protocol["evaluation"]["source_sha256"], "Evaluator source is not sealed")
        return None, 0.0
    amendment = read(amendment_path)
    expected = dict(schema_version=1, kind="gt_fraction_upper_rounding",
                    original_protocol_sha256=ORIGINAL_PROTOCOL_SHA256,
                    original_evaluator_sha256=ORIGINAL_EVALUATOR_SHA256,
                    amended_evaluator_sha256=sha(__file__), producer_sha256=protocol["source_sha256"],
                    signal_bundle_sha256=sha(args.signal_bundle), parent_bundle_sha256=sha(args.parent_bundle),
                    gt_fraction_upper_tolerance=AREA_UPPER_TOLERANCE, operation="clip_upper_to_one",
                    reject_negative=True, require_positive_support_unchanged=True)
    for name, value in expected.items():
        need(type(amendment.get(name)) is type(value) and amendment[name] == value,
             "Unsupported or unbound evaluation amendment: " + name)
    need(sha(args.protocol) == ORIGINAL_PROTOCOL_SHA256, "Amendment must retain the exact original protocol")
    need(protocol["evaluation"]["source_sha256"] == ORIGINAL_EVALUATOR_SHA256,
         "Original protocol evaluator binding was modified")
    need(protocol["bundle_sha256"] == amendment["parent_bundle_sha256"], "Amended parent binding mismatch")
    return amendment, AREA_UPPER_TOLERANCE


def prepare_gt_fraction(fraction, upper_tolerance):
    """Correct only bounded positive upper overshoot, without changing support.

    OpenCV 4.10 INTER_AREA applied to a float64 all-one (1000,1500) mask
    returns up to 1.0000000377185645. The native area mask remains immutable;
    only this consumer's fraction magnitudes may be clipped in memory.
    """
    need(upper_tolerance in (0.0, AREA_UPPER_TOLERANCE), "Unsupported area tolerance")
    raw = np.asarray(fraction, dtype=np.float64)
    need(raw.size > 0 and np.isfinite(raw).all(), "GT fraction is empty or nonfinite")
    need(np.all(raw >= 0), "Negative GT fraction is not a supported rounding correction")
    need(np.all(raw <= 1+upper_tolerance), "GT fraction exceeds the declared upper rounding tolerance")
    corrected = np.minimum(raw, 1.0)
    support_unchanged = bool(np.array_equal(raw > 0, corrected > 0))
    need(support_unchanged, "GT-positive support changed during representation correction")
    record = dict(raw_minimum=float(raw.min()), raw_maximum=float(raw.max()),
                  raw_above_one=int((raw > 1).sum()), raw_below_zero=0, raw_nonfinite=0,
                  corrected_minimum=float(corrected.min()), corrected_maximum=float(corrected.max()),
                  positive_support_unchanged=support_unchanged, upper_tolerance=upper_tolerance)
    return corrected, record


def image_equal_auc(positive_images, negative_images):
    """Weighted Mann-Whitney AUROC; exact equal scores receive half credit.

    Each item is the nonempty 1-D score array for one original image. Images
    have total weight one; normalizing by image counts occurs in the final
    denominator. Empty class support returns None, not an invented AUC.
    """
    def prepare(images, label):
        values, weights, labels = [], [], []
        for image in images:
            image = np.asarray(image, dtype=np.float64)
            need(image.ndim == 1 and image.size > 0 and np.isfinite(image).all(),
                 "AUROC requires nonempty finite per-image arrays")
            values.append(image)
            weights.append(np.full(image.size, 1.0 / image.size, dtype=np.float64))
            labels.append(np.full(image.size, label, dtype=np.int8))
        return values, weights, labels

    p = prepare(positive_images, 1)
    n = prepare(negative_images, 0)
    if not positive_images or not negative_images:
        return None
    score = np.concatenate(p[0] + n[0])
    weight = np.concatenate(p[1] + n[1])
    labels = np.concatenate(p[2] + n[2])
    order = np.argsort(score, kind="stable")
    score, weight, labels = score[order], weight[order], labels[order]
    starts = np.r_[0, np.flatnonzero(score[1:] != score[:-1]) + 1]
    positive_weight = np.add.reduceat(weight * labels, starts)
    negative_weight = np.add.reduceat(weight * (1 - labels), starts)
    lower_negative_weight = np.cumsum(negative_weight) - negative_weight
    numerator = np.sum(positive_weight * (lower_negative_weight + 0.5 * negative_weight))
    denominator = np.sum(positive_weight) * np.sum(negative_weight)
    value = float(numerator / denominator)
    need(-1e-12 <= value <= 1 + 1e-12, "AUROC outside numerical range")
    return float(np.clip(value, 0, 1))


def fraction_summary(values):
    arrays = [np.asarray(value, dtype=np.float64) for value in values if len(value)]
    if not arrays:
        return dict(positive_gt_fraction_min=None, positive_gt_fraction_median=None,
                    positive_gt_fraction_max=None)
    pooled = np.concatenate(arrays)
    need(np.isfinite(pooled).all() and np.all((pooled > 0) & (pooled <= 1)), "Positive GT fractions invalid")
    return dict(positive_gt_fraction_min=float(pooled.min()),
                positive_gt_fraction_median=float(np.median(pooled)),
                positive_gt_fraction_max=float(pooled.max()))


def case_rows(case, arrays, fraction, target_reference, target_token):
    """Return per-case coverage plus score arrays for the fixed aggregation."""
    fraction = np.asarray(fraction, dtype=np.float64).reshape(1024)
    keep = arrays["keep"].reshape(1024)
    d1 = np.asarray(arrays["d1"], dtype=np.float64)
    label = case["label"]
    need(type(label) is int and label in (0, 1), "Label must be integer 0 or 1")
    need(np.isfinite(fraction).all() and np.all((fraction >= 0) & (fraction <= 1)), "GT fraction outside [0,1]")
    need(bool(fraction.any()) == bool(label), "Label and fractional GT support differ")
    scope_masks = {
        "TARGET458": keep & (arrays["winner_reference_indices"] == target_reference)
        & (arrays["winner_token_indices"] == target_token),
        "ALL_WINNERS": keep,
    }
    coverage, observations = [], []
    for scope in SCOPES:
        scoped = scope_masks[scope]
        candidates = scoped & (fraction > 0) if label else scoped.copy()
        for signal in SIGNALS:
            scores = np.asarray(arrays[signal], dtype=np.float64)
            valid = np.isfinite(scores)
            if signal in RING_SIGNALS:
                valid &= arrays["ring_valid"]
            selected = candidates & valid
            positive_count = int(selected.sum()) if label else 0
            negative_count = int(selected.sum()) if not label else 0
            row = {name: case[name] for name in ("key", "image", "class_name", "seed", "label")}
            row.update(scope=scope, signal=signal, source_tokens=1024,
                       kept_tokens=int(keep.sum()), scope_matching_tokens=int(scoped.sum()),
                       class_candidate_tokens=int(candidates.sum()),
                       valid_scope_tokens=int((scoped & valid).sum()),
                       invalid_scope_tokens=int((scoped & ~valid).sum()),
                       invalid_class_candidate_tokens=int((candidates & ~valid).sum()),
                       positive_tokens=positive_count, negative_tokens=negative_count,
                       excluded_anomaly_non_gt_tokens=int((scoped & (fraction == 0)).sum()) if label else 0,
                       zero_scope_matches=bool(not scoped.any()),
                       zero_class_candidates=bool(not candidates.any()),
                       zero_valid_class_support=bool(not selected.any()),
                       contributes_auc_class=bool(selected.any()),
                       positive_gt_fraction_summary="pooled_tokens_within_this_image")
            row.update(fraction_summary([fraction[selected]]) if label else fraction_summary([]))
            coverage.append(row)
            observations.append(dict(key=case["key"], image=case["image"], label=label,
                                     scope=scope, signal=signal, scores=scores[selected], d1=d1[selected],
                                     gt_fraction=fraction[selected] if label else np.empty(0)))
    return coverage, observations


def aggregate(cases, coverage, observations):
    metrics = []
    source_positive = sum(case["label"] == 1 for case in cases)
    source_negative = sum(case["label"] == 0 for case in cases)
    for scope in SCOPES:
        for signal in SIGNALS:
            rows = [row for row in coverage if row["scope"] == scope and row["signal"] == signal]
            items = [item for item in observations if item["scope"] == scope and item["signal"] == signal]
            need(len(rows) == len(items) == len(cases), "Coverage does not include every source image")
            positive = [item for item in items if item["label"] == 1 and len(item["scores"])]
            negative = [item for item in items if item["label"] == 0 and len(item["scores"])]
            auc = image_equal_auc([item["scores"] for item in positive], [item["scores"] for item in negative])
            baseline = image_equal_auc([item["d1"] for item in positive], [item["d1"] for item in negative])
            status = ("DEFINED" if positive and negative else
                      "NO_POSITIVE_OR_NEGATIVE_SUPPORT" if not positive and not negative else
                      "NO_POSITIVE_SUPPORT" if not positive else "NO_NEGATIVE_SUPPORT")
            result = dict(scope=scope, role="primary" if scope == "TARGET458" else "auxiliary",
                          signal=signal, direction="higher_is_more_suspicious", auc_status=status,
                          source_images=len(cases), source_anomalous_images=source_positive,
                          source_normal_images=source_negative,
                          contributing_positive_images=len(positive), contributing_negative_images=len(negative),
                          positive_tokens=sum(len(item["scores"]) for item in positive),
                          negative_tokens=sum(len(item["scores"]) for item in negative),
                          auroc_image_equal=auc, d1_auroc_same_support=baseline,
                          auroc_minus_d1=None if auc is None else auc-baseline,
                          weighting="uniform_image_then_uniform_valid_token_within_each_class",
                          positive_gt_fraction_summary="pooled_valid_positive_tokens_not_image_weighted")
            for label, prefix in ((1, "anomalous"), (0, "normal")):
                selected = [row for row in rows if row["label"] == label]
                result.update({prefix+"_images_zero_scope_matches": sum(row["zero_scope_matches"] for row in selected),
                               prefix+"_images_zero_class_candidates": sum(row["zero_class_candidates"] for row in selected),
                               prefix+"_images_zero_valid_support": sum(row["zero_valid_class_support"] for row in selected),
                               prefix+"_invalid_candidate_tokens": sum(row["invalid_class_candidate_tokens"] for row in selected)})
            result.update(fraction_summary([item["gt_fraction"] for item in positive]))
            metrics.append(result)
    return metrics


def validate_arrays(arrays, original):
    need(arrays["keep"].shape == (32, 32) and arrays["keep"].dtype == np.bool_, "Bad keep geometry/dtype")
    need(np.array_equal(arrays["keep"], original["keep"]), "Keep differs from original")
    for name in ("d1", "winner_reference_indices", "winner_token_indices", *SIGNALS, "ring_valid", "ring_support"):
        need(arrays[name].shape == (1024,), "Bad signal shape: " + name)
    need(arrays["d1"].dtype == np.float32 and np.isfinite(arrays["d1"]).all(), "Bad d1 dtype/values")
    need(np.array_equal(arrays["d1"], original["d8_pre"].reshape(1024)), "d1 differs from original K8")
    for name, upper in (("winner_reference_indices", 8), ("winner_token_indices", 8192)):
        need(arrays[name].dtype == np.int64 and np.all((arrays[name] >= 0) & (arrays[name] < upper)), "Bad winner indices")
    distances, indices = original["distances_by_ref"], original["indices_by_ref"]
    need(distances.shape == indices.shape == (8, 1024), "Bad parent per-reference arrays")
    expected_refs = distances.argmin(axis=0)
    expected_tokens = indices[expected_refs, np.arange(1024)]
    need(np.array_equal(arrays["winner_reference_indices"], expected_refs), "K8 reference winner differs")
    need(np.array_equal(arrays["winner_token_indices"], expected_tokens), "K8 token winner differs")
    for name in SIGNALS[:2]:
        need(arrays[name].dtype == np.float64 and np.isfinite(arrays[name]).all(), "Invalid complete signal: " + name)
    need(np.all((arrays["reverse_midrank"] >= 0) & (arrays["reverse_midrank"] <= 1)), "Midrank outside [0,1]")
    valid = arrays["ring_valid"]
    need(valid.dtype == np.bool_ and arrays["ring_support"].dtype == np.uint8, "Bad ring validity dtype")
    need(np.all(arrays["ring_support"] <= 8) and np.array_equal(valid, arrays["ring_support"] == 8), "Ring support/valid mismatch")
    for name in RING_SIGNALS:
        value = arrays[name]
        need(value.dtype == np.float32 and np.isfinite(value[valid]).all() and np.isnan(value[~valid]).all(), "Ring missingness/values differ")
    need(np.array_equal(arrays["ring_contradiction"][valid],
                        (arrays["ring_mean"] - arrays["d1"])[valid]), "Ring contradiction differs from float32 ring_mean-d1")


def run(args):
    start = time.monotonic()
    protocol, bundle, parent = read(args.protocol), read(args.signal_bundle), read(args.parent_bundle)
    cfg = protocol["evaluation"]
    amendment, fraction_tolerance = evaluation_policy(args, protocol)
    need(sha(args.parent_bundle) == protocol["bundle_sha256"] == cfg["parent_bundle_sha256"], "Parent bundle SHA mismatch")
    need(parent["status"] == "PASS" and bundle["status"] == "PASS", "Source bundle not PASS")
    need(bundle["protocol_sha256"] == sha(args.protocol), "Signal protocol binding mismatch")
    for name in ("source_sha256", "feature_manifest_sha256", "phase_a_audit_sha256"):
        need(bool(protocol[name]) and bundle[name] == protocol[name], "Signal binding mismatch: " + name)
    need(bundle["parent_bundle_sha256"] == sha(args.parent_bundle), "Signal parent binding mismatch")
    need(tuple(cfg["scopes"]) == SCOPES and tuple(cfg["signals"]) == SIGNALS, "Frozen scopes/signals/order differ")
    need(protocol["target_reference_index"] == 5 and protocol["focal_token_id"] == 458, "This diagnostic declares reference5/token458")
    keys = protocol["case_keys"]
    need(len(keys) == len(set(keys)) and [entry["key"] for entry in bundle["cases"]] == keys, "Case identities/order differ")
    lookup = {case["key"]: case for case in parent["cases"]}
    need(len(lookup) == len(parent["cases"]) and set(keys) <= set(lookup), "Parent cases duplicate or missing")
    cases = [lookup[key] for key in keys]
    need(len({case["image"] for case in cases}) == len(cases), "Repeated original image would invalidate image-equal units")
    for case in cases:
        need(type(case["label"]) is int and case["label"] in (0, 1), "Invalid case label")
    for name in ("cases", "anomalous", "normal", "max_wall_seconds", "max_output_bytes"):
        checked_count(cfg[name], name)
    need(len(cases) == cfg["cases"] and sum(case["label"] for case in cases) == cfg["anomalous"], "Anomalous/source denominator differs")
    need(len(cases)-sum(case["label"] for case in cases) == cfg["normal"], "Normal source denominator differs")
    need(cfg["max_wall_seconds"] > 0 and cfg["max_output_bytes"] > 0, "Zero evaluation budget")
    need(not args.out.exists(), "Refusing existing output")
    args.out.mkdir(parents=True, exist_ok=False)

    def budget():
        need(time.monotonic()-start <= cfg["max_wall_seconds"], "Evaluation wall-time cap")
        need(sum(path.stat().st_size for path in args.out.rglob("*") if path.is_file()) <= cfg["max_output_bytes"], "Evaluation output-byte cap")

    try:
        bound_file(args.signal_bundle, bundle["normal_counts"])
        coverage, observations, input_hashes, fraction_records = [], [], [], []
        for entry, case in zip(bundle["cases"], cases):
            need(entry["image"] == case["image"], "Case image binding differs")
            signal_path = bound_file(args.signal_bundle, entry)
            original_path = bound_file(args.parent_bundle, case)
            with np.load(signal_path, allow_pickle=False) as archive:
                arrays = {name: archive[name] for name in
                          ("d1", "keep", "winner_reference_indices", "winner_token_indices", *SIGNALS, "ring_valid", "ring_support")}
            with np.load(original_path, allow_pickle=False) as archive:
                original = {name: archive[name] for name in
                            ("gt448", "gt_frac32", "keep", "d8_pre", "distances_by_ref", "indices_by_ref")}
            need(original["gt448"].shape == (448, 448) and original["gt_frac32"].shape == (32, 32), "GT geometry differs")
            need(bool(original["gt448"].any()) == bool(case["label"]), "Label and native-projected GT support differ")
            validate_arrays(arrays, original)
            fraction, fraction_record = prepare_gt_fraction(original["gt_frac32"], fraction_tolerance)
            fraction_records.append(dict(key=case["key"], image=case["image"], **fraction_record))
            rows, items = case_rows(case, arrays, fraction, protocol["target_reference_index"], protocol["focal_token_id"])
            coverage.extend(rows)
            observations.extend(items)
            input_hashes.append(dict(key=case["key"], signal_npz_sha256=entry["npz_sha256"], parent_npz_sha256=case["npz_sha256"]))
            budget()
        metrics = aggregate(cases, coverage, observations)
        need(len(metrics) == 8 and len(coverage) == len(cases)*8, "Expected complete scope/signal matrix")
        write_csv(args.out / "metrics.csv", metrics)
        write_csv(args.out / "coverage.csv", coverage)
        budget()
        summary = dict(status="COMPLETE", utc=datetime.now(timezone.utc).isoformat(),
                       source_sha256=sha(__file__), protocol_sha256=sha(args.protocol),
                       signal_bundle_sha256=sha(args.signal_bundle), parent_bundle_sha256=sha(args.parent_bundle),
                       phase_a_audit_sha256=protocol["phase_a_audit_sha256"],
                       source_images=len(cases), source_anomalous_images=cfg["anomalous"], source_normal_images=cfg["normal"],
                       scopes=list(SCOPES), signals=list(SIGNALS), metric_records=len(metrics), coverage_records=len(coverage),
                       target_reference_index=5, target_token_id=458, model_forwards=0, training_updates=0,
                       threshold_searches=0, sign_selection=False, dataset_role="exposed_development",
                       metrics=metrics, input_case_hashes=input_hashes,
                       normal_counts_npz_sha256=bundle["normal_counts"]["npz_sha256"],
                       evaluation_amendment_sha256=sha(args.evaluation_amendment) if amendment else None,
                       evaluation_amendment=amendment,
                       gt_fraction_representation=dict(
                           operation="clip_upper_to_one_in_memory_only" if amendment else "strict_unit_interval",
                           upper_tolerance=fraction_tolerance, cases_checked=len(fraction_records),
                           raw_minimum=min(record["raw_minimum"] for record in fraction_records),
                           raw_maximum=max(record["raw_maximum"] for record in fraction_records),
                           images_with_upper_overshoot=sum(record["raw_above_one"] > 0 for record in fraction_records),
                           tokens_with_upper_overshoot=sum(record["raw_above_one"] for record in fraction_records),
                           positive_support_unchanged=all(record["positive_support_unchanged"] for record in fraction_records),
                           source_arrays_overwritten=False, records=fraction_records),
                       formula_audit_status="NOT_PERFORMED_BY_THIS_EVALUATOR",
                       weighting="Within each class, uniformly sample a nonempty original image, then uniformly sample its valid selected tokens.",
                       gt_fraction_summary="Min/median/max pool valid positive tokens; these distribution summaries are not image-weighted.",
                       limitations=LIMITATIONS, elapsed_seconds=time.monotonic()-start,
                       output_sha256={name: sha(args.out / name) for name in ("metrics.csv", "coverage.csv")})
        summary_bytes = len((json.dumps(summary, indent=2, allow_nan=False)+"\n").encode())
        existing_bytes = sum(path.stat().st_size for path in args.out.rglob("*") if path.is_file())
        need(existing_bytes+summary_bytes <= cfg["max_output_bytes"], "Summary would exceed output-byte cap")
        budget()
        save(args.out / "summary.json", summary)
    except Exception as error:
        save(args.out / "failure.json", dict(status="FAILED", error_type=type(error).__name__, error=str(error),
                                             elapsed_seconds=time.monotonic()-start, source_sha256=sha(__file__)))
        raise
    print(json.dumps({name: summary[name] for name in ("status", "source_images", "metric_records", "coverage_records", "elapsed_seconds")}))


def self_test():
    raw = np.array([0., .2, 1., 1.+3.77185645e-8], dtype=np.float64)
    copied = raw.copy()
    fixed, rounding = prepare_gt_fraction(raw, AREA_UPPER_TOLERANCE)
    need(np.array_equal(raw, copied) and np.array_equal(raw > 0, fixed > 0), "Area repair mutated raw data or support")
    need(fixed[-1] == 1 and rounding["raw_above_one"] == 1, "Known bounded overshoot was not clipped")
    for invalid, tolerance in ((np.array([-1e-16]), AREA_UPPER_TOLERANCE),
                               (np.array([1+2*AREA_UPPER_TOLERANCE]), AREA_UPPER_TOLERANCE),
                               (np.array([np.nan]), AREA_UPPER_TOLERANCE),
                               (raw, 0.0)):
        try:
            prepare_gt_fraction(invalid, tolerance)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid or unamended area fraction was accepted")
    need(image_equal_auc([np.array([1.])], [np.array([0.])]) == 1, "Perfect direction")
    need(image_equal_auc([np.array([0.])], [np.array([1.])]) == 0, "Direction must not flip")
    need(image_equal_auc([np.array([1., 1.])], [np.array([1.])]) == 0.5, "Tie credit")
    need(image_equal_auc([np.array([0., 2.]), np.array([2.])], [np.array([1.])]) == 0.75, "Image-equal weighting")
    need(image_equal_auc([np.repeat([0., 2.], 9), np.array([2.])], [np.array([1.])]) == 0.75, "Duplicating within-image tokens changed image weight")
    need(image_equal_auc([], [np.array([1.])]) is None, "Empty positive class must be NA")
    rng = np.random.default_rng(917)
    for _ in range(15):
        pos = [rng.integers(0, 4, size=n).astype(float) for n in (1, 3, 5)]
        neg = [rng.integers(0, 4, size=n).astype(float) for n in (2, 4)]
        direct = np.mean([np.mean((a[:, None] > b[None, :]) + 0.5*(a[:, None] == b[None, :])) for a in pos for b in neg])
        need(abs(image_equal_auc(pos, neg)-direct) < 1e-14, "Weighted AUC differs from explicit image-pair enumeration")
    def fixture(key, label, target):
        case = dict(key=key, image=key, class_name="synthetic", seed=17, label=label)
        arrays = dict(keep=np.ones((32, 32), bool), d1=np.arange(1024, dtype=np.float32)/1024,
                      winner_reference_indices=np.full(1024, 5, np.int64),
                      winner_token_indices=np.full(1024, 458 if target else 459, np.int64),
                      excess_loo_occupancy=np.full(1024, float(label)),
                      reverse_midrank=np.arange(1024, dtype=np.float64)/1023,
                      ring_valid=np.ones(1024, bool), ring_mean=np.full(1024, label, np.float32),
                      ring_contradiction=np.full(1024, label, np.float32))
        fraction = np.zeros((32, 32), np.float32)
        if label:
            fraction.flat[:2] = [.1, .9]
        arrays["ring_valid"][0] = False
        arrays["ring_mean"][0] = arrays["ring_contradiction"][0] = np.nan
        return case, arrays, fraction
    fixtures = [fixture("p", 1, True), fixture("n", 0, True), fixture("n-no-match", 0, False)]
    coverage, observations = [], []
    for case, arrays, fraction in fixtures:
        rows, items = case_rows(case, arrays, fraction, 5, 458)
        coverage.extend(rows); observations.extend(items)
    metrics = aggregate([item[0] for item in fixtures], coverage, observations)
    target_ring = next(row for row in metrics if row["scope"] == "TARGET458" and row["signal"] == "ring_contradiction")
    need(target_ring["source_normal_images"] == 2 and target_ring["contributing_negative_images"] == 1, "Zero matches hidden in source denominator")
    need(target_ring["positive_tokens"] == 1 and target_ring["negative_tokens"] == 1023, "Ring valid support incorrect")
    need(target_ring["normal_images_zero_scope_matches"] == 1, "Zero-match coverage missing")
    need(target_ring["auroc_image_equal"] == 1 and abs(target_ring["d1_auroc_same_support"]-0.5/1023) < 1e-14, "d1 baseline did not use exactly the selected ring support")
    need(len(coverage) == 24 and len(metrics) == 8, "Incomplete synthetic matrix")
    non_gt = next(row for row in coverage if row["key"] == "p" and row["scope"] == "TARGET458" and row["signal"] == "reverse_midrank")
    need(non_gt["positive_tokens"] == 2 and non_gt["negative_tokens"] == 0 and non_gt["excluded_anomaly_non_gt_tokens"] == 1022, "Anomaly background became negative")
    try:
        checked_count(1.9, "synthetic")
    except ValueError:
        pass
    else:
        raise AssertionError("Fractional integer declaration accepted")
    print("PASS: bounded upper-only area repair/rejections/support invariance, image-equal tied AUROC, explicit pair enumeration, fixed direction, missing support, ring-specific paired d1, GT exclusions; zero scientific cases")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "signal-bundle", "parent-bundle", "out"):
        parser.add_argument("--"+name, type=Path)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--evaluation-amendment", type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        need(all(getattr(args, name) is not None for name in ("protocol", "signal_bundle", "parent_bundle", "out")), "All paths required")
        run(args)
