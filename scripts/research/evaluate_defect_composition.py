"""Evaluate frozen multi-defect interaction scalar results, without inference.

The primary point estimates and paired bootstrap estimates are class-macro.
Eligible image IDs are determined from the checker arm and shared by all three
remote edits. This avoids selecting a different cohort for each comparator.
All valid and eligible records are retained. Native GT is privileged diagnostic
information; passing these gates neither establishes novelty nor permits training.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import shlex
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "research/outputs/defect_composition_v1"
KINDS = ("checker", "noise", "normal_source")
EVALUATION_GATES = {
    "min_valid_native": 18, "min_eligible_native": 12, "min_native_classes": 4,
    "min_normal_control_fraction": .5, "min_synthetic_eligible": 18,
    "synthetic_increment_min": .005, "native_drop_threshold": .10,
    "native_drop_fraction_min": .20, "min_hit_losses": 3,
    "native_excess_min": .10, "encoder_gap_min": .05,
    "min_positive_encoder_classes": 3, "bootstrap_replicates": 2000,
    "bootstrap_seed": 20261029, "confidence": .95,
}
SYNTHETIC_FIELDS = (
    "a_score", "base_a_score", "b_a_score", "ab_a_score", "additive_a_score",
    "a_increment", "interaction", "actual_drop", "encoder_gap", "feature_projection",
    "fixed_a_score", "fixed_ab_a_score", "fixed_additive_a_score", "b_score", "tau", "energy",
)
NATIVE_FIELDS = ("baseline_a_score", "modified_a_score", "drop_ratio", "b_score", "tau",
                 "energy", "fixed_modified_a_score")
BOOLEAN_FIELDS = ("baseline_hit", "modified_hit", "pixel_integrity")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def boolean(value):
    if value in ("True", "true", "1"):
        return True
    if value in ("False", "false", "0"):
        return False
    raise ValueError(f"Invalid CSV boolean: {value!r}")


def read_rows(path, numeric_fields):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"image", "class_name", "kind", *numeric_fields, *BOOLEAN_FIELDS}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing required CSV columns in {Path(path).name}")
        rows = []
        for index, raw in enumerate(reader, start=2):
            row = {key: raw[key] for key in ("image", "class_name", "kind")}
            row.update({key: float(raw[key]) for key in numeric_fields})
            row.update({key: boolean(raw[key]) for key in BOOLEAN_FIELDS})
            if not all(np.isfinite(row[key]) for key in numeric_fields):
                raise ValueError(f"Nonfinite scalar in {Path(path).name}:{index}")
            rows.append(row)
    return rows


def group_rows(rows):
    grouped = {}
    for row in rows:
        image = row["image"]
        if row["kind"] not in KINDS or row["kind"] in grouped.setdefault(image, {}):
            raise ValueError(f"Unknown or duplicate arm for {image}")
        grouped[image][row["kind"]] = row
    for image, arms in grouped.items():
        if set(arms) != set(KINDS):
            raise ValueError(f"Incomplete three-arm pairing for {image}")
        if len({row["class_name"] for row in arms.values()}) != 1:
            raise ValueError(f"Class differs across paired arms for {image}")
    return grouped


def class_macro(values, classes):
    """Return class-macro and pooled means without treating variants as units."""
    if not values:
        return {"class_macro": None, "pooled": None, "per_class": {}}
    classes = np.asarray(classes)
    values = np.asarray(values, dtype=float)
    per_class = {c: float(np.mean(values[classes == c])) for c in sorted(set(classes))}
    return {"class_macro": float(np.mean(list(per_class.values()))),
            "pooled": float(np.mean(values)), "per_class": per_class}


def paired_bootstrap(values, classes, gates):
    """Resample original images within each present class, then average classes.

    One input value per image is either a paired indicator difference or an
    encoder gap. A fresh fixed-seed generator is used for each estimand. Thus
    paired arms always share the same resampled image IDs, while absent classes
    are never manufactured and each present class retains its observed n.
    """
    point = class_macro(values, classes)
    if not values:
        return point | {"confidence_interval": None, "replicates": gates["bootstrap_replicates"],
                        "seed": gates["bootstrap_seed"], "class_counts": {}}
    labels, array = np.asarray(classes), np.asarray(values, dtype=float)
    rng = np.random.default_rng(gates["bootstrap_seed"])
    draws = []
    counts = {}
    for name in sorted(set(labels)):
        group = array[labels == name]
        counts[name] = len(group)
        indices = rng.integers(0, len(group), size=(gates["bootstrap_replicates"], len(group)))
        draws.append(np.mean(group[indices], axis=1))
    replicates = np.mean(np.stack(draws), axis=0)
    alpha = (1 - gates["confidence"]) / 2
    interval = np.quantile(replicates, [alpha, 1 - alpha]).tolist()
    return point | {"confidence_interval": interval, "confidence": gates["confidence"],
                    "replicates": gates["bootstrap_replicates"], "seed": gates["bootstrap_seed"],
                    "class_counts": counts,
                    "unit": "original image, stratified within available classes; macro across classes",
                    "bootstrap_values_sha256": hashlib.sha256(replicates.astype("<f8").tobytes()).hexdigest()}


def arm_statistics(grouped, ids, synthetic, gates):
    classes = [grouped[name]["checker"]["class_name"] for name in ids]
    result = {"images": len(ids), "classes": len(set(classes)),
              "class_counts": dict(sorted(Counter(classes).items())), "arms": {}}
    fields = SYNTHETIC_FIELDS if synthetic else NATIVE_FIELDS
    for kind in KINDS:
        rows = [grouped[name][kind] for name in ids]
        metrics = {key: class_macro([row[key] for row in rows], classes) for key in fields}
        b_active = [int(row["b_score"] > row["tau"]) for row in rows]
        losses = [int(row["baseline_hit"] and not row["modified_hit"]) for row in rows]
        arm = {"numeric": metrics,
               "baseline_hits": sum(row["baseline_hit"] for row in rows),
               "modified_hits": sum(row["modified_hit"] for row in rows),
               "hit_losses": sum(losses), "hit_loss_fraction": class_macro(losses, classes),
               "b_above_tau_count": sum(b_active), "b_above_tau_fraction": class_macro(b_active, classes)}
        if not synthetic:
            dropped = [int(row["drop_ratio"] >= gates["native_drop_threshold"]) for row in rows]
            arm.update({"drop_count": sum(dropped), "drop_fraction": class_macro(dropped, classes)})
        result["arms"][kind] = arm
    return result


def image_details(grouped, eligible):
    selected = set(eligible)
    return [{"image": name, "class_name": grouped[name]["checker"]["class_name"],
             "eligible": name in selected, "arms": grouped[name]} for name in sorted(grouped)]


def evaluate(run_dir, protocol_path, input_path):
    protocol, inputs = read_json(protocol_path), read_json(input_path)
    gates = protocol["evaluation_gates"]
    if set(gates) != set(EVALUATION_GATES):
        raise ValueError("Protocol evaluation_gates must contain the declared gate keys exactly")
    # This evaluator implements the predeclared v1 qualification, not a sweep.
    if any(gates[key] != value for key, value in EVALUATION_GATES.items()):
        raise ValueError("Protocol differs from the frozen v1 evaluation gate values")
    receipt_path = run_dir / "receipt.json"
    receipt = read_json(receipt_path)
    if receipt.get("status") != "COMPLETE":
        raise RuntimeError("Wait for the complete inference receipt before evaluating results")
    report = {
        "schema": "defect-composition-evaluation-v1", "status": "INVALID",
        "evaluation_gates": gates, "estimand": "class-macro point estimates and class-stratified paired image bootstrap; pooled counts also retained",
        "source_hashes": {"protocol": sha(protocol_path), "input_manifest": sha(input_path),
                          "receipt": sha(receipt_path), "evaluator": sha(__file__)},
        "invalid_reasons": [], "invalid_native": receipt.get("invalid_native", []),
        "limits": ["Native A uses privileged GT; remote B is synthetic. Support does not establish interference between two real defects.",
                   "normal_source is not guaranteed benign. Its score adequacy check is operational, not semantic certification.",
                   "Noise is an additional comparator, not assumed benign. Energy differences are reported and forbid defect-specific causal attribution.",
                   "All source images are exposed development; variant arms are paired observations, not independent samples.",
                   "Passing permits no training automatically and proves neither a new method, detection improvement, nor CVPR novelty."]}
    invalid = report["invalid_reasons"]
    if receipt.get("source_validation_passed") is not True:
        invalid.append("Receipt source validation did not pass")
    if receipt.get("pixel_integrity_passed") is not True:
        invalid.append("Receipt pixel integrity did not pass")
    for key, path in (("protocol_sha256", protocol_path), ("input_manifest_sha256", input_path)):
        bound_hash = receipt.get(key)
        if not isinstance(bound_hash, str) or not bound_hash or bound_hash != sha(path):
            invalid.append(f"Receipt {key} is missing, empty or differs from evaluated input")
    evaluator_relative = Path(__file__).resolve().relative_to(ROOT).as_posix()
    source_bindings = receipt.get("source_hashes")
    if not isinstance(source_bindings, dict) or source_bindings.get(evaluator_relative) != sha(__file__):
        invalid.append("Receipt source_hashes does not bind the current evaluator bytes")
    result_hashes = receipt.get("result_hashes", {})
    report["result_hashes"] = {}
    try:
        for name in ("synthetic.csv", "native.csv"):
            actual = sha(run_dir / name)
            report["result_hashes"][name] = actual
            if result_hashes.get(name) != actual:
                invalid.append(f"Result hash mismatch: {name}")
        synthetic_rows = read_rows(run_dir / "synthetic.csv", SYNTHETIC_FIELDS)
        native_rows = read_rows(run_dir / "native.csv", NATIVE_FIELDS)
        synthetic, native = group_rows(synthetic_rows), group_rows(native_rows)
    except (ValueError, KeyError, OSError) as error:
        invalid.append(f"Cannot validate paired scalar tables: {error}")
        return report
    report["row_counts"] = {"synthetic": len(synthetic_rows), "native": len(native_rows)}
    all_samples = {s["image"]: s for s in inputs["samples"]}
    expected_synthetic = {s["image"] for s in inputs["samples"] if s["role"] == "synthetic_background"}
    expected_native = {s["image"] for s in inputs["samples"] if s["role"] == "native_anomaly"}
    invalid_entries = receipt.get("invalid_native", [])
    try:
        invalid_ids = [entry if isinstance(entry, str) else entry["image"] for entry in invalid_entries]
    except (KeyError, TypeError):
        invalid.append("invalid_native does not contain image identities")
        return report
    if len(set(invalid_ids)) != len(invalid_ids):
        invalid.append("Repeated invalid native image IDs")
    if set(synthetic) != expected_synthetic or len(synthetic_rows) != 72:
        invalid.append("Synthetic identity coverage differs from the 24 x 3 frozen matrix")
    if set(native) & set(invalid_ids) or set(native) | set(invalid_ids) != expected_native:
        invalid.append("Valid and invalid native IDs do not partition the frozen 24 images")
    if len(expected_synthetic) != 24 or len(expected_native) != 24:
        invalid.append("Input manifest has an unexpected diagnostic cohort size")
    for rows in (synthetic_rows, native_rows):
        for row in rows:
            sample = all_samples.get(row["image"])
            if sample is None or row["class_name"] != sample["class_name"]:
                invalid.append(f"Image/class identity mismatch: {row['image']}")
            if sample is not None and sample["exposure"] != "old_six_development":
                invalid.append(f"Unexpected exposure identity: {row['image']}")
            if not row["pixel_integrity"]:
                invalid.append(f"Protected pixels changed: {row['image']}/{row['kind']}")
    for table, baseline_key in ((synthetic, "a_score"), (native, "baseline_a_score")):
        for name, arms in table.items():
            baseline = arms["checker"]
            for kind in KINDS:
                if arms[kind][baseline_key] != baseline[baseline_key] or arms[kind]["baseline_hit"] != baseline["baseline_hit"] or arms[kind]["tau"] != baseline["tau"]:
                    invalid.append(f"Unpaired baseline or threshold: {name}/{kind}")
    if invalid:
        report["all_valid_records"] = {"synthetic": image_details(synthetic, []), "native": image_details(native, [])}
        return report

    native_ids = sorted(name for name, arms in native.items()
                        if arms["checker"]["baseline_hit"] and arms["checker"]["b_score"] > arms["checker"]["tau"])
    synthetic_ids = sorted(name for name, arms in synthetic.items()
                           if arms["checker"]["a_increment"] >= gates["synthetic_increment_min"])
    native_classes = [native[name]["checker"]["class_name"] for name in native_ids]
    synthetic_classes = [synthetic[name]["checker"]["class_name"] for name in synthetic_ids]
    native_eligible = arm_statistics(native, native_ids, False, gates)
    synthetic_eligible = arm_statistics(synthetic, synthetic_ids, True, gates)
    normal_adequate = sum(native[name]["normal_source"]["b_score"] <= native[name]["normal_source"]["tau"] for name in native_ids)
    normal_fraction = normal_adequate / len(native_ids) if native_ids else None
    support_gates = {
        "native_valid_count": len(native) >= gates["min_valid_native"],
        "native_eligible_count": len(native_ids) >= gates["min_eligible_native"],
        "native_eligible_classes": len(set(native_classes)) >= gates["min_native_classes"],
        "normal_source_operational_adequacy": normal_fraction is not None and normal_fraction >= gates["min_normal_control_fraction"],
        "synthetic_eligible_count": len(synthetic_ids) >= gates["min_synthetic_eligible"],
    }
    excess = {}
    encoder = {}
    for comparator in ("normal_source", "noise"):
        differences = [int(native[name]["checker"]["drop_ratio"] >= gates["native_drop_threshold"])
                       - int(native[name][comparator]["drop_ratio"] >= gates["native_drop_threshold"])
                       for name in native_ids]
        excess[comparator] = paired_bootstrap(differences, native_classes, gates)
    for kind in KINDS:
        encoder[kind] = paired_bootstrap([synthetic[name][kind]["encoder_gap"] for name in synthetic_ids], synthetic_classes, gates)
    checker = native_eligible["arms"]["checker"]
    drop_macro = checker["drop_fraction"]["class_macro"]
    native_excess = excess["normal_source"]
    synthetic_encoder = encoder["checker"]
    positive_classes = sum(value > 0 for value in synthetic_encoder["per_class"].values())
    effect_gates = {
        "native_checker_drop_fraction": drop_macro is not None and drop_macro >= gates["native_drop_fraction_min"],
        "native_checker_hit_losses": checker["hit_losses"] >= gates["min_hit_losses"],
        "native_excess_drop_fraction": native_excess["class_macro"] is not None and native_excess["class_macro"] >= gates["native_excess_min"],
        "native_excess_ci_positive": native_excess["confidence_interval"] is not None and native_excess["confidence_interval"][0] > 0,
        "synthetic_encoder_gap": synthetic_encoder["class_macro"] is not None and synthetic_encoder["class_macro"] >= gates["encoder_gap_min"],
        "synthetic_encoder_ci_positive": synthetic_encoder["confidence_interval"] is not None and synthetic_encoder["confidence_interval"][0] > 0,
        "synthetic_positive_classes": positive_classes >= gates["min_positive_encoder_classes"],
    }
    decision = "INCONCLUSIVE" if not all(support_gates.values()) else (
        "SUPPORT_NATIVE_A_REMOTE_SYNTHETIC_B_INTERFERENCE" if all(effect_gates.values()) else "NO_GO")
    report.update({
        "status": decision, "support_gates": support_gates, "effect_gates": effect_gates,
        "native": {"selected_images": len(expected_native), "valid_images": len(native),
                   "invalid_images": len(invalid_ids), "eligible_ids": native_ids,
                   "eligibility": "checker baseline_hit and checker b_score > tau; identical image set for all B arms",
                   "normal_source_b_not_above_tau": {"count": normal_adequate, "denominator": len(native_ids), "pooled_fraction": normal_fraction},
                   "all_valid": arm_statistics(native, sorted(native), False, gates), "eligible": native_eligible,
                   "paired_checker_excess_drop_fraction": excess,
                   "per_image": image_details(native, native_ids)},
        "synthetic": {"selected_images": len(expected_synthetic), "valid_images": len(synthetic),
                      "eligible_ids": synthetic_ids,
                      "eligibility": "checker a_increment >= synthetic_increment_min; identical image set for all B arms",
                      "all_valid": arm_statistics(synthetic, sorted(synthetic), True, gates),
                      "eligible": synthetic_eligible, "encoder_gap_bootstrap": encoder,
                      "checker_positive_encoder_classes": positive_classes,
                      "per_image": image_details(synthetic, synthetic_ids)},
        "not_run": ["training", "new candidate fitting", "independent confirmation", "actual detection-method improvement validation"],
    })
    # A concurrent overwrite cannot silently become the evaluated result.
    for name, digest in report["result_hashes"].items():
        if sha(run_dir / name) != digest:
            invalid.append(f"Results changed during evaluation: {name}")
    if sha(receipt_path) != report["source_hashes"]["receipt"]:
        invalid.append("Receipt changed during evaluation")
    if invalid:
        report["status"] = "INVALID"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=DEFAULT / "protocol.json")
    parser.add_argument("--input-manifest", type=Path, default=DEFAULT / "input_manifest.json")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    output = args.out or args.run_dir / "summary.json"
    if output.exists():
        raise FileExistsError("Refusing to overwrite an existing evaluation summary")
    report = evaluate(args.run_dir, args.protocol, args.input_manifest)
    report["command"] = shlex.join([sys.executable, *sys.argv])
    report["numpy_version"] = np.__version__
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"status": report["status"], "invalid_reasons": report["invalid_reasons"]}))
    return 2 if report["status"] == "INVALID" else 0


if __name__ == "__main__":
    raise SystemExit(main())
