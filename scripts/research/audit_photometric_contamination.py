"""Independently audit the frozen photometric-contamination Stage A.

This same-AI, separate-agent implementation imports neither producer module.
It checks the complete result table and all summary fields, then independently
rebuilds only the 24 fixtures specified before results. It is not human review
or a second full experiment. Existing receipts are never overwritten.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import tarfile
import time

THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
for variable in THREAD_VARIABLES:
    os.environ[variable] = "1"
import numpy as np
from PIL import Image, __version__ as pillow_version

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "research/outputs/photometric_contamination_v1"
METRICS = ("gain", "frozen_clean_gain", "self_contamination_loss", "defect_error",
           "spillover", "parameter_drift", "clean_rmse", "normal_tail_ratio",
           "clean_p99", "edited_normal_p99")
IDENTITY = ("image", "class_name", "nuisance", "side", "amplitude", "pattern",
            "placement", "method")
NUMERIC = METRICS + ("outside_range_fraction", "min_reference_variance")
TOLERANCES = {"summary_absolute": 1e-10, "fixture_absolute": 1e-8,
              "fixture_relative": 1e-7, "stability_parameter_max": 1e-6,
              "stability_gain_max": 1e-5}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def file_digest(path):
    return digest(Path(path).read_bytes())


def row_key(row):
    return tuple(int(row[k]) if k == "side" else float(row[k]) if k == "amplitude"
                 else row[k] for k in IDENTITY)


def recompute_summary(rows, protocol):
    """Column-array reductions independent of the producer's row aggregators."""
    columns = {key: np.array([float(r[key]) for r in rows]) for key in NUMERIC}
    labels = {key: np.array([r[key] for r in rows])
              for key in ("image", "class_name", "method", "pattern", "placement")}
    gate = protocol["gates"]
    masks = {method: labels["method"] == method for method in protocol["methods"]}
    primary = labels["pattern"] == gate["primary_pattern"]
    ids = sorted(set(labels["image"]))

    def avg(mask, key):
        values = columns[key][mask]
        return float(np.sum(values, dtype=np.float64) / values.size)

    methods = {m: {key: avg(mask, key) for key in METRICS}
               | {"gain_p05": float(np.percentile(columns["gain"][mask], 5))}
               for m, mask in masks.items()}
    primary_keys = ("gain", "frozen_clean_gain", "self_contamination_loss",
                    "defect_error", "parameter_drift", "spillover")
    primary_methods = {m: {key: avg(mask & primary, key) for key in primary_keys}
                       for m, mask in masks.items()}
    robust = ("huber", "trimmed10")
    margins = {image: {control: avg(masks["block_ols"] & primary & (labels["image"] == image), "gain")
                               - avg(masks[control] & primary & (labels["image"] == image), "gain")
                       for control in robust} for image in ids}
    ols_losses = columns["self_contamination_loss"][masks["ols"] & primary]
    fraction = float(np.count_nonzero(ols_losses >= gate["ols_gain_loss_threshold"]) / len(ols_losses))
    margin_count = sum(min(pair.values()) >= gate["per_background_mean_gain_margin_vs_each_robust"]
                       for pair in margins.values())
    ratios = {}
    for control in robust:
        ratios[control] = {key: methods["block_ols"][key] / max(methods[control][key], 1e-15)
                           for key in ("defect_error", "clean_rmse", "normal_tail_ratio",
                                       "clean_p99", "edited_normal_p99")}
        ratios[control]["defect_error"] = primary_methods["block_ols"]["defect_error"] / max(primary_methods[control]["defect_error"], 1e-15)
    boundary_p05 = float(np.percentile(columns["gain"][masks["block_ols"] & (labels["placement"] == "boundary")], 5))
    checker = labels["pattern"] == gate["negative_control_pattern"]
    checker_deviation = max(abs(avg(masks["block_ols"] & checker & (labels["image"] == name), "gain") - 1) for name in ids)
    gates = {
        "ols_contamination_material": fraction >= gate["necessary_ols_fraction"],
        "gain_margin_on_18_backgrounds": margin_count >= gate["minimum_backgrounds_with_margin"],
        "defect_error_improved_vs_both": max(ratios[c]["defect_error"] for c in robust) <= gate["mean_relative_defect_error_ratio_vs_each_robust_max"],
        "clean_rmse_preserved": max(ratios[c]["clean_rmse"] for c in robust) <= gate["clean_rmse_ratio_vs_each_robust_max"],
        "normal_tail_preserved": max(ratios[c]["edited_normal_p99"] for c in robust) <= gate["mean_normal_tail_ratio_vs_each_robust_max"],
        "clean_tail_preserved": max(ratios[c]["clean_p99"] for c in robust) <= gate["mean_clean_p99_ratio_vs_each_robust_max"],
        "boundary_gain_preserved": boundary_p05 >= gate["boundary_gain_p05_min"],
        "checker_negative_control_preserved": checker_deviation <= gate["checker_gain_max_absolute_deviation"],
    }
    by_class = {c: {m: {key: avg(mask & (labels["class_name"] == c), key)
                        for key in ("gain", "defect_error", "clean_rmse")}
                    for m, mask in masks.items()} for c in protocol["classes"]}
    by_placement = {pl["name"]: {m: avg(mask & (labels["placement"] == pl["name"]), "gain")
                                for m, mask in masks.items()} for pl in protocol["placements"]}
    return {"status": "GO_TO_REAL_DEVELOPMENT" if all(gates.values()) else "STOP_CURRENT_PHOTOMETRIC_LEARNING_MOTIVATION",
            "backgrounds": len(ids), "method_rows": len(rows), "methods": methods,
            "primary_methods": primary_methods, "gates": gates,
            "ols_self_contamination_loss_at_least_5pct_fraction": fraction,
            "backgrounds_with_margin": margin_count, "ratios_vs_robust": ratios,
            "boundary_gain_p05": boundary_p05,
            "checker_max_background_gain_deviation": checker_deviation,
            "per_background_gain_margins": margins, "per_class": by_class,
            "per_placement_gain": by_placement,
            "max_outside_range_fraction": float(np.max(columns["outside_range_fraction"])),
            "min_reference_variance": float(np.min(columns["min_reference_variance"]))}


def compare_tree(expected, observed, failures, stats, path="summary"):
    if isinstance(expected, dict):
        if set(expected) != set(observed):
            failures.append(f"{path}: keys differ")
        for key in expected.keys() & observed.keys():
            compare_tree(expected[key], observed[key], failures, stats, f"{path}.{key}")
    elif isinstance(expected, (bool, str)) or expected is None:
        stats["categorical_fields"] += 1
        if expected != observed:
            failures.append(f"{path}: {expected!r} != {observed!r}")
    else:
        stats["numeric_fields"] += 1
        difference = abs(float(expected) - float(observed))
        stats["max_absolute_error"] = max(stats["max_absolute_error"], difference)
        if not np.isfinite(difference) or difference > TOLERANCES["summary_absolute"]:
            failures.append(f"{path}: difference {difference}")


def scalar_fit(x, y, weights):
    """Centered unnormalized weighted sums, unlike the normalized-dot producer."""
    total = np.sum(weights)
    mx, my = np.sum(weights * x) / total, np.sum(weights * y) / total
    xx = np.sum(weights * (x - mx) ** 2)
    if xx / total < 1e-10:
        return np.array([1., np.sum(weights * (y - x)) / total])
    slope = np.clip(np.sum(weights * (x - mx) * (y - my)) / xx, .5, 2.)
    return np.array([slope, my - slope * mx])


def fit_independent(reference, observation, method, iterations):
    x, y = reference.reshape(-1, 3), observation.reshape(-1, 3)
    fitted = np.empty((2, 3))
    for channel in range(3):
        a, b = x[:, channel], y[:, channel]
        theta = scalar_fit(a, b, np.ones(len(a)))
        if method in ("huber", "trimmed10"):
            for _ in range(iterations):
                residual = b - theta[0] * a - theta[1]
                if method == "huber":
                    mad = np.median(np.abs(residual - np.median(residual)))
                    threshold = 1.345 * max(mad / .67449, .005)
                    weights = np.minimum(1., threshold / np.maximum(np.abs(residual), np.finfo(float).tiny))
                else:
                    order = np.argsort(np.abs(residual), kind="stable")
                    weights = np.zeros(len(a))
                    weights[order[:max(1, int(np.floor(.9 * len(a))))]] = 1.
                updated = scalar_fit(a, b, weights)
                change = np.max(np.abs(updated - theta))
                theta = updated
                if change <= 1e-9:
                    break
        fitted[:, channel] = theta
    return fitted


def correction(reference, observation, method, true_parameters, grid, iterations=50):
    """Return corrected pixels, dense forward fields, and compact parameters."""
    if method == "identity":
        parameters = np.array([[1., 1., 1.], [0., 0., 0.]])
    elif method == "oracle":
        parameters = true_parameters.copy()
    elif method != "block_ols":
        parameters = fit_independent(reference, observation, method, iterations)
    else:
        h, w = reference.shape[:2]
        ycuts, xcuts = np.linspace(0, h, grid + 1, dtype=int), np.linspace(0, w, grid + 1, dtype=int)
        gain, offset = np.empty_like(reference), np.empty_like(reference)
        parameters = []
        for iy, ix in itertools.product(range(grid), repeat=2):
            section = np.s_[ycuts[iy]:ycuts[iy+1], xcuts[ix]:xcuts[ix+1]]
            outside = np.ones((h, w), dtype=bool)
            outside[section] = False
            fitted = fit_independent(reference[outside], observation[outside], "ols", iterations)
            gain[section], offset[section] = fitted
            parameters.append(fitted)
        return (observation - offset) / gain, gain, offset, np.array(parameters)
    gain = np.broadcast_to(parameters[0], reference.shape)
    offset = np.broadcast_to(parameters[1], reference.shape)
    return (observation - offset) / gain, gain, offset, parameters


def independent_metrics(reference, edit, mask, observed_difference, clean, edited):
    a, ga, ba, _ = clean
    b, gb, bb, _ = edited
    delta = b - a
    magnitude = np.linalg.norm(edit[mask]) / np.sqrt(edit[mask].size)
    rms = lambda values: float(np.linalg.norm(values.ravel()) / np.sqrt(values.size))
    denominator = float(np.dot(edit[mask].ravel(), edit[mask].ravel()))
    directional = lambda values: float(np.dot(values[mask].ravel(), edit[mask].ravel()) / denominator)
    adaptive, frozen = directional(delta), directional(observed_difference / ga)
    clean_error, edited_error = a - reference, b - reference
    clean_tail = float(np.percentile(np.linalg.norm(clean_error[~mask], axis=1) / np.sqrt(3), 99))
    edited_tail = float(np.percentile(np.linalg.norm(edited_error[~mask], axis=1) / np.sqrt(3), 99))
    return {"gain": adaptive, "frozen_clean_gain": frozen,
            "self_contamination_loss": (frozen - adaptive) / max(abs(frozen), 1e-15),
            "defect_error": rms((delta - edit)[mask]) / magnitude,
            "spillover": rms(delta[~mask]) / magnitude,
            "parameter_drift": rms((reference * gb + bb) - (reference * ga + ba)) / magnitude,
            "clean_rmse": rms(clean_error), "normal_tail_ratio": edited_tail / clean_tail,
            "clean_p99": clean_tail, "edited_normal_p99": edited_tail}


def audit_fixtures(protocol, samples, image_bytes, rows_by_key, failures):
    records, stability = [], []
    errors = {name: 0. for name in NUMERIC}
    first_ids = {c: next(s["image"] for s in samples if s["class_name"] == c)
                 for c in protocol["classes"]}
    for index, sample in enumerate(samples):
        if sample["image"] != first_ids[sample["class_name"]]:
            continue
        with Image.open(io.BytesIO(image_bytes[sample["image"]])) as im:
            rgb = np.array(im.resize(tuple(protocol["resize"]), Image.Resampling.BILINEAR), dtype=float) / 255.
        lo, hi = protocol["reference_range"]
        reference = lo + (hi - lo) * rgb
        edit = np.zeros_like(reference)
        mask = np.zeros(reference.shape[:2], dtype=bool)
        center = next(v["center_yx"] for v in protocol["placements"] if v["name"] == "boundary")
        mask[center[0]-16:center[0]+16, center[1]-16:center[1]+16] = True
        edit[mask] = np.array([.06, -.04, .04])
        variances = np.var(reference, axis=(0, 1)).tolist()
        for iy, ix in itertools.product(range(protocol["grid"]), repeat=2):
            outside = np.ones(reference.shape[:2], dtype=bool)
            outside[iy*64:(iy+1)*64, ix*64:(ix+1)*64] = False
            variances.extend(np.var(reference[outside], axis=0).tolist())
        for ni, nuisance in enumerate(protocol["nuisances"]):
            true = np.array([nuisance["gain"], nuisance["offset"]])
            noise = np.random.default_rng(protocol["seed"] + 10 * index + ni).normal(0, protocol["sensor_noise_std"], reference.shape)
            observation = reference * true[0] + true[1] + noise
            edited_observation = (reference + edit) * true[0] + true[1] + noise
            for method in protocol["methods"]:
                a = correction(reference, observation, method, true, protocol["grid"])
                b = correction(reference, edited_observation, method, true, protocol["grid"])
                measured = independent_metrics(reference, edit, mask, edited_observation - observation, a, b)
                measured["outside_range_fraction"] = float(np.count_nonzero((edited_observation < 0) | (edited_observation > 1)) / edited_observation.size)
                measured["min_reference_variance"] = min(variances)
                key = (sample["image"], sample["class_name"], nuisance["name"], 32, .06, "color_offset", "boundary", method)
                stored = rows_by_key[key]
                for name, value in measured.items():
                    difference = abs(value - float(stored[name]))
                    errors[name] = max(errors[name], difference)
                    if not np.isclose(value, float(stored[name]), atol=TOLERANCES["fixture_absolute"], rtol=TOLERANCES["fixture_relative"]):
                        failures.append(f"fixture {key} {name}: difference={difference}")
                records.append({"identity": list(key), "recomputed_metrics": measured})
                if method in ("huber", "trimmed10"):
                    a200 = correction(reference, observation, method, true, protocol["grid"], 200)
                    b200 = correction(reference, edited_observation, method, true, protocol["grid"], 200)
                    extended = independent_metrics(reference, edit, mask, edited_observation - observation, a200, b200)
                    parameter_difference = max(float(np.max(np.abs(a200[3] - a[3]))), float(np.max(np.abs(b200[3] - b[3]))))
                    gain_difference = abs(extended["gain"] - measured["gain"])
                    passed = parameter_difference < TOLERANCES["stability_parameter_max"] and gain_difference < TOLERANCES["stability_gain_max"]
                    stability.append({"image": sample["image"], "nuisance": nuisance["name"], "method": method,
                                      "clean_parameter_max_difference": float(np.max(np.abs(a200[3] - a[3]))),
                                      "edited_parameter_max_difference": float(np.max(np.abs(b200[3] - b[3]))),
                                      "parameter_max_difference": parameter_difference,
                                      "gain_absolute_difference": gain_difference, "passed": passed})
                    if not passed:
                        failures.append(f"50/200 iteration stability failed: {key}")
        print(f"audited fixtures: {sample['class_name']}", flush=True)
    return {"paired_fixtures": len(records) // len(protocol["methods"]), "method_rows": len(records),
            "metric_comparisons": len(records) * len(NUMERIC), "maximum_absolute_errors": errors,
            "selection": "first stored image per class x all 4 nuisances; side32 amplitude.06 color_offset boundary",
            "records": records, "robust_stability": stability,
            "maximum_stability_parameter_difference": max(r["parameter_max_difference"] for r in stability),
            "maximum_stability_gain_difference": max(r["gain_absolute_difference"] for r in stability)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT / "run")
    parser.add_argument("--protocol", type=Path, default=DEFAULT / "protocol.json")
    parser.add_argument("--input-manifest", type=Path, default=DEFAULT / "input_manifest.json")
    parser.add_argument("--out", type=Path, default=DEFAULT / "audit.json")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("Refusing to overwrite an audit receipt")
    receipt = read_json(args.run_dir / "receipt.json")
    if receipt["status"] != "COMPLETE" or not (args.run_dir / "summary.json").is_file():
        raise RuntimeError("Wait for the producer's COMPLETE receipt and summary before reading CSV")
    start = time.monotonic()
    failures = []
    protocol, inputs = read_json(args.protocol), read_json(args.input_manifest)
    provenance = {"receipt_sha256": file_digest(args.run_dir / "receipt.json"),
                  "source_commit": receipt["source_commit"], "source_hashes": {}, "result_hashes": {}}
    for relative, expected in receipt["source_hashes"].items():
        actual = file_digest(ROOT / relative)
        frozen = digest(subprocess.check_output(["git", "show", f"{receipt['source_commit']}:{relative}"], cwd=ROOT))
        provenance["source_hashes"][relative] = {"current": actual, "commit_blob": frozen, "receipt": expected}
        if actual != expected or frozen != expected:
            failures.append(f"source hash mismatch: {relative}")
    for name, expected in receipt["result_hashes"].items():
        actual = file_digest(args.run_dir / name)
        provenance["result_hashes"][name] = actual
        if actual != expected:
            failures.append(f"result hash mismatch: {name}")
    if set(receipt["result_hashes"]) != {"metrics.csv", "summary.json"}:
        failures.append("Unexpected result hash inventory")
    source_path = ROOT / protocol["manifest"]
    source = read_json(source_path)
    if file_digest(source_path) != inputs["source_manifest_sha256"] or file_digest(args.protocol) != inputs["protocol_sha256"]:
        failures.append("Input provenance manifest or protocol hash mismatch")
    expected_ids = [name for category in protocol["classes"]
                    for name in source["p3_normal_split"][category]["normal_fit"][:protocol["images_per_class"]]]
    samples = inputs["samples"]
    if [s["image"] for s in samples] != expected_ids:
        failures.append("Input selection order mismatch")
    source_samples = {s["image"]: s for s in source["samples"]}
    image_bytes, image_hashes = {}, {}
    with tarfile.open(args.archive, "r:") as archive:
        for sample in samples:
            name = sample["image"]
            original = source_samples[name]
            if original["official_split"] != "train" or original["label"] != 0 or "/Data/Images/Normal/" not in name:
                raise ValueError("Audit refuses non-train-normal images")
            for key in ("class_name", "sample_id", "role", "official_split", "exposure"):
                if sample[key] != original[key]:
                    failures.append(f"Input identity mismatch: {name} {key}")
            data = archive.extractfile(name).read()
            actual = digest(data)
            if actual != sample["sha256"] or actual != original["image_audit"]["sha256"]:
                failures.append(f"Input image hash mismatch: {name}")
            image_bytes[name], image_hashes[name] = data, actual
    with (args.run_dir / "metrics.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    expected = set()
    for sample in samples:
        for nuisance, side, amplitude, pattern, placement, method in itertools.product(
                [n["name"] for n in protocol["nuisances"]], protocol["sides"], protocol["amplitudes"],
                protocol["patterns"], [pl["name"] for pl in protocol["placements"]], protocol["methods"]):
            expected.add((sample["image"], sample["class_name"], nuisance, side, amplitude, pattern, placement, method))
    counts = Counter(row_key(row) for row in rows)
    if set(counts) != expected or any(count != 1 for count in counts.values()):
        failures.append("CSV fixture identity coverage or uniqueness mismatch")
    if len(rows) != protocol["budget"]["method_rows"] or len(rows) != receipt["method_rows"]:
        failures.append("CSV method-row count mismatch")
    if any(not np.isfinite(float(row[name])) for row in rows for name in NUMERIC):
        raise ValueError("Nonfinite numeric result; scientific summary invalid")
    summary = recompute_summary(rows, protocol)
    summary_stats = {"numeric_fields": 0, "categorical_fields": 0, "max_absolute_error": 0.}
    compare_tree(summary, read_json(args.run_dir / "summary.json"), failures, summary_stats)
    fixture_results = audit_fixtures(protocol, samples, image_bytes, {row_key(r): r for r in rows}, failures)
    # Verify audited bytes stayed stable throughout the bounded reconstruction.
    if provenance["receipt_sha256"] != file_digest(args.run_dir / "receipt.json"):
        failures.append("Producer receipt changed during audit")
    for name, expected_hash in provenance["result_hashes"].items():
        if file_digest(args.run_dir / name) != expected_hash:
            failures.append(f"Result changed during audit: {name}")
    report = {"schema": "photometric-contamination-independent-audit-v1", "status": "PASS" if not failures else "FAIL",
              "independence": "Separate agent of the same AI; independent NumPy fit, correction, metric and summary implementation; no producer imports; not human review.",
              "command": shlex.join([sys.executable, *sys.argv]), "audit_source_sha256": file_digest(__file__),
              "environment": {"python": platform.python_version(), "numpy": np.__version__, "pillow": pillow_version,
                              "threads": {k: os.environ[k] for k in THREAD_VARIABLES}},
              "tolerances": TOLERANCES, "provenance": provenance,
              "input_images": {"byte_hash_count": len(image_hashes), "sha256": image_hashes,
                               "archive": str(args.archive.resolve()), "whole_archive_sha_recomputed": False,
                               "official_split": "train", "label": 0, "exposure": "old_six_development"},
              "identity_checks": {"paired_fixtures": len(expected) // len(protocol["methods"]),
                                  "method_rows": len(rows), "unique_method_rows": len(counts),
                                  "per_method": dict(Counter(r["method"] for r in rows))},
              "summary_comparison": summary_stats, "recomputed_gates": summary["gates"],
              "scientific_decision_recomputed": summary["status"], "fixture_audit": fixture_results,
              "failure_notes": failures, "elapsed_seconds": time.monotonic() - start,
              "limits": ["Only 24 prespecified fixtures were re-fit; remaining scalar rows were checked for identity, finiteness and summary arithmetic, not independently re-fit.",
                         "All 24 source byte hashes checked; six images decoded for fixtures; no real anomaly images or GT loaded.",
                         "The exact prescribed NumPy random stream and Pillow resize are shared primitives, not independent acquisition or noise draws.",
                         "Synthetic edits, same-image privileged reference, exposed development; no real detection or general convergence guarantee.",
                         "50/200 iteration stability is only checked on the prespecified fixtures; no extrapolation to all matrix fits."]}
    with args.out.open("x") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"status": report["status"], "failures": len(failures), "elapsed_seconds": report["elapsed_seconds"]}))
    return 0 if not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
