"""Frozen CPU qualification of local-edit contamination in affine correction.

Reads only the selected normal RGB members of a local VisA archive. It never
loads anomaly images, masks, pretrained models, or a remote service. See the
versioned protocol for the privileged paired-reference limitation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
import multiprocessing
import os
from pathlib import Path
import platform
import subprocess
import tarfile
import time

# Four worker processes each use one numerical-library thread, including macOS.
for _thread_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thread_var] = "1"
import numpy as np
from PIL import Image

if __package__:
    from .photometric_contamination import AffineParameters, correct
else:
    from photometric_contamination import AffineParameters, correct

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "research/outputs/photometric_contamination_v1/protocol.json"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def prepare(protocol, protocol_path, archive, target):
    source = ROOT / protocol["manifest"]
    manifest = json.loads(source.read_text())
    by_id = {row["image"]: row for row in manifest["samples"]}
    samples = []
    with tarfile.open(archive, "r:") as tar:
        for category in protocol["classes"]:
            for name in manifest["p3_normal_split"][category]["normal_fit"][:protocol["images_per_class"]]:
                row = by_id[name]
                if row["official_split"] != "train" or row["label"] != 0:
                    raise ValueError("Only official train normal samples allowed")
                data = tar.extractfile(name).read()
                digest = hashlib.sha256(data).hexdigest()
                if digest != row["image_audit"]["sha256"]:
                    raise ValueError(f"Source byte mismatch: {name}")
                with Image.open(io.BytesIO(data)) as im:
                    im.load()
                    if im.mode != "RGB":
                        raise ValueError(f"Not RGB: {name}")
                samples.append({k: row[k] for k in ("image", "class_name", "sample_id", "role", "official_split", "exposure")}
                               | {"sha256": digest, "size_wh": row["image_audit"]["size_wh"]})
    write_json(target, {"protocol_sha256": sha(protocol_path), "source_manifest_sha256": sha(source),
                        "selection": protocol["selection"], "samples": samples})


def load_reference(sample, archive, p):
    with tarfile.open(archive, "r:") as tar:
        data = tar.extractfile(sample["image"]).read()
    if hashlib.sha256(data).hexdigest() != sample["sha256"]:
        raise ValueError("Frozen image byte mismatch")
    with Image.open(io.BytesIO(data)) as im:
        rgb = np.asarray(im.convert("RGB").resize(tuple(p["resize"]), Image.Resampling.BILINEAR), dtype=np.float64) / 255
    lo, hi = p["reference_range"]
    return lo + (hi - lo) * rgb


def make_edit(shape, side, amplitude, pattern, placement):
    edit = np.zeros(shape, dtype=np.float64)
    mask = np.zeros(shape[:2], dtype=bool)
    cy, cx = placement["center_yx"]
    y, x = cy - side // 2, cx - side // 2
    mask[y:y+side, x:x+side] = True
    if pattern == "color_offset":
        edit[mask] = amplitude * np.array([1., -2/3, 2/3])
    elif pattern == "checker":
        yy, xx = np.indices((side, side))
        values = 1 - 2 * ((yy // 2 + xx // 2) % 2)
        edit[y:y+side, x:x+side] = amplitude * values[..., None]
    else:
        raise ValueError(pattern)
    return edit, mask


def parameter_field(reference, params):
    if params.gain.ndim == 1:
        return reference * params.gain + params.offset
    grid = params.gain.shape[0]
    gain = np.repeat(np.repeat(params.gain, reference.shape[0] // grid, axis=0), reference.shape[1] // grid, axis=1)
    offset = np.repeat(np.repeat(params.offset, reference.shape[0] // grid, axis=0), reference.shape[1] // grid, axis=1)
    return reference * gain + offset


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def metrics(reference, edit, mask, observed_delta, clean_corr, edited_corr, clean_params, edited_params):
    delta = edited_corr - clean_corr
    magnitude = rms(edit[mask])
    clean_error = clean_corr - reference
    outside_clean = np.sqrt(np.mean(clean_error[~mask] ** 2, axis=1))
    outside_edited = np.sqrt(np.mean((edited_corr[~mask] - reference[~mask]) ** 2, axis=1))
    gain_field = parameter_field(np.ones_like(reference), AffineParameters(clean_params.gain, np.zeros_like(clean_params.offset)))
    frozen_delta = observed_delta / gain_field
    frozen_gain = float(np.sum(frozen_delta[mask] * edit[mask]) / np.sum(edit[mask] ** 2))
    adaptive_gain = float(np.sum(delta[mask] * edit[mask]) / np.sum(edit[mask] ** 2))
    return {
        "gain": adaptive_gain,
        "frozen_clean_gain": frozen_gain,
        "self_contamination_loss": (frozen_gain-adaptive_gain) / max(abs(frozen_gain), 1e-15),
        "defect_error": rms((delta - edit)[mask]) / magnitude,
        "spillover": rms(delta[~mask]) / magnitude,
        "parameter_drift": rms(parameter_field(reference, edited_params) - parameter_field(reference, clean_params)) / magnitude,
        "clean_rmse": rms(clean_error),
        "normal_tail_ratio": float(np.quantile(outside_edited, .99) / np.quantile(outside_clean, .99)),
        "clean_p99": float(np.quantile(outside_clean, .99)),
        "edited_normal_p99": float(np.quantile(outside_edited, .99)),
    }


def run_background(args):
    index, sample, archive, p, deadline = args
    if time.monotonic() > deadline:
        raise TimeoutError("Frozen wall budget reached before background load")
    reference = load_reference(sample, archive, p)
    rows = []
    variances = [float(np.var(reference[..., channel])) for channel in range(3)]
    grid = p["grid"]
    yy, xx = np.indices(reference.shape[:2])
    for gy, gx in itertools.product(range(grid), repeat=2):
        outside = (yy // (reference.shape[0] // grid) != gy) | (xx // (reference.shape[1] // grid) != gx)
        variances.extend(np.var(reference[outside], axis=0).tolist())
    for ni, nuisance in enumerate(p["nuisances"]):
        gain, offset = np.array(nuisance["gain"]), np.array(nuisance["offset"])
        rng = np.random.default_rng(p["seed"] + 10 * index + ni)
        noise = rng.normal(0, p["sensor_noise_std"], reference.shape)
        clean = reference * gain + offset + noise
        clean_results = {}
        for method in p["methods"]:
            clean_results[method] = ((clean - offset) / gain, AffineParameters(gain, offset)) if method == "oracle" else correct(reference, clean, method, grid=grid)
        for side, amplitude, pattern, placement in itertools.product(p["sides"], p["amplitudes"], p["patterns"], p["placements"]):
            if time.monotonic() > deadline:
                raise TimeoutError("Frozen wall budget reached")
            edit, mask = make_edit(reference.shape, side, amplitude, pattern, placement)
            edited = (reference + edit) * gain + offset + noise
            for method in p["methods"]:
                edited_corr, edited_params = ((edited-offset)/gain, AffineParameters(gain, offset)) if method == "oracle" else correct(reference, edited, method, grid=grid)
                clean_corr, clean_params = clean_results[method]
                rows.append({"image": sample["image"], "class_name": sample["class_name"], "nuisance": nuisance["name"],
                             "side": side, "amplitude": amplitude, "pattern": pattern, "placement": placement["name"], "method": method,
                             **metrics(reference, edit, mask, edited-clean, clean_corr, edited_corr, clean_params, edited_params),
                             "outside_range_fraction": float(np.mean((edited < 0) | (edited > 1))),
                             "min_reference_variance": min(variances)})
    return rows


def mean(rows, key):
    return float(np.mean([float(r[key]) for r in rows]))


def summarize(rows, p):
    methods = {m: [r for r in rows if r["method"] == m] for m in p["methods"]}
    result = {m: {key: mean(rs, key) for key in ("gain", "frozen_clean_gain", "self_contamination_loss", "defect_error", "spillover", "parameter_drift", "clean_rmse", "normal_tail_ratio", "clean_p99", "edited_normal_p99")}
              | {"gain_p05": float(np.quantile([float(r["gain"]) for r in rs], .05))} for m, rs in methods.items()}
    controls = ["huber", "trimmed10"]
    primary = {m: [r for r in rs if r["pattern"] == p["gates"]["primary_pattern"]] for m, rs in methods.items()}
    primary_result = {m: {key: mean(rs, key) for key in ("gain", "frozen_clean_gain", "self_contamination_loss", "defect_error", "parameter_drift", "spillover")} for m, rs in primary.items()}
    block = primary["block_ols"]
    ids = sorted({r["image"] for r in block})
    margins = {name: {control: mean([r for r in block if r["image"] == name], "gain") - mean([r for r in primary[control] if r["image"] == name], "gain") for control in controls} for name in ids}
    g = p["gates"]
    ols_fraction = float(np.mean([float(r["self_contamination_loss"]) >= g["ols_gain_loss_threshold"] for r in primary["ols"]]))
    num_margin = sum(all(v >= g["per_background_mean_gain_margin_vs_each_robust"] for v in pair.values()) for pair in margins.values())
    ratios = {control: {key: result["block_ols"][key] / max(result[control][key], 1e-15) for key in ("defect_error", "clean_rmse", "normal_tail_ratio", "clean_p99", "edited_normal_p99")} for control in controls}
    for control in controls:
        ratios[control]["defect_error"] = primary_result["block_ols"]["defect_error"] / max(primary_result[control]["defect_error"], 1e-15)
    boundary_p05 = float(np.quantile([float(r["gain"]) for r in methods["block_ols"] if r["placement"] == "boundary"], .05))
    checker_deviation = max(abs(mean([r for r in methods["block_ols"] if r["image"] == name and r["pattern"] == g["negative_control_pattern"]], "gain")-1) for name in ids)
    gates = {
        "ols_contamination_material": ols_fraction >= g["necessary_ols_fraction"],
        "gain_margin_on_18_backgrounds": num_margin >= g["minimum_backgrounds_with_margin"],
        "defect_error_improved_vs_both": all(v["defect_error"] <= g["mean_relative_defect_error_ratio_vs_each_robust_max"] for v in ratios.values()),
        "clean_rmse_preserved": all(v["clean_rmse"] <= g["clean_rmse_ratio_vs_each_robust_max"] for v in ratios.values()),
        "normal_tail_preserved": all(v["edited_normal_p99"] <= g["mean_normal_tail_ratio_vs_each_robust_max"] for v in ratios.values()),
        "clean_tail_preserved": all(v["clean_p99"] <= g["mean_clean_p99_ratio_vs_each_robust_max"] for v in ratios.values()),
        "boundary_gain_preserved": boundary_p05 >= g["boundary_gain_p05_min"],
        "checker_negative_control_preserved": checker_deviation <= g["checker_gain_max_absolute_deviation"],
    }
    by_class = {c: {m: {key: mean([r for r in rs if r["class_name"] == c], key) for key in ("gain", "defect_error", "clean_rmse")} for m, rs in methods.items()} for c in p["classes"]}
    by_placement = {placement["name"]: {m: mean([r for r in rs if r["placement"] == placement["name"]], "gain") for m, rs in methods.items()} for placement in p["placements"]}
    return {"status": "GO_TO_REAL_DEVELOPMENT" if all(gates.values()) else "STOP_CURRENT_PHOTOMETRIC_LEARNING_MOTIVATION",
            "backgrounds": len(ids), "method_rows": len(rows), "methods": result, "primary_methods": primary_result, "gates": gates,
            "ols_self_contamination_loss_at_least_5pct_fraction": ols_fraction, "backgrounds_with_margin": num_margin,
            "ratios_vs_robust": ratios, "boundary_gain_p05": boundary_p05, "checker_max_background_gain_deviation": checker_deviation, "per_background_gain_margins": margins,
            "per_class": by_class, "per_placement_gain": by_placement,
            "max_outside_range_fraction": max(float(r["outside_range_fraction"]) for r in rows),
            "min_reference_variance": min(float(r["min_reference_variance"]) for r in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--input-manifest", type=Path, default=DEFAULT.parent / "input_manifest.json")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    p = json.loads(args.protocol.read_text())
    if args.prepare:
        if args.input_manifest.exists():
            raise FileExistsError("Refusing to overwrite frozen input manifest")
        prepare(p, args.protocol, args.archive, args.input_manifest)
        print("PREPARED_NORMAL_ONLY_INPUTS", flush=True)
        return
    if args.run_dir is None:
        parser.error("--run-dir required for experiment")
    args.run_dir.mkdir(parents=True, exist_ok=False)
    manifest = json.loads(args.input_manifest.read_text())
    if manifest["protocol_sha256"] != sha(args.protocol):
        raise ValueError("Protocol changed after input freeze")
    start = time.monotonic()
    deadline = start + p["budget"]["wall_seconds"]
    source_paths = [Path(__file__), Path(__file__).with_name("photometric_contamination.py"), args.protocol, args.input_manifest]
    receipt = {"source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
               "source_hashes": {str(path.relative_to(ROOT)): sha(path) for path in source_paths},
               "python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform(),
               "workers": p["budget"]["cpu_workers"], "seed": p["seed"], "training": False, "gpu": False,
               "data_role": "24 already-exposed train normal calibration images, each used as privileged same-image reference",
               "status": "RUNNING"}
    write_json(args.run_dir / "receipt.json", receipt)
    rows, failure = [], None
    try:
        # The parent deadline terminates all own workers, including queued work.
        # A fixture cannot silently extend the computation budget.
        with multiprocessing.get_context("spawn").Pool(p["budget"]["cpu_workers"]) as pool:
            work = [(i, sample, str(args.archive), p, deadline) for i, sample in enumerate(manifest["samples"])]
            iterator = pool.imap_unordered(run_background, work, chunksize=1)
            for _ in work:
                batch = iterator.next(timeout=max(.001, deadline-time.monotonic()))
                rows.extend(batch)
                print(json.dumps({"completed_backgrounds": len(rows)//(p["budget"]["variants_per_background"]*len(p["methods"])), "last_image": batch[0]["image"], "elapsed_seconds": round(time.monotonic()-start, 2)}), flush=True)
    except Exception as exc:
        failure = repr(exc)
    rows.sort(key=lambda r: tuple(str(r[k]) for k in ("image", "nuisance", "side", "amplitude", "pattern", "placement", "method")))
    if rows:
        with (args.run_dir / "metrics.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    complete = failure is None and len(rows) == p["budget"]["method_rows"]
    if complete:
        summary = summarize(rows, p)
        write_json(args.run_dir / "summary.json", summary)
    receipt.update({"status": "COMPLETE" if complete else "INCONCLUSIVE", "failure": failure,
                    "elapsed_seconds": time.monotonic()-start, "method_rows": len(rows),
                    "result_hashes": {path.name: sha(path) for path in args.run_dir.iterdir() if path.name != "receipt.json"}})
    write_json(args.run_dir / "receipt.json", receipt)
    print(json.dumps({"status": receipt["status"], "decision": summary["status"] if complete else "INCONCLUSIVE", "elapsed_seconds": receipt["elapsed_seconds"]}), flush=True)
    if not complete:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
