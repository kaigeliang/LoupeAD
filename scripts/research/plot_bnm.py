#!/usr/bin/env python3
"""Post-hoc BNM diagnostic galleries from sealed predictions and completed evaluation.

No model is loaded. For seed 0, select the maximum absolute BNM-minus-official
image-margin change within each class/label stratum; break ties by source ID.
This is deliberate diagnostic selection, not random or population-representative.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

ARMS = ["official", "independent_mean", "independent_max", "joint_mean", "bnm"]
DISPLAY_NAMES = ["Official", "Independent mean", "Independent max", "Joint mean", "BNM"]
THRESHOLD_COLUMN = "image_threshold_cal20_q95_linear"


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def require_hash(path, expected, description):
    if not expected or sha256(path) != expected:
        raise ValueError(f"Hash mismatch or missing binding: {description}")


def resolve(root, path):
    path = Path(path)
    return path if path.is_absolute() else root / path


def select_cases(manifest, scores, classes):
    lookup = {}
    for row in scores:
        if int(row["seed"]) != 0:
            continue
        key = (row["class_name"], row["id"], row["arm"])
        if key in lookup:
            raise ValueError("Duplicate evaluation source/arm")
        lookup[key] = row
    selected = []
    for cls in classes:
        for label in (0, 1):
            candidates = []
            for item in manifest:
                if item["class_name"] != cls or item["role"] != "query" or int(item["seed"]) != 0 or int(item["label"]) != label:
                    continue
                arm_scores = []
                for arm in ARMS:
                    row = lookup[(cls, item["id"], arm)]
                    if int(row["label"]) != label:
                        raise ValueError("Manifest/evaluation label mismatch")
                    score, threshold = float(row["image_score"]), float(row[THRESHOLD_COLUMN])
                    if not np.isfinite(score) or not np.isfinite(threshold):
                        raise ValueError("Nonfinite score or threshold")
                    arm_scores.append({"arm": arm, "score": score, "threshold": threshold,
                                       "margin": score - threshold, "decision": "NG" if score > threshold else "OK"})
                delta = arm_scores[-1]["margin"] - arm_scores[0]["margin"]
                candidates.append({"manifest": item, "arms": arm_scores,
                                   "margin_delta_bnm_minus_official": delta,
                                   "absolute_margin_delta": abs(delta)})
            if not candidates:
                raise ValueError(f"Missing query stratum: {cls}/{label}")
            candidates.sort(key=lambda item: (-item["absolute_margin_delta"], item["manifest"]["id"]))
            chosen = candidates[0]
            chosen["stratum_candidates"] = len(candidates)
            selected.append(chosen)
    return selected


def display_resize(array, max_side=900, mask=False):
    height, width = array.shape[:2]
    if max(height, width) <= max_side:
        return array
    ratio = max_side / max(height, width)
    interpolation = cv2.INTER_NEAREST if mask else cv2.INTER_AREA
    return cv2.resize(array, (max(1, round(width * ratio)), max(1, round(height * ratio))),
                      interpolation=interpolation)


def load_case(case, run_root, data_root, cohort):
    row = case["manifest"]
    rgb_path = resolve(data_root, row["image"])
    identity = cohort["identities"][row["image"]]
    require_hash(rgb_path, identity["sha256"], "selected RGB")
    with Image.open(rgb_path) as image:
        rgb = np.asarray(image.convert("RGB"))
    file_path = run_root / "predictions" / row["file"]
    if not file_path.resolve().is_relative_to((run_root / "predictions").resolve()):
        raise ValueError("NPZ escaped prediction directory")
    require_hash(file_path, row["sha256"], "selected prediction NPZ")
    with np.load(file_path, allow_pickle=False) as saved:
        grids = np.asarray(saved["grid_scores"], dtype=np.float64)
        image_scores = np.asarray(saved["image_scores"], dtype=np.float64)
        native_hw = tuple(map(int, saved["native_hw"]))
    if tuple(rgb.shape[:2]) != native_hw or grids.shape[0] != len(ARMS):
        raise ValueError("Selected RGB/prediction geometry mismatch")
    if not np.array_equal(image_scores, np.array([item["score"] for item in case["arms"]])):
        raise ValueError("CSV scores differ from sealed NPZ")
    if row["label"]:
        mask_path = resolve(data_root, row["mask"])
        require_hash(mask_path, row["mask_sha256"], "selected GT")
        with Image.open(mask_path) as image:
            mask = np.asarray(image)
        if mask.ndim == 3:
            if not np.all(mask == mask[..., :1]):
                raise ValueError("Unequal GT color channels")
            mask = mask[..., 0]
        mask = mask > 0
        mask_hash = sha256(mask_path)
    else:
        mask, mask_hash = np.zeros(native_hw, dtype=bool), None
    if mask.shape != native_hw:
        raise ValueError("Selected GT/native map geometry mismatch")
    height, width = native_hw
    maps = [gaussian_filter(cv2.resize(grid, (width, height), interpolation=cv2.INTER_LINEAR), sigma=4)
            for grid in grids]
    if not all(np.isfinite(value).all() for value in maps):
        raise ValueError("Nonfinite displayed maps")
    vmin, vmax = min(float(value.min()) for value in maps), max(float(value.max()) for value in maps)
    # Display resampling only; ranges are computed from full native float64 maps.
    arrays = [display_resize(rgb), display_resize(mask.astype(np.uint8), mask=True)]
    arrays.extend(display_resize(value) for value in maps)
    provenance = {"rgb_sha256": sha256(rgb_path), "mask_sha256": mask_hash,
                  "prediction_sha256": row["sha256"], "native_hw": list(native_hw),
                  "shared_native_heatmap_range": [vmin, vmax], "display_max_side": 900}
    return arrays, vmin, vmax, provenance


def draw_row(axes, arrays, case, vmin, vmax):
    row = case["manifest"]
    truth = "Normal" if not row["label"] else "Anomaly"
    axes[0].imshow(arrays[0])
    axes[0].set_title(f"{row['class_name']} / {truth}\n{Path(row['image']).name} / seed 0", fontsize=10)
    axes[1].imshow(arrays[1], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axes[1].set_title("GT mask\nall-zero for normal", fontsize=10)
    for index, (name, item) in enumerate(zip(DISPLAY_NAMES, case["arms"])):
        # One shared raw-value range for all five heatmaps within this row.
        axes[index + 2].imshow(arrays[index + 2], cmap="inferno", vmin=vmin, vmax=vmax)
        axes[index + 2].set_title(f"{name}\ns={item['score']:.5f}, t={item['threshold']:.5f}\n{item['decision']}",
                                fontsize=10, color="#b42318" if item["decision"] == "NG" else "#175cd3")
    for axis in axes:
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(False)
    axes[0].set_xlabel(f"Margin change = {case['margin_delta_bnm_minus_official']:+.5f}", fontsize=9)
    axes[-1].set_xlabel(f"Shared row range [{vmin:.5f}, {vmax:.5f}]", fontsize=9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run_root = args.run_root
    evaluation = args.evaluation or run_root / "evaluation"
    output = args.output or run_root / "visuals"
    if output.exists():
        raise ValueError("Visual output exists; refusing to overwrite")
    receipt = read_json(evaluation / "receipt.json")
    if receipt["status"] != "COMPLETE":
        raise ValueError("Evaluation must complete before post-hoc visualization")
    require_hash(evaluation / "per_image.csv", receipt["outputs"]["per_image.csv"], "evaluation scores")
    seal_path = run_root / "prediction_seal.json"
    require_hash(seal_path, receipt["input_binding"]["seal_sha256"], "evaluation prediction seal")
    seal = read_json(seal_path)
    require_hash(run_root / "protocol.json", seal["protocol_sha256"], "protocol")
    require_hash(run_root / "predictions/manifest.json", seal["manifest_sha256"], "prediction manifest")
    require_hash(run_root / "cohort.json", seal["cohort_sha256"], "cohort")
    protocol = read_json(run_root / "protocol.json")
    if protocol["arms"] != ARMS or sorted(protocol["classes"]) != ["capsules", "cashew"]:
        raise ValueError("Unexpected BNM pilot arms/classes")
    with (evaluation / "per_image.csv").open(newline="") as handle:
        scores = list(csv.DictReader(handle))
    cases = select_cases(read_json(run_root / "predictions/manifest.json"), scores, protocol["classes"])
    cohort = read_json(run_root / "cohort.json")
    output.mkdir(parents=True)
    figure, axes = plt.subplots(4, 7, figsize=(24, 14), constrained_layout=True)
    figure.suptitle("BNM development pilot: post-hoc diagnostic examples\n"
                   "Largest absolute change in calibrated image margin in each class/label stratum; seed 0",
                   fontsize=15)
    selections = []
    for index, case in enumerate(cases):
        arrays, vmin, vmax, provenance = load_case(case, run_root, Path(protocol["data_root"]), cohort)
        draw_row(axes[index], arrays, case, vmin, vmax)
        single, single_axes = plt.subplots(1, 7, figsize=(24, 4.2), constrained_layout=True)
        draw_row(single_axes, arrays, case, vmin, vmax)
        single.suptitle("Post-hoc diagnostic example; heatmap scales are for display only", fontsize=12)
        row = case["manifest"]
        case_name = f"{row['class_name']}_{'anomaly' if row['label'] else 'normal'}.png"
        single.savefig(output / case_name, dpi=180, facecolor="white")
        plt.close(single)
        selections.append({"class_name": row["class_name"], "label": row["label"], "id": row["id"],
                           "image": row["image"], "seed": 0, "arms": case["arms"],
                           "margin_delta_bnm_minus_official": case["margin_delta_bnm_minus_official"],
                           "absolute_margin_delta": case["absolute_margin_delta"],
                           "stratum_candidates": case["stratum_candidates"],
                           "case_png": case_name, **provenance})
    figure.supxlabel("s: raw image score; t: cal20 linear 95th percentile; NG iff s > t. "
                       "Heatmap scaling/resampling is display-only and never enters evaluation.", fontsize=11)
    figure.savefig(output / "galleries.png", dpi=180, facecolor="white")
    plt.close(figure)
    result = {"status": "POST_HOC_DIAGNOSTIC_VISUALIZATION", "script_sha256": sha256(__file__),
              "selection_rule": "seed 0; for each class and label, maximize abs((BNM score - BNM cal20 threshold) - (official score - official cal20 threshold)); ties use lexical source ID",
              "selection_warning": "Class/label-stratified and deliberately selected after evaluation; not random or population-representative. GT pixels are displayed after score-based selection.",
              "display_warning": "Five native heatmaps share each row's min/max; no per-image normalization was used in quantitative evaluation. Display resampling max side is 900 pixels.",
              "evaluation_receipt_sha256": sha256(evaluation / "receipt.json"),
              "prediction_seal_sha256": sha256(seal_path), "new_encoder_forwards": 0,
              "cases": selections, "outputs": {p.name: sha256(p) for p in output.glob("*.png")}}
    (output / "selection.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps({"status": result["status"], "gallery": str(output / "galleries.png"), "cases": len(selections)}))


if __name__ == "__main__":
    main()
