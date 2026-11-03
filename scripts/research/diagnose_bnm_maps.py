#!/usr/bin/env python3
"""Post-hoc readout/GT diagnostics of existing BNM maps; no encoder or fitting.

GT projection measures overlap of displayed grid cells, not ViT receptive fields.
All query sources and reference seeds are retained; no case or parameter search.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import time

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import cv2
import numpy as np
import evaluate_bnm as frozen


def mean_or_none(values):
    return float(np.mean(values)) if len(values) else None


def diagnose(run, output):
    started = time.monotonic()
    if output.exists():
        raise ValueError("Refusing to overwrite diagnostic output")
    evaluation = json.loads((run / "evaluation/receipt.json").read_text())
    if evaluation["status"] != "COMPLETE":
        raise ValueError("Completed evaluation required")
    protocol, records, binding = frozen.verify_inputs(run, run / "protocol.json")
    if binding["seal_sha256"] != evaluation["input_binding"]["seal_sha256"]:
        raise ValueError("Evaluation and diagnosis differ in prediction seal")
    output.mkdir()
    rows, increments, checks = [], [], []
    for number, record in enumerate(r for r in records if r["role"] == "query"):
        if time.monotonic() - started > 1200:
            raise TimeoutError("1200 second CPU diagnostic budget")
        path = run / "predictions" / record["file"]
        with np.load(path, allow_pickle=False) as saved:
            grids = saved["grid_scores"].copy()
            scores = saved["image_scores"].copy()
            keep = saved["keep"].copy()
            active = saved["bnm_active_mid"].copy()
            hw = tuple(map(int, saved["native_hw"]))
        mask = frozen.load_mask(record, Path(protocol["data_root"]), hw)
        grid_hw = grids.shape[1:]
        gt_fraction = cv2.resize(mask.astype(np.float64), (grid_hw[1], grid_hw[0]), interpolation=cv2.INTER_AREA).ravel()
        foreground = cv2.resize(keep.reshape(grid_hw).astype(np.uint8), (hw[1], hw[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
        bg = foreground & ~mask
        if not bg.any() or not np.all((gt_fraction >= -1e-6) & (gt_fraction <= 1 + 1e-6)):
            raise ValueError("Invalid diagnostic partition")
        gt_fraction = np.clip(gt_fraction, 0, 1)
        flat = grids.reshape(5, -1)
        k = max(1, int(flat.shape[1] * .01))
        top_indices = [np.argsort(-values, kind="stable")[:k] for values in flat]
        error = float(np.max(np.abs([flat[i, ids].mean() - scores[i] for i, ids in enumerate(top_indices)])))
        inferred_mid = 2 * flat[1] - flat[0]
        mid_error = float(np.max(np.abs(np.maximum(flat[0], inferred_mid) - flat[2])))
        if error > 1e-12 or mid_error > 2e-6 or min(float((flat[2]-flat[0]).min()), float((flat[4]-flat[2]).min())) < -2e-5:
            raise ValueError("Score reconstruction/order check failed")
        active_grid = np.zeros(len(keep), dtype=bool)
        active_grid[keep] = active
        identity = {key: record[key] for key in ("class_name", "seed", "id", "label")}
        checks.append({**identity, "score_error": error, "inferred_mid_max_error": mid_error})
        arm_rows = []
        for index, arm in enumerate(protocol["arms"]):
            native = frozen.render_map(grids[index], hw)
            ids = top_indices[index]
            cutoff = flat[index, ids[-1]]
            tied_total = int(np.count_nonzero(flat[index] == cutoff))
            tied_selected = int(np.count_nonzero(flat[index, ids] == cutoff))
            if not np.isfinite(native).all():
                raise ValueError("Nonfinite native map")
            gt_mean = mean_or_none(native[mask])
            fg_mean = float(native[bg].mean())
            fg_q99 = float(np.quantile(native[bg], .99))
            item = {**identity, "arm": arm, "image_score": float(scores[index]), "topk_cells": k,
                    "topk_gt_area_fraction_mean": float(gt_fraction[ids].mean()),
                    "topk_gt_intersection_cell_fraction": float(np.mean(gt_fraction[ids] > 0)),
                    "topk_has_gt_intersection": bool(np.any(gt_fraction[ids] > 0)),
                    "topk_kept_cell_fraction": float(keep[ids].mean()),
                    "topk_cutoff_tie_total": tied_total, "topk_cutoff_tie_selected": tied_selected,
                    "topk_cross_cutoff_tie": bool(tied_total > tied_selected),
                    "native_gt_mean": gt_mean, "native_foreground_non_gt_mean": fg_mean,
                    "native_foreground_non_gt_q99": fg_q99,
                    "gt_mean_minus_foreground_non_gt_mean": None if gt_mean is None else gt_mean-fg_mean,
                    "gt_mean_minus_foreground_non_gt_q99": None if gt_mean is None else gt_mean-fg_q99,
                    "gt_fraction_within_shared_foreground": float(foreground[mask].mean()) if record["label"] else None}
            arm_rows.append(item)
            rows.append(item)
        for name, before, after in (("add_mid_max", 0, 2), ("enforce_shared_token", 2, 4), ("total_bnm", 0, 4)):
            a, b = arm_rows[before], arm_rows[after]
            old_ids = top_indices[before]
            same_cells_increment = float((flat[after, old_ids] - flat[before, old_ids]).mean())
            selection_bonus = float(scores[after] - flat[after, old_ids].mean())
            if selection_bonus < -1e-12 or abs(same_cells_increment + selection_bonus - (scores[after]-scores[before])) > 1e-12:
                raise ValueError("Readout decomposition failed")
            increments.append({**identity, "step": name, "image_score_delta": float(scores[after]-scores[before]),
                "old_topk_score_increment": same_cells_increment, "new_topk_selection_bonus": selection_bonus,
                "topk_cell_overlap_fraction": float(len(set(old_ids) & set(top_indices[after])) / k),
                "topk_gt_area_fraction_delta": b["topk_gt_area_fraction_mean"]-a["topk_gt_area_fraction_mean"],
                "native_gt_mean_delta": None if not record["label"] else b["native_gt_mean"]-a["native_gt_mean"],
                "native_foreground_non_gt_mean_delta": b["native_foreground_non_gt_mean"]-a["native_foreground_non_gt_mean"],
                "native_gt_contrast_delta": None if not record["label"] else b["gt_mean_minus_foreground_non_gt_mean"]-a["gt_mean_minus_foreground_non_gt_mean"],
                "bnm_mid_active_fraction_all_kept": float(active.mean()),
                "bnm_mid_active_fraction_topk": float(active_grid[top_indices[4][keep[top_indices[4]]]].mean()),
                "mid_min_exceeds_deep_min_fraction_kept": float(np.mean(inferred_mid[keep] > flat[0, keep]+2e-6))})
        if number % 64 == 63:
            print(json.dumps({"records": number+1, "elapsed_seconds": time.monotonic()-started}), flush=True)
    if len(rows) != 1920 or len(increments) != 1152:
        raise ValueError("Incomplete query diagnostic matrix")
    groups = {}
    fields = [k for k in increments[0] if k not in ("class_name", "seed", "id", "label", "step")]
    for cls in protocol["classes"]:
        for label in (0, 1):
            for step in ("add_mid_max", "enforce_shared_token", "total_bnm"):
                group = [r for r in increments if r["class_name"] == cls and r["label"] == label and r["step"] == step]
                groups[f"{cls}/{label}/{step}"] = {"records": len(group), "unique_sources": len({r["id"] for r in group}),
                    **{key: {"mean": mean_or_none([r[key] for r in group if r[key] is not None]),
                             "median": None if group[0][key] is None else float(np.median([r[key] for r in group]))} for key in fields}}
    for filename, items in (("per_image.csv", rows), ("increments.csv", increments)):
        with (output / filename).open("x", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(items[0]), lineterminator="\n")
            writer.writeheader(); writer.writerows(items)
    summary = {"status": "POST_HOC_DESCRIPTIVE", "groups": groups,
        "max_image_score_reconstruction_error": max(r["score_error"] for r in checks),
        "max_mid_distance_reconstruction_error": max(r["inferred_mid_max_error"] for r in checks),
        "scope": "All 128 query sources x 3 reference seeds; descriptive means, no significance/causal claim.",
        "limits": ["GT fraction uses area projection to displayed grid cells, not token receptive fields or exact native top-pixel support.",
                   "Readout cutoff ties use ascending flat index, never GT; cutoff tie counts and kept-cell fractions are recorded.",
                   "Foreground diagnostic partition uses nearest-resized shared keep mask, not GT-derived object segmentation.",
                   "Absolute score/contrast increments are not invariant to score scaling; ranking attribution is evaluated separately.",
                   "Old-topk increment plus new selection bonus is an exact algebraic decomposition, not a causal intervention."]}
    frozen.json_write(output / "summary.json", summary)
    frozen.json_write(output / "receipt.json", {"status": "COMPLETE_POST_HOC", "new_encoder_forwards": 0,
        "script_sha256": frozen.sha256(__file__), "input_binding": binding,
        "evaluation_receipt_sha256": frozen.sha256(run / "evaluation/receipt.json"),
        "elapsed_seconds": time.monotonic()-started, "query_records": len(checks),
        "outputs": {p.name: frozen.sha256(p) for p in output.iterdir() if p.is_file()}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    diagnose(args.run_root, args.output)
