"""Isolate GT projection effects on frozen VisA anomaly–normal map pairs."""
import csv
import json
import sys
import time
from pathlib import Path

from scripts.cross_layer_audit import matched_normal as base

np = base.np
require = base.require
ARMS = ("original_area", "original_nearest", "fixed_pair_area", "fixed_pair_nearest",
        "fixed_area", "fixed_nearest", "shared", "area_only", "nearest_only")
METRICS = ("defect_delta", "normal_delta", "interaction")
SEEDS = base.SEEDS


def project_case(asset, keep, maps, anomaly, parity):
    path = base.mask_path("visa", asset["mask"])
    require(base.sha(path) == asset["mask_sha256"], "GT SHA")
    raw = base.cv2.imread(str(path), base.cv2.IMREAD_GRAYSCALE)
    require(raw is not None and list(raw.shape[::-1]) == asset["size_wh"] and raw.any(), "GT geometry")
    projected = [(base.project(raw > 0, keep.shape, mode) > 0) & keep for mode in base.PROJECTIONS]
    for mode, positive in zip(base.PROJECTIONS, projected, strict=True):
        negative = keep & ~positive
        for layer, values in zip(base.LAYERS, maps[anomaly, 0], strict=True):
            old = parity[anomaly, mode, layer]
            require(int(old["positive_count"]) == positive.sum(), "B1 projection parity")
            if positive.any() and negative.any():
                require(abs(base.auc(values, positive, negative) - float(old["auroc"])) < 1e-12, "B1 AUC parity")
    return projected


def compare_class(class_name, assets, keeps, maps, parity):
    anomalies = sorted(k for k in assets if k[0] == class_name and assets[k]["label"] == 1)
    normals = sorted(k for k in assets if k[0] == class_name and assets[k]["label"] == 0)
    require((len(anomalies), len(normals)) == (32, 100), "class counts")
    scores = {arm: np.full((32, 100, 3, 4), np.nan) for arm in ARMS}
    image_info = []
    mixture_checks = 0
    for i, anomaly in enumerate(anomalies):
        keep = keeps[anomaly]
        area, nearest = project_case(assets[anomaly], keep, maps, anomaly, parity)
        union = area | nearest
        shared, area_only, nearest_only = area & nearest, area & ~nearest, nearest & ~area
        parts = (shared, area_only, nearest_only)
        counts = {key: int(mask.sum()) for key, mask in zip(
            ("area", "nearest", "shared", "area_only", "nearest_only"), (area, nearest, *parts), strict=True)}
        info = {"class_name": class_name, "image": anomaly[1], **{f"{k}_patches": v for k, v in counts.items()}}
        image_info.append(info)
        if not area.any() or not nearest.any():
            info["excluded_reason"] = "empty_projection"
            continue
        pool = []
        for j, normal in enumerate(normals):
            normal_keep = keeps[normal]
            require(normal_keep.shape == keep.shape, "grid mismatch")
            common_keep = keep & normal_keep
            negative = common_keep & ~union
            area_eligible = bool(normal_keep[area].all() and (common_keep & ~area).any())
            nearest_eligible = bool(normal_keep[nearest].all() and (common_keep & ~nearest).any())
            fixed = bool(area_eligible and nearest_eligible and negative.any())
            pool.append((j, normal, common_keep, negative, area_eligible, nearest_eligible, fixed))
        if not any(p[-1] for p in pool):
            info["excluded_reason"] = "no_fixed_pair"
            continue
        info["excluded_reason"] = ""
        for j, normal, common_keep, negative, area_eligible, nearest_eligible, fixed in pool:
            area_negative = common_keep & ~area
            nearest_negative = common_keep & ~nearest
            masks = {}
            if area_eligible:
                masks["original_area"] = area, area_negative
            if nearest_eligible:
                masks["original_nearest"] = nearest, nearest_negative
            if fixed:
                masks.update(fixed_pair_area=(area, area_negative), fixed_pair_nearest=(nearest, nearest_negative),
                             fixed_area=(area, negative), fixed_nearest=(nearest, negative))
                for arm, positive in zip(("shared", "area_only", "nearest_only"), parts, strict=True):
                    if positive.any():
                        masks[arm] = positive, negative
            for seed in SEEDS:
                layers = maps[anomaly, seed] + maps[normal, seed]
                for arm, (positive, reference) in masks.items():
                    scores[arm][i, j, seed] = [base.auc(a, positive, reference) for a in layers]
                if fixed:
                    for projection, exclusive in (("area", "area_only"), ("nearest", "nearest_only")):
                        combined = sum(scores[arm][i, j, seed] * counts[arm]
                                       for arm in ("shared", exclusive) if counts[arm])
                        require(np.allclose(combined / counts[projection], scores["fixed_" + projection][i, j, seed],
                                            rtol=0, atol=1e-14), "positive-footprint AUC decomposition")
                        mixture_checks += 4
    return scores, image_info, mixture_checks


def summarize_class(scores, image_info, rng, replicas):
    anomaly_weights = rng.multinomial(32, np.full(32, 1/32), size=replicas)
    normal_weights = rng.multinomial(100, np.full(100, 1/100), size=replicas)
    arms = {}
    for arm, values in scores.items():
        arms[arm] = (base.summarize(values, anomaly_weights, normal_weights)
                     if np.isfinite(values).any() else {"matched_anomalies": 0, "matched_pairs": 0, "seeds": []})
    # This paired contrast shares pairs, reference negatives and bootstrap draws by construction.
    require(np.array_equal(np.isnan(scores["fixed_area"]), np.isnan(scores["fixed_nearest"])), "fixed pair coverage")
    fixed_gap = scores["fixed_nearest"] - scores["fixed_area"]
    fixed = base.summarize(fixed_gap, anomaly_weights, normal_weights) if np.isfinite(fixed_gap).any() else None

    stages = []
    for name in ("original", "fixed_pair", "fixed"):
        area, nearest = arms[name + "_area"], arms[name + "_nearest"]
        require(area["matched_anomalies"] == nearest["matched_anomalies"], "nesting changed anomaly cohort")
        stages.append({"stage": name, "seeds": [
            {"seed": a["seed"], **{m: n[m]["mean"] - a[m]["mean"] for m in METRICS}}
            for a, n in zip(area["seeds"], nearest["seeds"], strict=True)
        ]})
    rows = []
    for i, info in enumerate(image_info):
        for arm, values in scores.items():
            valid = np.isfinite(values[i, :, 0, 0])
            n = int(valid.sum())
            for seed in SEEDS:
                row = dict(info, arm=arm, seed=seed, matches=n)
                if n:
                    defect9, defect12, normal9, normal12 = values[i, valid, seed].mean(axis=0)
                    defect, normal = float(defect9 - defect12), float(normal9 - normal12)
                    row.update(defect_delta=defect, normal_delta=normal, interaction=defect-normal)
                else:
                    row.update(defect_delta=None, normal_delta=None, interaction=None)
                rows.append(row)
    return {"arms": arms, "nearest_minus_area": stages, "fixed_gap_ci": fixed}, rows


def main(home, contract_path, out):
    start = time.monotonic()
    contract = base.read_json(contract_path)
    require(base.sha(Path(__file__)) == contract["script_sha256"], "script hash")
    require(base.sha(Path(base.__file__)) == contract["loader_sha256"], "loader hash")
    require(base.sha(Path(base.b1_evaluate.__file__)) == contract["projection_code_sha256"], "B1 projection hash")
    require(not out.exists(), "output already exists")
    assets, keeps, maps, parity, _, total_bytes = base.load_inputs(home, contract)
    result = {"contract_sha256": base.sha(contract_path), "verified_maps": len(maps), "map_bytes": total_bytes,
              "verified_mask_count": 64, "classes": {}}
    rows = []
    rng = np.random.default_rng(contract["bootstrap_seed"])
    for class_name in base.CLASSES:
        scores, info, count = compare_class(class_name, assets, keeps, maps, parity)
        summary, class_rows = summarize_class(scores, info, rng, contract["bootstrap_replicates"])
        result["classes"][class_name] = {**summary, "pair_layer_auc_mixture_checks": count}
        rows.extend(class_rows)
    shared = result["classes"]["pcb1"]["arms"]["shared"]["seeds"]
    passing = [r["seed"] for r in shared if r["defect_delta"]["mean"] > 0 and r["interaction"]["mean"] > 0]
    result["pcb1_shared_seeds_passing"] = passing
    result["passes_continuation_screen"] = passing == list(SEEDS)
    result["runtime"] = {"wall_seconds": time.monotonic() - start, "numpy": np.__version__,
                         "opencv": base.cv2.__version__}
    out.mkdir()
    with (out / "projection_per_anomaly.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    result["per_anomaly_sha256"] = base.sha(out / "projection_per_anomaly.csv")
    (out / "projection_summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(*(Path(p) for p in sys.argv[1:]))
