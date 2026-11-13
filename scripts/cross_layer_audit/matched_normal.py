"""Compare frozen VisA layer rankings against spatially matched normal regions."""
import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
from scripts.cross_layer_audit import b1_evaluate
from scripts.cross_layer_audit.b1_evaluate import mask_path, project, require, sha
import cv2
import numpy as np

cv2.setNumThreads(1)
CLASSES = ("candle", "pcb1")
LAYERS = ("L9", "L12")
PROJECTIONS = ("area", "nearest")
SEEDS = (0, 1, 2)


def read_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def identity(row):
    return row["class_name"], row["image"]


def auc(scores, positive, negative):
    sorted_negatives = np.sort(scores[negative])
    positives = scores[positive]
    left = np.searchsorted(sorted_negatives, positives, side="left")
    right = np.searchsorted(sorted_negatives, positives, side="right")
    return float((left + right).sum() / (2 * len(positives) * len(sorted_negatives)))


def index_rows(rows, make_key):
    result = {make_key(row): row for row in rows}
    require(len(result) == len(rows), "duplicate records")
    return result


def in_scope(row):
    return row["dataset"] == "visa" and row["class_name"] in CLASSES


def load_inputs(home, contract):
    for relative, expected in contract["input_sha256"].items():
        require(sha(home / relative) == expected, f"input hash mismatch: {relative}")

    paths = {name: home / value for name, value in contract["paths"].items()}
    b1, newer, b2 = (paths[name] for name in ("b1", "newer", "b2"))
    b1_seal = read_json(b1 / "prediction_seal.json")
    newer_seal = read_json(newer / "prediction_seal.json")
    b1_eval = read_json(b1 / "b1_evaluation_seal.json")
    newer_eval = read_json(newer / "evaluation_seal.json")
    b2_eval = read_json(b2 / "b2_evaluation_seal.json")
    require(b1_seal["status"] == "PREDICTIONS_SEALED_BEFORE_GT", "B1 status")
    require(newer_seal["status"] == "SEED_PREDICTIONS_SEALED_BEFORE_GT", "seed status")
    require(b1_eval["prediction_seal_sha256"] == sha(b1 / "prediction_seal.json"), "B1 evaluation binding")
    require(newer_eval["prediction_seal_sha256"] == sha(newer / "prediction_seal.json"), "seed evaluation binding")
    require(b2_eval["prediction_seal_sha256"] == sha(b2 / "prediction_seal.json"), "B2 evaluation binding")

    for root, filename, expected in (
        (b1, "predictions.json", b1_seal["predictions_sha256"]),
        (newer, "test_predictions.json", newer_seal["test_predictions_sha256"]),
        (b1, "b1_image_metrics.csv", b1_eval["files"]["b1_image_metrics.csv"]),
        (b2, "b2_paired_changes.csv", b2_eval["files"]["b2_paired_changes.csv"]),
        (newer, "paired.csv", newer_eval["files"]["paired.csv"]),
    ):
        require(sha(root / filename) == expected, f"sealed table hash: {filename}")

    scopes = [s for s in read_json(paths["scope"])["scope"] if in_scope(s)]
    assets = {(s["class_name"], image): s["expected_assets"][image]
              for s in scopes for image in s["test"]}
    views = [r["view"] for r in read_json(paths["a4"])["records"]]
    views = index_rows([v for v in views if v["role"] == "test" and in_scope(v)], identity)
    require(assets.keys() == views.keys() and len(assets) == 264, "VisA test cohort")
    older_rows = [r for r in read_json(b1 / "predictions.json") if in_scope(r)]
    newer_rows = [r for r in read_json(newer / "test_predictions.json") if in_scope(r)]
    rows = index_rows(older_rows + newer_rows, lambda r: (identity(r), r.get("seed", 0)))
    require(set(rows) == {(k, s) for k in assets for s in SEEDS}, "seed map coverage")

    prediction_rows = read_csv(b2 / "b2_paired_changes.csv") + read_csv(newer / "paired.csv")
    predictions = index_rows(
        [r for r in prediction_rows if in_scope(r) and "L" + r["layer"] in LAYERS],
        lambda r: (identity(r), int(r.get("seed", 0)), "L" + r["layer"]),
    )
    require(len(predictions) == 264 * 3 * 2, "sealed prediction coverage")
    keep_masks, maps = {}, {}
    total_bytes = 0
    for key, view in sorted(views.items()):
        shape = tuple(view["grid"])
        require(view["size_wh"] == assets[key]["size_wh"], "scope dimensions")
        for seed in SEEDS:
            row = rows[key, seed]
            require(row["key"] == view["key"] and tuple(row["grid"]) == shape
                    and row.get("size_wh", view["size_wh"]) == view["size_wh"], "map identity/geometry")
            root = b1 if seed == 0 else newer
            map_path = root / row["map"]
            require(map_path.parent == root / "maps" and sha(map_path) == row["map_sha256"], "map hash")
            total_bytes += map_path.stat().st_size
            with np.load(map_path, allow_pickle=False) as archive:
                keep = archive["keep"]
                require(keep.shape == shape and keep.dtype == np.bool_ and keep.any(), "invalid keep")
                if seed == 0:
                    keep_masks[key] = keep
                require(np.array_equal(keep, keep_masks[key]), "keep changed across seeds")
                layers = [archive[layer] for layer in LAYERS]
            for layer, values in zip(LAYERS, layers, strict=True):
                require(values.shape == shape and np.isfinite(values).all(), "invalid distance map")
                prediction = predictions[key, seed, layer]
                top_n = max(1, values.size // 100)
                top_score = np.partition(values.ravel(), values.size - top_n)[-top_n:].mean()
                require(float(top_score) == float(prediction["score"]), "native top1 score parity")
                require(int(prediction["label"]) == assets[key]["label"]
                        and int(prediction["pred"]) == (top_score > float(prediction["threshold"])), "label/alarm parity")
            maps[key, seed] = layers

    parity_rows = [r for r in read_csv(b1 / "b1_image_metrics.csv")
                   if in_scope(r) and r["label"] == "1" and "L" + r["layer"] in LAYERS]
    parity = index_rows(parity_rows, lambda r: (identity(r), r["projection"], "L" + r["layer"]))
    require(len(parity) == 64 * 2 * 2, "B1 GT parity rows")
    return assets, keep_masks, maps, parity, predictions, total_bytes


def compare_class(class_name, assets, keeps, maps, parity, predictions):
    anomalies = sorted(k for k in assets if k[0] == class_name and assets[k]["label"] == 1)
    normals = sorted(k for k in assets if k[0] == class_name and assets[k]["label"] == 0)
    require((len(anomalies), len(normals)) == (32, 100), "unexpected class counts")
    # Final axis holds anomaly L9, anomaly L12, normal L9, normal L12.
    scores = {p: np.full((32, 100, 3, 4), np.nan) for p in PROJECTIONS}
    rows = []
    for i, anomaly in enumerate(anomalies):
        asset = assets[anomaly]
        mask = mask_path("visa", asset["mask"])
        require(sha(mask) == asset["mask_sha256"], "GT SHA")
        raw = cv2.imread(str(mask), cv2.IMREAD_GRAYSCALE)
        require(raw is not None and list(raw.shape[::-1]) == asset["size_wh"] and raw.any(), "GT geometry")
        keep = keeps[anomaly]
        for projection in PROJECTIONS:
            positive = (project(raw > 0, keep.shape, projection) > 0) & keep
            positive_count = int(positive.sum())
            for layer, layer_map in zip(LAYERS, maps[anomaly, 0], strict=True):
                old = parity[anomaly, projection, layer]
                require(int(old["positive_count"]) == positive_count, "B1 positive support parity")
                negative = keep & ~positive
                if positive_count and negative.any():
                    require(abs(auc(layer_map, positive, negative) - float(old["auroc"])) < 1e-12, "B1 AUC parity")
            if positive_count:
                for j, normal in enumerate(normals):
                    normal_keep = keeps[normal]
                    require(normal_keep.shape == keep.shape, "same-class grid mismatch")
                    if not normal_keep[positive].all():
                        continue
                    negative = keep & normal_keep & ~positive
                    if negative.any():
                        for seed in SEEDS:
                            scores[projection][i, j, seed] = [
                                auc(values, positive, negative)
                                for values in maps[anomaly, seed] + maps[normal, seed]
                            ]
            values = scores[projection][i]
            count = int(np.isfinite(values[:, 0, 0]).sum())
            for seed in SEEDS:
                means = np.nanmean(values[:, seed], axis=0).tolist() if count else [None] * 4
                row = dict(class_name=class_name, image=anomaly[1], projection=projection, seed=seed,
                           positive_patches=positive_count, normal_matches=count,
                           no_match_reason="" if count else ("no_normal_support" if positive_count else "no_positive_patch"),
                           **{name: v for name, v in zip(("defect_l9", "defect_l12", "normal_l9", "normal_l12"), means, strict=True)})
                if count:
                    defect_delta = means[0] - means[1]
                    normal_delta = means[2] - means[3]
                    row.update(defect_delta=defect_delta, normal_delta=normal_delta, interaction=defect_delta-normal_delta)
                else:
                    row.update(defect_delta=None, normal_delta=None, interaction=None)
                rows.append(row)
    switches = []
    for seed in SEEDS:
        pairs = [(assets[k]["label"], int(predictions[k, seed, "L12"]["pred"]), int(predictions[k, seed, "L9"]["pred"]))
                 for k in anomalies + normals]
        switches.append(dict(seed=seed, rescue=pairs.count((1, 0, 1)), lost_tp=pairs.count((1, 1, 0)),
                             new_fp=pairs.count((0, 0, 1)), removed_fp=pairs.count((0, 1, 0))))
    return scores, rows, switches


def summarize(scores, anomaly_counts, normal_counts, restriction=None):
    eligible = np.isfinite(scores[:, :, 0, 0])
    cohort = eligible.any(axis=1)
    if restriction is not None:
        cohort &= restriction
    require(cohort.any(), "no evaluable anomaly with exact normal matches")
    scores = scores[cohort]
    eligible = eligible[cohort]
    values = np.stack((scores[..., 0] - scores[..., 1], scores[..., 2] - scores[..., 3]), axis=-1)
    clean = np.where(eligible[..., None, None], values, 0)
    pair_counts = eligible.sum(axis=1)
    image_means = clean.sum(axis=1) / pair_counts[:, None, None]
    point = image_means.mean(axis=0)
    point = np.column_stack((point, point[:, 0] - point[:, 1]))

    # Normalize each anomaly's normal resampling weights before averaging anomalies.
    sampled_anomaly = anomaly_counts[:, cohort]
    denominator = normal_counts @ eligible.T
    keep_draw = ((denominator > 0) | (sampled_anomaly == 0)).all(axis=1) & (sampled_anomaly.sum(axis=1) > 0)
    numerator = normal_counts @ clean.transpose(1, 0, 2, 3).reshape(100, -1)
    numerator = numerator.reshape(len(normal_counts), len(pair_counts), 3, 2)
    draws = numerator / np.maximum(denominator, 1)[..., None, None]
    combined = (draws[keep_draw] * sampled_anomaly[keep_draw, :, None, None]).sum(axis=1)
    combined /= sampled_anomaly[keep_draw].sum(axis=1)[:, None, None]
    combined = np.concatenate((combined, (combined[..., 0] - combined[..., 1])[..., None]), axis=-1)
    ci = np.quantile(combined, [.025, .975], axis=0)
    return {
        "matched_anomalies": int(cohort.sum()), "matched_pairs": int(pair_counts.sum()),
        "normal_controls_used": int(eligible.any(axis=0).sum()),
        "matches_per_anomaly_min_median_max": [int(pair_counts.min()), float(np.median(pair_counts)), int(pair_counts.max())],
        "bootstrap_valid": int(keep_draw.sum()),
        "seeds": [{"seed": seed, **{name: {"mean": float(point[seed, j]), "ci95": ci[:, seed, j].tolist()}
                                   for j, name in enumerate(("defect_delta", "normal_delta", "interaction"))}}
                  for seed in SEEDS],
    }


def main(home, contract_path, out):
    started = time.monotonic()
    contract = read_json(contract_path)
    require(sha(Path(__file__)) == contract["script_sha256"], "script hash")
    require(sha(Path(b1_evaluate.__file__)) == contract["projection_code_sha256"], "B1 projection code hash")
    require(not out.exists(), "output already exists")
    # Exact tie-handling sanity check before reading any data.
    x = np.array([0., 1., 1., 2.])
    require(auc(x, np.array([0, 1, 0, 1], bool), np.array([1, 0, 1, 0], bool)) == .875, "AUC toy")
    assets, keeps, maps, parity, predictions, total_bytes = load_inputs(home, contract)
    summary = {"contract_sha256": sha(contract_path), "verified_maps": len(maps),
               "map_bytes": total_bytes, "verified_mask_count": 64, "classes": {}}
    per_image = []
    rng = np.random.default_rng(contract["bootstrap_seed"])
    for class_name in CLASSES:
        scores, rows, switches = compare_class(class_name, assets, keeps, maps, parity, predictions)
        per_image.extend(rows)
        replicas = contract["bootstrap_replicates"]
        anomaly_counts = rng.multinomial(32, np.full(32, 1/32), size=replicas)
        normal_counts = rng.multinomial(100, np.full(100, 1/100), size=replicas)
        common = np.logical_and.reduce([np.isfinite(s[:, :, 0, 0]).any(axis=1) for s in scores.values()])
        summary["classes"][class_name] = {
            "geometry": {"grid": list(next(v for k, v in keeps.items() if k[0] == class_name).shape)},
            "sealed_alarm_changes": switches,
            **{p: summarize(scores[p], anomaly_counts, normal_counts) for p in PROJECTIONS},
            "common_anomaly_cohort": {p: summarize(scores[p], anomaly_counts, normal_counts, common) for p in PROJECTIONS},
        }
    area = [row for c in summary["classes"].values() for row in c["area"]["seeds"]]
    common_area = [row for c in summary["classes"].values()
                   for row in c["common_anomaly_cohort"]["area"]["seeds"]]
    common_nearest = [row for c in summary["classes"].values()
                      for row in c["common_anomaly_cohort"]["nearest"]["seeds"]]
    summary["positive_cells"] = {
        name: sum(r["defect_delta"]["mean"] > 0 and r["interaction"]["mean"] > 0 for r in subset)
        for name, subset in (("area", area), ("area_common", common_area), ("nearest_common", common_nearest))
    }
    summary["passes_direction_screen"] = all(n == 6 for n in summary["positive_cells"].values())
    summary["runtime"] = {"wall_seconds": time.monotonic() - started, "numpy": np.__version__, "opencv": cv2.__version__}
    out.mkdir()
    with (out / "per_anomaly.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_image[0]))
        writer.writeheader()
        writer.writerows(per_image)
    summary["per_anomaly_sha256"] = sha(out / "per_anomaly.csv")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(*(Path(value) for value in sys.argv[1:]))
