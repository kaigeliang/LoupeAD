"""Evaluate three matched retrieval arms after verification of the producer seal."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import argparse
import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

# Shared identity and SHA utilities. This script runs on CPU.
from produce import COURSE, GEOMETRY, HERE, HOST, PROTOCOL, key, read, save, sha

ARMS = ("Whole", "LoFusion", "HiFusion")
CONTRASTS = ((1, 0), (2, 0), (2, 1))
SEEDS = (0, 1, 2)
METRICS = ("image_auroc", "image_ap", "recall", "fpr", "pixel_auroc", "pixel_ap", "aupro_030")
PIXEL_METRICS = METRICS[4:]
DRAWS = 1000
BOOT_BINS = 2048


def load_metric_module(protocol):
    path = HOST / "crop6_evaluate.py"
    assert sha(path) == protocol["metric_source_sha256"]
    spec = importlib.util.spec_from_file_location("crop_metrics", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def grids(path, image, legacy, shot):
    with np.load(path, allow_pickle=False) as raw:
        assert raw["image"].item() == image
        whole, low, high = (raw[name] for name in ("W", "L", "H"))
        if legacy:
            whole, low, high = (grid[:, shot] for grid in (whole, low, high))
        keep = raw["keep"] if legacy else np.ones((28, 28), dtype=bool)
        size = tuple(raw["wh"].tolist())
    return whole, low, high, keep, size


def maps(core, whole, low, high, keep, size):
    for w, l, h in zip(whole, low, high):
        w = core.render_whole(w)
        yield (w, .5 * w + .5 * core.stitch(l, size, keep),
               .5 * w + .5 * core.stitch(h, size, keep))


def pixel_hist(s, gt, weights, bins, upper):
    idx = np.minimum((s.astype(np.float64) * ((bins - 1) / upper)).astype(np.int32), bins - 1)
    return np.stack([
        np.bincount(idx[gt], minlength=bins),
        np.bincount(idx[~gt], minlength=bins),
        np.bincount(idx[gt], weights=weights, minlength=bins),
    ])


def pixel_result(hist):
    h = hist[..., ::-1]
    pos, neg, region = np.moveaxis(h, -2, 0)
    tp = np.cumsum(pos, axis=-1)
    fp = np.cumsum(neg, axis=-1)
    pro = np.cumsum(region, axis=-1)
    tpr = tp / tp[..., -1:]
    fpr = fp / fp[..., -1:]
    pro /= pro[..., -1:]
    before_tpr = np.concatenate([np.zeros_like(tpr[..., :1]), tpr[..., :-1]], axis=-1)
    before_fpr = np.concatenate([np.zeros_like(fpr[..., :1]), fpr[..., :-1]], axis=-1)
    before_pro = np.concatenate([np.zeros_like(pro[..., :1]), pro[..., :-1]], axis=-1)
    dx = fpr - before_fpr
    auroc = np.sum(dx * (tpr + before_tpr) / 2, axis=-1)
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    ap = np.sum(pos / tp[..., -1:] * precision, axis=-1)
    truncated_dx = np.maximum(0, np.minimum(.30, fpr) - before_fpr)
    weight = np.divide(truncated_dx, dx, out=np.zeros_like(dx), where=dx > 0)
    pro_end = before_pro + (pro - before_pro) * weight
    aupro = np.sum(truncated_dx * (before_pro + pro_end) / 2, axis=-1) / .30
    return np.stack([auroc, ap, aupro], axis=-1)


def image_metrics(labels, scores, predicted):
    return np.array([roc_auc_score(labels, scores), average_precision_score(labels, scores),
                     predicted[labels].mean(), predicted[~labels].mean()])


def bootstrap_counts(rng, labels):
    total = np.zeros((DRAWS, len(labels)), dtype=np.float64)
    for subset in (labels, ~labels):
        n = int(subset.sum())
        total[:, subset] = rng.multinomial(n, np.full(n, 1. / n), size=DRAWS)
    return total


def extract_mask(rgb, ev, row):
    shape = (448, 448)
    if row["label"]:
        with Image.open(rgb / row["mask"]) as src:
            gt = np.asarray(src.convert("L").resize(shape, Image.Resampling.NEAREST)) > 0
    else:
        gt = np.zeros(shape, dtype=bool)
    return gt, ev.components(gt)[-1]


def class_result(core, ev, paths, ids, n_cal, rows, rgb, legacy, shot, rng):
    upper = 0.
    for image, path in zip(ids, paths):
        upper = max(upper, *(float(grid.max()) for grid in grids(path, image, legacy, shot)[:3]))
    upper += max(1e-6, 1e-6 * upper)
    n_test = len(ids) - n_cal
    scores = np.empty((3, 3, len(ids)))
    detail_hist = np.zeros((3, 3, 3, 131072), dtype=np.float64)
    per_image_hist = np.empty((3, 3, n_test, 3, BOOT_BINS), dtype=np.float32)
    # The two-resolution approximation is checked on identical maps and masks.
    coarse_hist = np.zeros((3, 3, 3, 65536), dtype=np.float64)
    for index, (image, path) in enumerate(zip(ids, paths)):
        if index >= n_cal:
            gt, weights = extract_mask(rgb, ev, rows[image])
        for seed, bundle in enumerate(maps(core, *grids(path, image, legacy, shot))):
            for arm, array in enumerate(bundle):
                assert np.isfinite(array).all() and array.min() >= 0 and array.max() < upper
                scores[seed, arm, index] = core.top(array)
                if index >= n_cal:
                    for dst, bins in ((detail_hist, 131072), (coarse_hist, 65536)):
                        dst[seed, arm] += pixel_hist(array, gt, weights, bins, upper)
                    per_image_hist[seed, arm, index - n_cal] = pixel_hist(array, gt, weights, BOOT_BINS, upper)
    labels = np.array([rows[image]["label"] for image in ids[n_cal:]], dtype=bool)
    thresholds = np.quantile(scores[:, :, :n_cal], .95, axis=-1)
    test_scores = scores[:, :, n_cal:]
    predicted = test_scores > thresholds[..., None]
    sample_counts = bootstrap_counts(rng, labels)
    point = np.zeros((3, 3, len(METRICS)))
    boot = np.empty((3, 3, DRAWS, len(METRICS)), dtype=np.float64)
    high_resolution = pixel_result(detail_hist)
    low_resolution = pixel_result(coarse_hist)
    bootstrap_full = pixel_result(per_image_hist.sum(axis=2, dtype=np.float64))
    point[:, :, 4:] = high_resolution
    for seed in SEEDS:
        for arm in range(3):
            test = test_scores[seed, arm]
            pred = predicted[seed, arm]
            point[seed, arm, :4] = image_metrics(labels, test, pred)
            for draw, count in enumerate(sample_counts):
                selected = np.repeat(np.arange(n_test), count.astype(int))
                boot[seed, arm, draw, :4] = image_metrics(labels[selected], test[selected], pred[selected])
            source = per_image_hist[seed, arm].reshape(n_test, 3 * BOOT_BINS).astype(np.float64)
            for start in range(0, DRAWS, 100):
                subset = slice(start, start + 100)
                hist = (sample_counts[subset] @ source).reshape(-1, 3, BOOT_BINS)
                boot[seed, arm, subset, 4:] = pixel_result(hist)
    return point, boot, abs(high_resolution - low_resolution), abs(high_resolution - bootstrap_full), thresholds


def main(mode):
    cv2.setNumThreads(1)
    legacy = mode == "dino_cached"
    protocol = read(PROTOCOL)
    receipt = read(COURSE / "frozen_receipt.json")
    manifest_path = COURSE / "manifest.json"
    assert sha(manifest_path) == receipt["manifest_sha256"] == protocol["manifest_sha256"]
    assert sha(GEOMETRY / "pilot_core.py") == protocol["geometry_sha256"]
    manifest = read(manifest_path)
    sys.path.insert(0, str(GEOMETRY))
    import pilot_core as core

    source = COURSE / "hifusion_native_grids" if legacy else HERE / "production"
    seal_path = source / "complete.json"
    seal = read(seal_path)
    if legacy:
        assert seal["status"] == "SCORES_COMPLETE" and seal["classes"] == 15
        assert seal["manifest_sha256"] == protocol["manifest_sha256"]
    else:
        assert seal["status"] == "SCORES_SEALED" and len(seal["classes"]) == 15
        run = source / "run.json"
        assert seal["run_sha256"] == sha(run)
        assert read(run)["protocol_sha256"] == sha(PROTOCOL)
    # GT is opened only following producer seal checks.
    gt_path = COURSE / "ground_truth.json"
    assert sha(gt_path) == receipt["ground_truth_sha256"]
    rows = read(gt_path)
    rgb = COURSE / "core_input/assets/rgb"
    ev = load_metric_module(protocol)
    output = HERE / (mode + "_metrics")
    output.mkdir()
    classes, draws = [], []
    cells = {}
    rng = np.random.default_rng(20261118)
    shot = manifest["shots"].index(4)
    worst_bins = np.zeros(3)
    worst_boot = np.zeros(3)
    for name, cell in manifest["classes"].items():
        cal = cell["seeds"]["0"]["4"]["calibration"]
        ids = cal + cell["test"]
        assert len(cal) == 20
        folder = source / name
        paths = [folder / (key(image) + ".npz") for image in ids]
        if legacy:
            assert read(folder / "index.json")["query_images"] == ids
            assert read(folder / "complete.json")["queries"] == len(ids)
        else:
            class_seal = folder / "seal.json"
            assert sha(class_seal) == seal["classes"][name]
            meta = read(class_seal)
            assert meta["ids"] == ids
            assert meta["references"] == [cell["seeds"][str(s)]["4"]["references"] for s in SEEDS]
            assert all(sha(path) == meta["sha256"][image] for path, image in zip(paths, ids))
        for image in cell["test"]:
            row = rows[image]
            if row["label"]:
                assert sha(rgb / row["mask"]) == row["mask_sha256"]
        point, boot, delta, boot_error, thresholds = class_result(
            core, ev, paths, ids, len(cal), rows, rgb, legacy, shot, rng,
        )
        cells[name] = {
            "values_seed_arm_metric": point.tolist(),
            "thresholds_seed_arm": thresholds.tolist(),
            "histogram_error_max_by_metric": delta.max(axis=(0, 1)).tolist(),
            "bootstrap_histogram_error_max_by_metric": boot_error.max(axis=(0, 1)).tolist(),
        }
        save(output / (name + ".json"), cells[name])
        worst_bins = np.maximum(worst_bins, delta.max(axis=(0, 1)))
        worst_boot = np.maximum(worst_boot, boot_error.max(axis=(0, 1)))
        classes.append(point)
        draws.append(boot.mean(axis=0))
        print("CLASS_EVALUATED", mode, name, flush=True)
    assert len(classes) == 15
    macro_by_seed = np.stack(classes).mean(axis=0)
    macro_mean = macro_by_seed.mean(axis=0)
    bootstrap_macro = np.stack(draws).mean(axis=0)
    contrasts = {}
    for a, b in CONTRASTS:
        ci = np.quantile(bootstrap_macro[a] - bootstrap_macro[b], [.025, .975], axis=0)
        diff = macro_mean[a] - macro_mean[b]
        contrasts[f"{ARMS[a]} minus {ARMS[b]}"] = dict(zip(METRICS, [
            {"delta": float(d), "ci95": [float(l), float(h)]}
            for d, l, h in zip(diff, *ci)
        ]))
    save(output / "results.json", {
        "status": "EVALUATED", "mode": mode, "source_seal_sha256": sha(seal_path),
        "protocol_sha256": sha(PROTOCOL), "evaluation_source_sha256": sha(Path(__file__)),
        "metric_order": METRICS, "arm_order": ARMS, "seed_order": SEEDS,
        "macro_mean_arm_metric": macro_mean.tolist(),
        "macro_sample_std_arm_metric": macro_by_seed.std(axis=0, ddof=1).tolist(),
        "macro_seed_arm_metric": macro_by_seed.tolist(), "cells": cells,
        "contrasts": contrasts, "bootstrap_draws": DRAWS,
        "bootstrap_pixel_histogram_bins": BOOT_BINS, "pixel_histogram_bins": [65536, 131072],
        "worst_bin_difference": dict(zip(PIXEL_METRICS, worst_bins.tolist())),
        "worst_bootstrap_bin_difference": dict(zip(PIXEL_METRICS, worst_boot.tolist())),
    })
    print("METRICS_COMPLETE", mode, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("patchcore_style", "dino_cached"))
    main(parser.parse_args().mode)
