"""Evaluate whole-image and window-only retrieval on sealed four-shot grids."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse
import importlib.util
import statistics
from collections import defaultdict

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score
from produce import ROOT, OLD, DATA, legacy, core, maps

METRICS = ("image_auroc", "pixel_auroc", "pixel_ap", "aupro_030", "recall", "fpr")
SEEDS = (0, 1, 2)


def evaluate(stage):
    base = ROOT / stage
    seal = core.read(base / "seal.json")
    assert seal["status"] == "SCORES_SEALED" and seal["identity"]["manifest"] == core.sha(legacy.MF) == legacy.EXPECT
    assert seal["identity"]["source"] == core.sha(ROOT/"produce.py")
    manifest = core.read(legacy.MF)["classes"]
    full = legacy.BASE / "course_runtime/full_manifest.json"
    assert core.sha(full) == "044eccf099784b82fe9cdf29f4a8ca13dd59896eddffbdf0c81f9bfa58e2228c"
    rows = {r["image"]:r for r in core.read(full)["samples"]}
    metric_path = legacy.BASE / "course_runtime/crop6_evaluate.py"
    loader = importlib.util.spec_from_file_location("course_metrics", metric_path)
    ev = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(ev)
    assert set(manifest) == set(seal["classes"])
    local = stage == "main"
    arms = ["v3_whole","v3_hicrop"] if local else ["v3_large"]
    fresh = []
    for cls, cell in manifest.items():
        folder = base / cls
        assert core.sha(folder/"complete.json") == seal["classes"][cls]
        index = core.read(folder/"complete.json")
        assert index["identity"] == seal["identity"]
        cal = cell["seeds"]["0"]["4"]["calibration"]
        ids = cal + cell["test"]
        assert index["ids"] == ids and index["refs"] == [cell["seeds"][str(s)]["4"]["references"] for s in SEEDS]
        hist = {(s, a): [ev.PixelHistogram(0, 2.0001, b) for b in (65536,131072)] for s in SEEDS for a in arms}
        scores = defaultdict(list)
        for i, image in enumerate(ids):
            path = folder / (legacy.key(image)+".npz")
            assert core.sha(path) == index["hashes"][image]
            test = i >= len(cal)
            if test:
                gt = np.zeros((448,448), dtype=bool)
                row = rows[image]
                if row["label"]:
                    assert core.sha(DATA / row["mask"]) == row["mask_audit"]["sha256"]
                    with Image.open(DATA / row["mask"]) as mask:
                        gt = np.asarray(mask.convert("L").resize((448,448), Image.Resampling.NEAREST)) > 0
                _, n, _, weights = ev.components(gt)
            with np.load(path) as z:
                assert z["image"].item() == image
                whole, keep, wh = z["whole"], z["keep"], tuple(z["wh"])
                crops = z["crop"] if local else [None]*3
                for s in SEEDS:
                    for arm, mp in zip(arms, [core.render_whole(whole[s]), core.stitch(crops[s], wh, keep)]):
                        assert np.isfinite(mp).all() and mp.min() >= 0 and mp.max() <= 2.0001
                        scores[s, arm].append(core.top(mp))
                        if test:
                            for h in hist[s, arm]:
                                h.add(mp, gt, weights, n)
        y = np.array([bool(rows[im]["label"]) for im in cell["test"]])
        for s in SEEDS:
            for arm in arms:
                lo, hi = [h.result() for h in hist[s, arm]]
                delta = max(abs(lo[k]-hi[k]) for k in ("pixel_auroc","pixel_ap","aupro_030"))
                x = np.array(scores[s, arm])
                thr = float(np.quantile(x[:len(cal)],.95))
                preds = x[len(cal):] > thr
                fresh.append(dict(arm=arm, seed=s, **{"class":cls}, image_auroc=float(roc_auc_score(y,x[len(cal):])),
                                  pixel_auroc=lo["pixel_auroc"], pixel_ap=lo["pixel_ap"], aupro_030=lo["aupro_030"],
                                  recall=float(preds[y].mean()), fpr=float(preds[~y].mean()), threshold=thr, bin_max_delta=delta))
        print("EVALUATED", stage, cls, flush=True)
    assert len(fresh) == 72
    output = {arm: {m: [float(np.mean([r[m] for r in fresh if r["arm"]==arm and r["seed"]==s])) for s in SEEDS] for m in METRICS} for arm in arms}
    core.save(base/"results.json",dict(records=fresh,by_seed=output,seal_sha=core.sha(base/"seal.json"), evaluator_sha=core.sha(__file__),metric_sha=core.sha(metric_path),bin_review_count=sum(r["bin_max_delta"]>.001 for r in fresh)))
if __name__ == "__main__":
    evaluate("main")
