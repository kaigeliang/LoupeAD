"""Evaluate sealed DINOv3 native grids and pair them with the archived DINOv2 cells."""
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


def comparison(records):
    classes = sorted({r["class"] for r in records})
    arms = sorted({r["arm"] for r in records})
    assert len(classes) == 12
    cells = {(r["arm"], r["class"], r["seed"]): r for r in records}
    assert len(cells) == len(records) == len(arms) * 36
    summaries = defaultdict(dict)
    contrasts = defaultdict(dict)
    effects = {
        "backbone_change_hifusion": {"v3_hi":1, "v2_hi":-1},
        "backbone_change_whole": {"v3_whole":1, "v2_whole":-1},
        "fusion_gain_v3": {"v3_hi":1, "v3_whole":-1},
        "fusion_gain_v2": {"v2_hi":1, "v2_whole":-1},
        "interaction": {"v3_hi":1, "v3_whole":-1, "v2_hi":-1, "v2_whole":1},
        "v2_hi_vs_large": {"v2_hi":1, "v2_large":-1},
    }
    if "v3_large" in arms:
        effects["v3_hi_vs_large"] = {"v3_hi":1, "v3_large":-1}
    draws = np.random.default_rng(20261119).integers(0, 12, (10000, 12))
    for metric in METRICS:
        for arm in arms:
            vals = [statistics.mean(cells[arm, c, seed][metric] for c in classes) for seed in SEEDS]
            summaries[arm][metric] = dict(mean=statistics.mean(vals), seed_sd=statistics.stdev(vals), seeds=vals)
        for name, terms in effects.items():
            diffs = np.array([statistics.mean(sum(w * cells[a, c, s][metric] for a, w in terms.items()) for s in SEEDS) for c in classes])
            contrasts[name][metric] = dict(mean=float(diffs.mean()), class_ci95=np.quantile(diffs[draws].mean(1), [.025,.975]).tolist(), per_class=dict(zip(classes,diffs.tolist())))
    return summaries, contrasts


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
    arms = ["v3_whole","v3_hi"] if local else ["v3_large"]
    fresh = []
    latencies = defaultdict(list)
    for cls, cell in manifest.items():
        folder = base / cls
        assert core.sha(folder/"complete.json") == seal["classes"][cls]
        index = core.read(folder/"complete.json")
        assert index["identity"] == seal["identity"]
        cal = cell["seeds"]["0"]["4"]["calibration"]
        ids = cal + cell["test"]
        assert index["ids"] == ids and index["refs"] == [cell["seeds"][str(s)]["4"]["references"] for s in SEEDS]
        times = core.read(folder/"smoke.json")["timings_seconds"]
        for arm, key in zip(arms, ("whole", "hi")):
            assert len(times[key]) == 20
            latencies[arm].extend(times[key])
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
                    for arm, mp in zip(arms, maps(whole[s], crops[s], keep, wh)):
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
    old = ROOT / "v2_cells.json"
    big = OLD / "results.json"
    assert core.sha(old) == "0042c4dd0178a203a5d7b1610381ac361ab757369292c06a344a0b1d49de1858"
    assert core.sha(big) == "212dce12ea08a1d8cacb961e52cab2a0511657e27b38aff5f1ac0bc506c7550f"
    assert core.read(old)["manifest_sha256"] == core.read(big)["manifest_sha256"] == legacy.EXPECT
    records = list(fresh)
    for r in core.read(old)["records"]:
        names = {"q0r0":"v2_whole", "original_hi_full":"v2_hi"}
        if r["arm"] in names:
            records.append(dict(r, arm=names[r["arm"]]))
    records += [dict(r,arm="v2_large") for r in core.read(big)["records"] if r["side"] == 1008]
    if not local:
        prior = core.read(ROOT/"main/results.json")
        records += prior["fresh_records"]
        latencies.update(prior["normal_latency_seconds"])
    means, paired = comparison(records)
    core.save(base/"results.json", dict(status="EVALUATED", evaluator=core.sha(__file__), metric_code=core.sha(metric_path),
                                        seal_sha=core.sha(base/"seal.json"), fresh_records=fresh, summary=means, paired=paired,
                                        bin_review_count=sum(r["bin_max_delta"]>.001 for r in records),
                                        normal_latency_seconds=latencies, v2_inputs=[core.sha(old),core.sha(big)]))
    print("RESULTS_WRITTEN", stage, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["main", "large"])
    evaluate(parser.parse_args().stage)
