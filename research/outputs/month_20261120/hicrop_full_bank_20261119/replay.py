"""Read sealed source-window distances. Score HiCrop with a raw top-one-percent image score."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "hifusion_union_area_20261119"))
from common import BINS, UPPER, key, mask, read, save, setup, sha


def evaluate(task):
    dataset, category = task
    manifest, rows, native, rgb, core, evaluator, fingerprints = setup(dataset)
    dest = ROOT / f"{dataset}_{category}.json"
    spec = manifest["classes"][category]
    index = read(native / category / "index.json")
    queries = spec["seeds"]["0"]["1"]["calibration"] + spec["test"]
    assert set(queries) <= set(index["query_images"])
    assert len(queries) == len(set(queries)) and len(queries) - len(spec["test"]) == 20
    expected = {}
    if dataset == "mvtec":
        audit = read(ROOT.parent / "mvtec_branch_only_20261119" / "cells" / f"{category}.json")
        expected = {name: digest for name, digest, _ in audit["grid_sha256_per_query"]}
        assert set(queries) == set(expected)
    shots, seeds = manifest["shots"], manifest["seeds"]
    arms = [(s,k) for s in seeds for k in shots]
    hists = {a: [evaluator.PixelHistogram(0., UPPER, bins) for bins in BINS] for a in arms} if dataset == "mvtec" else {}
    scores = {a: [] for a in arms}
    for i, name in enumerate(queries):
        path = native / category / key(name)
        if expected:
            assert sha(path) == expected[name]
        with np.load(path, allow_pickle=False) as z:
            assert z["image"].item() == name
            distances, wh, keep = z["H"], tuple(z["wh"].tolist()), z["keep"]
        if hists and i >= 20:
            gt = mask(rgb, rows[name])
            _, n, _, weights = evaluator.components(gt)
        for si, s in enumerate(seeds):
            for ki, k in enumerate(shots):
                h = core.stitch(distances[si,ki], wh, keep)
                assert np.isfinite(h).all() and h.min() >= 0 and h.max() < UPPER
                scores[s,k].append(core.top(h))
                if hists and i >= 20:
                    for hist in hists[s,k]:
                        hist.add(h, gt, weights, n)
    result = []
    y = np.array([rows[name]["label"] for name in spec["test"]], dtype=bool)
    for s,k in arms:
        assert spec["seeds"][str(s)][str(k)]["calibration"] == queries[:20]
        values = np.array(scores[s,k])
        pred = values[20:] > np.quantile(values[:20], .95)
        r = dict(seed=s,k=k,image_auroc=roc_auc_score(y,values[20:]),image_ap=average_precision_score(y,values[20:]),fpr=pred[~y].mean())
        if hists:
            lo,hi = [h.result() for h in hists[s,k]]
            for metric in ["pixel_auroc","pixel_ap","aupro_030"]:
                r[metric] = hi[metric]
            r["bin_max_delta"] = max(abs(lo[m]-hi[m]) for m in ["pixel_auroc","pixel_ap","aupro_030"])
        result.append(r)
    save(dest, dict(dataset=dataset,category=category,cells=result,inputs=fingerprints,code=sha(Path(__file__))))
    return dataset,category


if __name__ == "__main__":
    tasks=[(dataset,cat) for dataset in ["mvtec","visa"] for cat in setup(dataset)[0]["classes"]]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for done in pool.map(evaluate,tasks):
            print(*done,flush=True)
