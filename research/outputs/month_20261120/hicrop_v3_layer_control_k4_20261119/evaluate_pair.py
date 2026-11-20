"""Frozen equal-weight and separate-output layer controls on paired distance grids."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from concurrent.futures import ProcessPoolExecutor
from importlib.util import module_from_spec, spec_from_file_location

import cv2
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

from produce import ROOT, DATA, core, legacy

PRIOR = ROOT.parent / "hifusion_backbone_k4_20261119/main"
CURRENT = ROOT / "main"
METRICS = ("image_auroc", "pixel_ap", "pixel_auroc", "aupro_030")

def read_cell(cls):
    cv2.setNumThreads(1)
    idx = []
    for base in (PRIOR, CURRENT):
        seal = core.read(base / "seal.json")
        path = base / cls / "complete.json"
        assert seal["classes"][cls] == core.sha(path)
        cell = core.read(path)
        assert cell["identity"] == seal["identity"]
        idx.append(cell)
    left, right = idx
    assert left["ids"] == right["ids"] and left["refs"] == right["refs"]
    assert left["identity"]["manifest"] == right["identity"]["manifest"] == core.sha(legacy.MF) == legacy.EXPECT
    full = legacy.BASE / "course_runtime/full_manifest.json"
    assert core.sha(full) == "044eccf099784b82fe9cdf29f4a8ca13dd59896eddffbdf0c81f9bfa58e2228c"
    rows = {r["image"]:r for r in core.read(full)["samples"]}
    spec = core.read(legacy.MF)["classes"][cls]
    names = spec["test"]
    assert left["ids"] == spec["seeds"]["0"]["4"]["calibration"] + names
    evpath = legacy.BASE / "course_runtime/crop6_evaluate.py"
    loader = spec_from_file_location("course_metrics", evpath)
    ev = module_from_spec(loader)
    loader.loader.exec_module(ev)
    hists = [[ev.PixelHistogram(0,2.0001,b) for b in (65536,131072)] for _ in range(3)]
    all_scores = []
    for name in names:
        grids = []
        for base, archive in zip((PRIOR, CURRENT), idx):
            path = base / cls / (legacy.key(name)+".npz")
            assert core.sha(path) == archive["hashes"][name]
            with np.load(path) as z:
                assert z["image"].item() == name
                grids.append((z["crop"], z["wh"], z["keep"]))
        assert np.array_equal(grids[0][1],grids[1][1]) and np.array_equal(grids[0][2],grids[1][2])
        gt = np.zeros((448,448),bool)
        if rows[name]["label"]:
            path = DATA/rows[name]["mask"]
            assert core.sha(path) == rows[name]["mask_audit"]["sha256"]
            with Image.open(path) as im:
                gt = np.asarray(im.convert("L").resize((448,448),Image.Resampling.NEAREST))>0
        _,n,_,weights = ev.components(gt)
        scores = []
        for s in range(3):
            maps = [core.stitch(c[s],tuple(wh),keep) for c,wh,keep in grids]
            blend = (maps[0]+maps[1])*.5
            assert np.isfinite(blend).all() and blend.min() >= 0 and blend.max() <= 2.0001
            for h in hists[s]:
                h.add(blend,gt,weights,n)
            scores.append([core.top(m) for m in [*maps,blend]])
        all_scores.append(scores)
    labels = [rows[i]["label"] for i in names]
    auc = [[float(roc_auc_score(labels,np.array(all_scores)[:,s,j])) for j in range(3)] for s in range(3)]
    result = []
    for s in range(3):
        lo,hi = [h.result() for h in hists[s]]
        result.append(dict(category=cls,seed=s, **{m:lo[m] for m in METRICS[1:]},image_auroc=auc[s][2],last_anchor_auc=auc[s][0],third_anchor_auc=auc[s][1],
                           max_bin_delta=max(abs(lo[m]-hi[m]) for m in METRICS[1:])))
    return result

if __name__ == "__main__":
    classes = sorted(core.read(legacy.MF)["classes"])
    assert len(classes)==12
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = sum(pool.map(read_cell,classes), [])
    core.save(ROOT/"pair_results.json",dict(cells=results,seals=[core.sha(base/"seal.json") for base in (PRIOR,CURRENT)],evaluator=core.sha(__file__)))
