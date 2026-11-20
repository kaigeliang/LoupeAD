"""Single pre-specified overlap blending control on sealed VisA K4 DINOv3 distances."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
SOURCE = BASE / "hifusion_backbone_k4_20261119"
sys.path.insert(0, str(SOURCE))
from produce import DATA, core, legacy

@lru_cache(maxsize=64)
def geometry(wh):
    boxes = core.canvas_boxes(*wh)
    raw = []
    total = np.zeros((448, 448), np.float32)
    for x0, y0, x1, y1 in boxes:
        y, x = np.ogrid[y0:y1, x0:x1]
        distances = [np.full((y1-y0, x1-x0), 448, dtype=np.float32)]
        if x0 > 0:
            distances.append(x - x0 + 0.5)
        if x1 < 448:
            distances.append(x1 - x - 0.5)
        if y0 > 0:
            distances.append(y - y0 + 0.5)
        if y1 < 448:
            distances.append(y1 - y - 0.5)
        weight = distances[0]
        for d in distances[1:]:
            weight = np.minimum(weight, d)
        area = np.s_[y0:y1, x0:x1]
        weight = weight.astype(np.float32)
        total[area] += weight
        raw.append((area, weight))
    assert total.min() > 0
    return [(a, w / total[a]) for a, w in raw]

def stitch(grids, wh, keep):
    out = np.zeros((448, 448), np.float32)
    for grid, (area, weight) in zip(grids, geometry(wh), strict=True):
        h, w = weight.shape
        out[area] += cv2.resize(grid.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) * weight
    out *= cv2.resize(keep.astype(np.uint8), (448,448), interpolation=cv2.INTER_NEAREST)
    return gaussian_filter(out, 4)

def run(cat):
    cv2.setNumThreads(1)
    grid = SOURCE / "main"
    seal = core.read(grid / "seal.json")
    old = core.read(BASE / "hicrop_encoder_k4_20261119/v3_cells.json")
    assert old["source_seal_sha256"] == core.sha(grid / "seal.json")
    assert seal["status"] == "SCORES_SEALED" and seal["identity"]["manifest"] == core.sha(legacy.MF) == legacy.EXPECT
    assert seal["identity"]["core"] == core.sha(Path(core.__file__))
    spec = core.read(legacy.MF)["classes"][cat]
    folder = grid / cat
    assert core.sha(folder / "complete.json") == seal["classes"][cat]
    idx = core.read(folder / "complete.json")
    assert idx["ids"] == spec["seeds"]["0"]["4"]["calibration"] + spec["test"] and idx["identity"] == seal["identity"]
    full = legacy.BASE / "course_runtime/full_manifest.json"
    assert core.sha(full) == "044eccf099784b82fe9cdf29f4a8ca13dd59896eddffbdf0c81f9bfa58e2228c"
    rows = {r["image"]: r for r in core.read(full)["samples"]}
    path = legacy.BASE / "course_runtime/crop6_evaluate.py"
    mod = spec_from_file_location("pixel_eval", path)
    ev = module_from_spec(mod)
    mod.loader.exec_module(ev)
    hists = [[ev.PixelHistogram(0., 2.0001, b) for b in (65536,131072)] for _ in range(3)]
    scores = []
    original_scores = []
    for name in spec["test"]:
        path = folder / (legacy.key(name) + ".npz")
        assert core.sha(path) == idx["hashes"][name]
        row = rows[name]
        gt = np.zeros((448,448), bool)
        if row["label"]:
            mask = DATA / row["mask"]
            assert core.sha(mask) == row["mask_audit"]["sha256"]
            with Image.open(mask) as img:
                gt = np.asarray(img.convert("L").resize((448,448), Image.Resampling.NEAREST)) > 0
        _, n, _, weights = ev.components(gt)
        with np.load(path) as z:
            assert z["image"].item() == name
            grids, wh, keep = z["crop"], tuple(z["wh"]), z["keep"]
        trial, anchor = [], []
        for s in range(3):
            heat = stitch(grids[s], wh, keep)
            assert np.isfinite(heat).all() and heat.min() >= 0 and heat.max() < 2.0001
            for hist in hists[s]:
                hist.add(heat, gt, weights, n)
            trial.append(core.top(heat))
            anchor.append(core.top(core.stitch(grids[s], wh, keep)))
        scores.append(trial)
        original_scores.append(anchor)
    labels = [rows[i]["label"] for i in spec["test"]]
    records = []
    for s in range(3):
        ref = next(r for r in old["cells"] if r["category"]==cat and r["seed"]==s)
        assert abs(roc_auc_score(labels,np.asarray(original_scores)[:,s])-ref["image_auroc"]) < 1e-12
        lo, hi = [hist.result() for hist in hists[s]]
        cand = {k:float(lo[k]) for k in ("pixel_ap","aupro_030","pixel_auroc")}
        cand["image_auroc"] = float(roc_auc_score(labels,np.asarray(scores)[:,s]))
        records.append(dict(seed=s, candidate=cand, baseline={k:ref[k] for k in cand},
                            ap_131072=float(hi["pixel_ap"]), baseline_ap_131072=ref["high_bins"]["pixel_ap"]))
    core.save(HERE / "cells" / (cat+".json"), records)
    return cat

if __name__ == "__main__":
    cats = sorted(core.read(legacy.MF)["classes"])
    assert len(cats) == 12
    with ProcessPoolExecutor(max_workers=4) as pool:
        for done in pool.map(run, cats):
            print(done, flush=True)
    cells = {c:core.read(HERE/"cells"/(c+".json")) for c in cats}
    assert all([r["seed"] for r in rows] == [0,1,2] for rows in cells.values())
    fields = ("pixel_ap","image_auroc","aupro_030","pixel_auroc")
    summary = {arm:{m:100*float(np.mean([r[arm][m] for rows in cells.values() for r in rows])) for m in fields} for arm in ("baseline","candidate")}
    core.save(HERE/"results.json",dict(summary=summary,cells=cells,source_sha=core.sha(Path(__file__)),seal_sha=core.sha(SOURCE/"main/seal.json")))
    print(summary)
