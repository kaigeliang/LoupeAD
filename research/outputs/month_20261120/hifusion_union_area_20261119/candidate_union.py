"""CPU replay of the union of two unchanged banks, per raw query token."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np
from sklearn.metrics import roc_auc_score

from common import *


SHOTS = (1, 2, 4, 8)
ARMS = ("matched", "union")
WORLD = None
BASE = KLI / "query_reference_factorial_20261118"


def init(out):
    global WORLD
    WORLD = (*setup("visa"), Path(out))


def run_cell(job):
    k, cls = job
    m, rows, source, rgb, core, ev, hashes, dest = WORLD
    clsout = dest / f"k{k}_{cls}.json"
    if clsout.exists():
        return
    ki = m["shots"].index(k)
    v = m["classes"][cls]
    lookup = BASE / f"k{k}"
    rseal = read(lookup / "complete.json")
    assert rseal["status"] == "SCORES_COMPLETE" and rseal["manifest_sha256"] == VISA_SHA and rseal["k"] == k
    index = lookup / cls / "index.json"
    meta = read(index)
    cal = v["seeds"]["0"][str(k)]["calibration"]
    ids = v["test"]
    assert len(cal) == 20 and meta["ids"] == cal + ids
    assert meta["references"] == {str(s): v["seeds"][str(s)][str(k)]["references"] for s in SEEDS}
    assert all(v["seeds"][str(s)][str(k)]["calibration"] == cal for s in SEEDS)
    assert not set(cal + ids).intersection(r for ref in meta["references"].values() for r in ref)
    y = np.array([bool(rows[x]["label"]) for x in ids])
    hs = {(s, a): [ev.PixelHistogram(0., UPPER, b) for b in BINS] for s in SEEDS for a in ARMS}
    scores = {(s, a): [] for s in SEEDS for a in ARMS}
    # [seed, query source, winning Whole, winning Lo, exact tie, close]
    counts = np.zeros((3, 2, 4), dtype=np.int64)
    raw_files = []
    for name in ids:
        original = source / cls / key(name)
        cross = lookup / cls / key(name)
        gt = mask(rgb, rows[name])
        _, n, _, weights = ev.components(gt)
        with np.load(original, allow_pickle=False) as p, np.load(cross, allow_pickle=False) as q:
            og = sha(original)
            assert p["image"].item() == q["image"].item() == name and q["original_grid_sha256"].item() == og
            raw_files.append((name, og, sha(cross)))
            keep, wh = p["keep"].astype(bool), tuple(p["wh"].tolist())
            whole_w, whole_l, crop_w, crop_l = p["W"][:, ki], q["u01"], q["u10"], q["u11"]
            assert whole_w.shape == whole_l.shape == (3, 32, 32)
            assert crop_w.shape == crop_l.shape == (3, 4, 32, 32)
            assert not whole_w[:, ~keep].any() and not whole_l[:, ~keep].any()
            for si, s in enumerate(SEEDS):
                for vi, (a, b) in enumerate(((whole_w[si, keep], whole_l[si, keep]), (crop_w[si], crop_l[si]))):
                    assert np.isfinite(a).all() and np.isfinite(b).all()
                    counts[si, vi] += [(a < b).sum(), (a > b).sum(), (a == b).sum(),
                                       (abs(a-b) <= 2e-5).sum()]
                matched = .5 * core.render_whole(whole_w[si]) + .5 * core.stitch(crop_l[si], wh, keep)
                union = .5 * core.render_whole(np.minimum(whole_w[si], whole_l[si])) + .5 * core.stitch(
                    np.minimum(crop_w[si], crop_l[si]), wh, keep)
                assert float(np.max(union - matched)) < 2e-6
                for arm, mp in zip(ARMS, (matched, union)):
                    scores[s, arm].append(core.top(mp))
                    for h in hs[s, arm]:
                        h.add(mp, gt, weights, n)
    result = []
    for si, s in enumerate(SEEDS):
        src = dict(zip(("whole_queries", "lo_queries"),
                       [dict(zip(("whole_only", "lo_only", "equal", "within_2e_5"), map(int, qq))) for qq in counts[si]]))
        for arm in ARMS:
            low, high = (h.result() for h in hs[s, arm])
            result.append({"class": cls, "k": k, "seed": s, "arm": arm, "image_auroc": roc_auc_score(y, scores[s, arm]),
                           "pixel_ap": low["pixel_ap"], "pixel_ap_131072": high["pixel_ap"],
                           "pixel_ap_bin_delta": abs(low["pixel_ap"] - high["pixel_ap"]),
                           "source_counts_in_union": src})
    save(clsout, {"class": cls, "k": k, "cells": result, "input_files": raw_files, "source_hashes": hashes,
                  "factorial_seal_sha256": sha(lookup / "complete.json"), "index_sha256": sha(index)})
    print("UNION_CLASS_COMPLETE", k, cls, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    init(a.out)
    started = time.perf_counter()
    jobs = [(4, "candle")] if a.smoke else [(k, c) for k in SHOTS for c in WORLD[0]["classes"]]
    if a.smoke:
        run_cell(jobs[0])
    else:
        with ProcessPoolExecutor(a.workers, initializer=init, initargs=(a.out,)) as p:
            list(p.map(run_cell, jobs))
    save(a.out / "production_receipt.json",
         {"status": "SMOKE_COMPLETE" if a.smoke else "REPLAY_COMPLETE", "source_hashes": WORLD[-2],
          "pipeline_sha256": sha(Path(__file__)), "protocol": frozen_sources(), "wall_seconds": time.perf_counter()-started,
          "class_k_files": [f"k{k}_{cls}.json" for k, cls in jobs], "new_encoder_forwards": 0})
