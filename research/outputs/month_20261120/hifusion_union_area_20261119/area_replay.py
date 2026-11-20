"""Region-equal coverage on cached maps at fixed empirical pixel FPR."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np

from common import *


WORLD = None
ARMS = ("Whole", "HiCrop", "HiFusion")
CUTS = (.005, .01, .05)
N = BINS[1]
AREA = ("tiny_le_0.1pct", "small_0.1_to_0.5pct", "medium_0.5_to_2pct", "large_gt_2pct")
LIMITS = np.array([200, 1003, 4014])


def init(mode, out):
    global WORLD
    WORLD = (*setup(mode), mode, Path(out))


def operating(negative, coverage, target):
    nf = negative[::-1]
    fp = np.cumsum(nf)
    want = target * fp[-1]
    i = int(np.searchsorted(fp, want, side="left"))
    lower = int(fp[i - 1]) if i else 0
    nbin = int(nf[i])
    fraction = (want - lower) / nbin
    assert 0. <= fraction <= 1. and abs((lower + fraction * nbin) / fp[-1] - target) < 1e-12
    forward_bin = len(negative) - i - 1
    accepted = coverage[:, forward_bin + 1:].sum(axis=1) + fraction * coverage[:, forward_bin]
    return accepted, {
        "accepted_fraction_in_boundary_bin": fraction, "threshold_bin": forward_bin,
        "threshold_score_bracket": [forward_bin * UPPER / len(negative), (forward_bin + 1) * UPPER / len(negative)],
        "fpr_bracket": [lower / fp[-1], int(fp[i]) / fp[-1]], "negative_pixels": int(fp[-1]),
    }


def run_class(cls):
    m, rows, source, rgb, core, ev, hashes, mode, dest = WORLD
    out = dest / (cls + ".json")
    if out.exists():
        return
    v = m["classes"][cls]
    ids = v["test"]
    calib = v["seeds"]["0"]["4"]["calibration"]
    assert len(calib) == 20 and len(ids) == len(set(ids))
    idx_name = "complete.json" if mode == "visa840" else "index.json"
    idx = read(source / cls / idx_name)
    recorded = idx.get("ids", idx.get("query_images"))
    if mode == "visa":
        # Legacy grids also contain 52 historical normals; replay only the frozen test suffix.
        assert len(recorded) == len(set(recorded)) and recorded[:20] == calib and recorded[-len(ids):] == ids
        assert all(not rows[x]["label"] for x in recorded[20:-len(ids)])
    else:
        assert recorded == calib + ids
    if mode != "visa840":
        expected_refs = {ref for seed in m["seeds"] for k in m["shots"]
                         for ref in v["seeds"][str(seed)][str(k)]["references"]}
        assert set(idx["refs"]) == expected_refs and idx["manifest_sha256"] == hashes["manifest"]
    shots = (1, 2, 4, 8) if mode == "visa" else (4,)
    arms = ("Whole840",) if mode == "visa840" else ARMS
    shape = (len(shots), len(SEEDS), len(arms))
    neg = np.zeros((*shape, N), dtype=np.int64)
    region = np.zeros((*shape, len(AREA), N), dtype=np.float64)
    ncomp = np.zeros(len(AREA), dtype=np.int64)
    nimages = np.zeros(len(AREA), dtype=np.int64)
    expected_negative = 0
    image_counts = []
    files = []
    for name in ids:
        p = source / cls / key(name)
        gt = mask(rgb, rows[name])
        cc, n, areas, weights = ev.components(gt)
        group = np.searchsorted(LIMITS, areas[1:], side="left")
        counts = np.bincount(group, minlength=len(AREA))
        ncomp += counts
        nimages += counts > 0
        assert counts.sum() == n
        expected_negative += gt.size - gt.sum()
        if n:
            image_counts.append({"sample": name, "areas_px": areas[1:].tolist(), "components_by_area_bin": counts.tolist()})
        labels = cc[gt] - 1
        sels = [(group[labels] == b, []) for b in range(len(AREA))]
        sels = [(bb, weights[bb]) for bb, _ in sels]

        def add(data, si, ki, ai):
            mp = np.asarray(data)
            assert mp.shape == gt.shape and np.isfinite(mp).all() and 0. <= mp.min() <= mp.max() < UPPER
            ordered = (mp.astype(np.float64) * (N / UPPER)).astype(np.int32)
            neg[ki, si, ai] += np.bincount(ordered[~gt], minlength=N)
            if n:
                pos = ordered[gt]
                for b, (select, ww) in enumerate(sels):
                    if len(ww):
                        region[ki, si, ai, b] += np.bincount(pos[select], weights=ww, minlength=N)

        files.append((name, sha(p)))
        with np.load(p, allow_pickle=False) as z:
            assert z["image"].item() == name
            if mode == "visa840":
                for si, s in enumerate(SEEDS):
                    add(z[f"s{s}_r840"], si, 0, 0)
            else:
                w, h = z["W"], z["H"]
                assert w.shape[:2] == h.shape[:2] == (3, len(m["shots"]))
                wh, keep = tuple(z["wh"].tolist()), z["keep"]
                for ki, k in enumerate(shots):
                    i = m["shots"].index(k)
                    for si, s in enumerate(SEEDS):
                        whole = core.render_whole(w[si, i])
                        hi = core.stitch(h[si, i], wh, keep)
                        add(whole, si, ki, 0)
                        add(hi, si, ki, 1)
                        add(.5 * whole + .5 * hi, si, ki, 2)
    assert np.all(neg.sum(axis=-1) == expected_negative)
    np.testing.assert_allclose(region.sum(axis=-1), np.broadcast_to(ncomp, (*shape, len(AREA))), rtol=1e-9, atol=1e-9)
    result = []
    for ki, k in enumerate(shots):
        for si, s in enumerate(SEEDS):
            for ai, arm in enumerate(arms):
                nh, rh = neg[ki, si, ai], region[ki, si, ai]
                nl, rl = nh.reshape(-1, 2).sum(axis=-1), rh.reshape(len(AREA), -1, 2).sum(axis=-1)
                for fpr in CUTS:
                    high, gates = operating(nh, rh, fpr)
                    low, _ = operating(nl, rl, fpr)
                    for b, area in enumerate(AREA):
                        count = int(ncomp[b])
                        cov = float(high[b] / count) if count else None
                        low_cov = float(low[b] / count) if count else None
                        result.append({"class": cls, "k": k, "seed": s, "arm": arm, "fpr": fpr, "area_bin": area,
                                       "coverage": cov, "coverage_65536": low_cov,
                                       "components": count, "images": int(nimages[b]), **gates})
    save(out, {"class": cls, "cells": result, "image_component_inventory": image_counts,
               "input_files": files, "source_hashes": hashes, "class_index_sha256": sha(source / cls / idx_name)})
    print("AREA_CLASS_COMPLETE", mode, cls, "components", ncomp.tolist(), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=("visa", "mvtec", "visa840"))
    a.add_argument("out", type=Path)
    a.add_argument("--workers", type=int, default=3)
    a.add_argument("--smoke", action="store_true")
    opts = a.parse_args()
    opts.out.mkdir(parents=True, exist_ok=True)
    init(opts.mode, opts.out)
    classes = list(WORLD[0]["classes"])
    if opts.smoke:
        classes = classes[:1]
    started = time.perf_counter()
    if opts.smoke:
        run_class(classes[0])
    else:
        with ProcessPoolExecutor(opts.workers, initializer=init, initargs=(opts.mode, opts.out)) as p:
            list(p.map(run_class, classes))
    save(opts.out / "production_receipt.json",
         {"status": "SMOKE_COMPLETE" if opts.smoke else "REPLAY_COMPLETE", "mode": opts.mode, "source_hashes": WORLD[-3],
          "pipeline_sha256": sha(Path(__file__)), "protocol": frozen_sources(), "wall_seconds": time.perf_counter()-started,
          "class_files": [x + ".json" for x in classes], "new_encoder_forwards": 0})
