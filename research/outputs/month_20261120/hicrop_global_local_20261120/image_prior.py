"""Evaluate a whole-image anomaly prior on a frozen HiCrop localization field."""
import argparse
import csv
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image

from evaluate import PIX, RUNTIME, aggregate, csv_out, f1_hist, truth
from public_evaluate import FUSE_SHA, module
from score import HERE, core


METHODS = ("visual_map", "matched_image_prior", "shuffled_image_prior")


def seal(root, dataset, shots, out):
    manifest = core.read(root / "manifest.json")
    base_seal = core.read(root / "metrics/seal.json")
    classes = base_seal["classes"] if dataset == "visa" else base_seal
    fuse = HERE / "public/author/fuse.py"
    assert core.sha(fuse) == FUSE_SHA
    author = module("verdict_fusion", fuse)
    entries = {}
    for category, meta in manifest["classes"].items():
        source = root / "predictions" / category
        assert classes[category] == core.sha(source / "complete.json")
        cells = meta["cells"]
        original = core.read(source / "complete.json")
        assert cells == original["cells"]
        ids = meta["test"]
        columns = []
        weights = []
        for j, cell in enumerate(cells):
            if cell["k"] not in shots:
                continue
            name = f"{category}_k{cell['k']}_s{cell['seed']}"
            decision = root / "decisions" / (name + ".npz")
            assert core.sha(decision) == cell["decisions"]
            with np.load(decision) as data:
                assert data["ids"].tolist() == ids
                z = (data["z_free"].astype(np.float64) + data["z_ref"]) * .5
            matched = author.gate_score(1., z, .5)
            key = hashlib.sha256(f"20261120/{dataset}/{name}".encode()).digest()
            rng = np.random.default_rng(int.from_bytes(key[:8], "little"))
            order = np.arange(len(ids))
            for pos in range(len(ids) - 1, 0, -1):
                alt = rng.integers(pos)
                order[pos], order[alt] = order[alt], order[pos]
            assert np.all(order != np.arange(len(ids))) and np.isfinite(matched).all()
            columns.append(j)
            weights.append(np.stack((np.ones_like(matched), matched, matched[order]), axis=1))
        target = out / (category + ".npz")
        np.savez(target, ids=ids, columns=columns, weights=np.stack(weights, axis=1))
        entries[category] = dict(source=classes[category], weights=core.sha(target))
    core.save(out / "seal.json", dict(source=core.sha(__file__), manifest=core.sha(root / "manifest.json"),
              protocol=core.sha(HERE / "image_prior_protocol.md"), fusion=FUSE_SHA, entries=entries))


def evaluate(category, root, dataset, out):
    entry = core.read(out / "seal.json")["entries"][category]
    source = root / "predictions" / category
    assert core.sha(source / "complete.json") == entry["source"]
    original = core.read(source / "complete.json")
    assert core.sha(source / "heat.npy") == original["files"]["heat.npy"]
    heat = np.load(source / "heat.npy", mmap_mode="r")
    assert core.sha(out / (category + ".npz")) == entry["weights"]
    with np.load(out / (category + ".npz")) as data:
        ids, columns, weights = data["ids"].tolist(), data["columns"].tolist(), data["weights"]
    assert weights.shape == (len(ids), len(columns), len(METHODS))
    head = original["methods"].index("hicrop") if dataset == "visa" else 2
    px = module("histogram", RUNTIME / "crop6_evaluate.py")
    rgb, labels = truth(dataset)
    hist = {}
    for t, j in enumerate(columns):
        upper = original["upper"][j][head] * 1.0001 + 1e-8
        for a in range(len(METHODS)):
            hist[t, a] = [px.PixelHistogram(0., upper, size) for size in (65536, 131072)]
    for i, name in enumerate(ids):
        gt = np.zeros((448, 448), dtype=bool)
        if labels[name][0]:
            _, path, expected = labels[name]
            assert core.sha(rgb / path) == expected
            with Image.open(rgb / path) as im:
                gt = np.asarray(im.convert("L").resize((448, 448), Image.Resampling.NEAREST)) > 0
        _, nregions, _, region_weight = px.components(gt)
        for t, j in enumerate(columns):
            field = heat[i, j, head]
            for a in range(len(METHODS)):
                calibrated = field * np.float32(weights[i, t, a])
                for h in hist[t, a]:
                    h.add(calibrated, gt, region_weight, nregions)
    with (root / "metrics/per_class_seed.csv").open() as stream:
        visual = {(int(r["k"]), int(r["seed"])): r for r in csv.DictReader(stream)
                  if r["category"] == category and r["method"] == "hicrop"}
    rows = []
    for t, j in enumerate(columns):
        cell = original["cells"][j]
        for a, method in enumerate(METHODS):
            coarse, fine = [dict(h.result(), pixel_f1_max=f1_hist(h)) for h in hist[t, a]]
            if method == "visual_map":
                prior = visual[cell["k"], cell["seed"]]
                assert max(abs(float(prior[m]) - coarse[m]) for m in PIX) < 1e-9
            rows.append(dict(dataset=dataset, category=category, k=cell["k"], seed=cell["seed"],
                             method=method, **{m:coarse[m] for m in PIX},
                             bin_delta=max(abs(fine[m] - coarse[m]) for m in PIX)))
    print("IMAGE_PRIOR_EVALUATED", category, flush=True)
    return rows


def run(dataset, shots, workers):
    root = HERE / ("public" if dataset == "visa" else "public_mvtec")
    out = root / ("image_prior_" + "-".join(map(str, shots)))
    out.mkdir(exist_ok=True)
    seal(root, dataset, shots, out)
    categories = sorted(core.read(out / "seal.json")["entries"])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for group in pool.map(partial(evaluate, root=root, dataset=dataset, out=out), categories) for r in group]
    seeds = aggregate(rows, ("dataset", "k", "method", "seed"), PIX)
    means = aggregate(seeds, ("dataset", "k", "method"), PIX)
    csv_out(out / "per_class_seed.csv", rows)
    csv_out(out / "per_seed.csv", seeds)
    csv_out(out / "summary.csv", means)
    metric = {(r["k"], r["method"]):r for r in means}
    go = all(metric[k, METHODS[1]][m] > max(metric[k, METHODS[0]][m], metric[k, METHODS[2]][m])
             for k in shots for m in ("pixel_ap", "aupro_030")) and all(
             metric[k, METHODS[1]][m] >= metric[k, METHODS[0]][m]
             for k in shots for m in ("pixel_auroc", "pixel_f1_max"))
    assert len(rows) == len(categories)*len(shots)*3*len(METHODS)
    core.save(out / "verified.json", dict(cells=len(rows)//len(METHODS), shots=shots, advance=go,
              seal=core.sha(out / "seal.json"), summary=core.sha(out / "summary.csv"),
              max_bin_delta=max(r["bin_delta"] for r in rows)))
    print("IMAGE_PRIOR_RESULT", dataset, shots, go, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=("visa","mvtec"))
    p.add_argument("--shots", type=int, nargs="+", required=True, choices=(1, 2, 4))
    p.add_argument("--workers", type=int, default=7)
    a = p.parse_args()
    run(a.dataset, sorted(set(a.shots)), a.workers)
