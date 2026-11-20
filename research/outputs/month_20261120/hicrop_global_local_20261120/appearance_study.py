"""Seal symmetric RGB correspondence before evaluating the fixed HiCrop localization head."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv

import cv2
import numpy as np
from PIL import Image

from appearance_layout import SIDE, describe, match, self_check
from evaluate import PIX, RUNTIME, aggregate, csv_out, f1_hist, truth
from local_branch import native
from public_evaluate import module
from score import HERE, SEEDS, core, manifest


ARMS = ("normal_fallback", "symmetric_appearance", "shifted_appearance")


def prepare(job):
    dataset, category, shots, folder = job
    cv2.setNumThreads(1)
    data, rgb, hashes, manifest_sha = native.dataset(dataset)
    spec = data[category]
    cells = [(k, s) for k in shots for s in SEEDS]
    routes_path = HERE / "metrics/fallback/routes.json"
    routes = core.read(routes_path)["draws"]
    refs = [spec["seeds"][str(s)][str(k)]["references"] for k, s in cells]
    chosen = [routes[f"{dataset}/{category}/{k}/{s}"] for k, s in cells]
    assert all(g == r["references"] for g, r in zip(refs, chosen, strict=True))
    names = spec["test"]
    ident = dict(dataset=dataset, category=category, cells=cells, refs=refs, full=[r["full"] for r in chosen],
                 manifest=manifest_sha, routes=core.sha(routes_path), implementation=core.sha(HERE/"appearance_layout.py"),
                 source=core.sha(__file__), protocol=core.sha(HERE/"appearance_layout.md"))
    path = folder / f"{dataset}_{category}.npz"
    active = sorted({n for g, row in zip(refs, chosen, strict=True) if not row["full"] for n in g})
    def descriptor(name):
        assert core.sha(rgb / name) == hashes[name]
        with Image.open(rgb / name) as im:
            return describe(im)
    normals = {n: descriptor(n) for n in active}
    field = np.zeros((len(names), len(cells), SIDE, SIDE), np.float16)
    confidence = np.zeros((len(names), len(active)), np.float32)
    for i, n in enumerate(names):
        if not active:
            break
        query = descriptor(n)
        matches = {}
        for j, ref in enumerate(active):
            matches[ref], confidence[i, j] = match(query, normals[ref])
        for j, (group, row) in enumerate(zip(refs, chosen, strict=True)):
            if not row["full"]:
                field[i, j] = np.minimum.reduce([matches[ref] for ref in group])
    assert np.isfinite(field).all() and field.min() >= 0 and field.max() <= 1
    np.savez_compressed(path, ids=names, evidence=field, confidence=confidence, normal_order=active)
    print("APPEARANCE_SEALED", dataset, category, flush=True)
    return dict(identity=ident, file=path.name, evidence=core.sha(path))


def evaluate(job):
    rec, out = job
    cv2.setNumThreads(1)
    ix = rec["identity"]
    ds, cat = ix["dataset"], ix["category"]
    path = out / rec["file"]
    assert core.sha(path) == rec["evidence"]
    with np.load(path) as z:
        ids, evidence = z["ids"].tolist(), z["evidence"]
    assert ids == manifest(ds)[0][cat]["test"]
    with (HERE/"metrics/fallback/per_class_seed.csv").open() as f:
        baseline = {(int(r["k"]),int(r["seed"])):r for r in csv.DictReader(f)
                    if (r["dataset"],r["category"],r["method"])==(ds,cat,"normal_fallback")}
    rgb, labels = truth(ds)
    evaluator = module("pixel_eval", RUNTIME / "crop6_evaluate.py")
    indices = {}
    for j, (k,s) in enumerate(ix["cells"]):
        indices.setdefault(k, []).append((j,s))
    rows = []
    for k, subset in indices.items():
        fixed = HERE / "boundaries" / ds / cat / f"k{k}"
        assert core.sha(fixed/"heat.npy") == core.read(fixed/"complete.json")["heat"]
        standard = np.load(fixed/"heat.npy", mmap_mode="r")[:, :, 2]
        full = None
        if any(ix["full"][j] for j, s in subset):
            dense = HERE / "support_maps" / ds / cat / f"k{k}"
            assert core.sha(dense/"heat.npy") == core.read(dense/"complete.json")["files"]["heat.npy"]
            full = np.load(dense/"heat.npy", mmap_mode="r")[:, :, 0]
        upper = float(standard.max())
        if full is not None:
            upper = max(upper, float(full.max()))
        hist = {(s, m): [evaluator.PixelHistogram(0., 2.0001*upper+1e-8, n) for n in (65536, 131072)]
                for j, s in subset for m in ARMS}
        for i, n in enumerate(ids):
            gt = np.zeros((448, 448), bool)
            if labels[n][0]:
                _, p, digest = labels[n]
                assert core.sha(rgb/p) == digest
                with Image.open(rgb/p) as im:
                    gt = np.asarray(im.convert("L").resize((448,448), Image.Resampling.NEAREST)) > 0
            _, count, _, weights = evaluator.components(gt)
            for j, s in subset:
                base = full[i, s] if ix["full"][j] else standard[i, s]
                a = cv2.resize(evidence[i,j].astype(np.float32), (448,448), interpolation=cv2.INTER_LINEAR)
                delta = a * np.float32(np.quantile(base, .95))
                for arm, field in zip(ARMS, (base, base+delta, base+np.roll(delta,(224,224),axis=(0,1))), strict=True):
                    for h in hist[s,arm]:
                        h.add(field, gt, weights, count)
        for (s, arm), pair in hist.items():
            low, high = [dict(h.result(), pixel_f1_max=f1_hist(h)) for h in pair]
            if arm == ARMS[0]:
                assert max(abs(float(baseline[k,s][m])-low[m]) for m in PIX) < .001
            rows.append(dict(dataset=ds, category=cat, k=k, seed=s, method=arm,
                             **{m:low[m] for m in PIX}, bin_delta=max(abs(low[m]-high[m]) for m in PIX)))
    print("APPEARANCE_EVALUATED", ds, cat, flush=True)
    return rows


def main(shots, workers):
    self_check()
    out = HERE / "metrics" / ("appearance_" + "-".join(map(str, shots)))
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(ds,c,shots,out) for ds in ("visa","mvtec") for c in sorted(manifest(ds)[0])]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(prepare, jobs))
        core.save(out/"seal.json", dict(records=records))
        rows = [r for group in pool.map(evaluate, [(v,out) for v in records]) for r in group]
    seed_rows = aggregate(rows, ("dataset","k","method","seed"), PIX)
    means = aggregate(seed_rows, ("dataset","k","method"), PIX)
    for name, table in (("per_class_seed",rows),("per_seed",seed_rows),("summary",means)):
        csv_out(out/(name+".csv"), table)
    by = {(r["dataset"],r["k"],r["method"]):r for r in means}
    tolerances = aggregate(rows, ("dataset","k","method"), ("bin_delta",))
    err = {(r["dataset"],r["k"],r["method"]):r["bin_delta"] for r in tolerances}
    go = True
    for ds,k in {(r["dataset"],r["k"]) for r in means}:
        base, new, wrong = [by[ds,k,m] for m in ARMS]
        eps = err[ds,k,ARMS[0]] + err[ds,k,ARMS[1]]
        go &= all(new[m] > max(base[m],wrong[m]) for m in ("pixel_ap","aupro_030"))
        go &= all(new[m]+eps >= base[m] for m in ("pixel_auroc","pixel_f1_max"))
    core.save(out/"verified.json",dict(cells=len(rows)//3, advance=bool(go), seal=core.sha(out/"seal.json"),
              summary=core.sha(out/"summary.csv"), max_bin_delta=max(r["bin_delta"] for r in rows)))
    print("APPEARANCE_RESULT", shots, bool(go), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shots", type=int, nargs="+", default=[1,4])
    parser.add_argument("--workers", type=int, default=10)
    options = parser.parse_args()
    main(options.shots, options.workers)
