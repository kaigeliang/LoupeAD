"""Evaluate the unmodified whole-image SubspaceAD maps paired to each HiCrop draw."""
import argparse
import hashlib
import importlib.util
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

from evaluate import PIX, RUNTIME, aggregate, csv_out, f1_hist, truth
from score import HERE, SEEDS, core, manifest, open_global


def evaluate(job):
    ds, cat, k, seal = job
    meta = manifest(ds)[0][cat]
    names = meta["seeds"]["0"][str(k)]["calibration"] + meta["test"]
    receipt_path = HERE / "predictions" / ds / cat / f"k{k}" / "complete.json"
    assert core.sha(receipt_path) == seal
    receipt = core.read(receipt_path)
    assert receipt["query_ids"] == names
    rgb, labels = truth(ds)
    module = importlib.util.spec_from_file_location("pixel_evaluator", RUNTIME / "crop6_evaluate.py")
    ev = importlib.util.module_from_spec(module)
    module.loader.exec_module(ev)
    rows = []
    for s in SEEDS:
        refs = meta["seeds"][str(s)][str(k)]["references"]
        assert receipt["references"][s] == refs
        paths = open_global(ds, cat, k, s, names, refs)
        digest = hashlib.sha256()
        maps = np.empty((len(meta["test"]), 448, 448), np.float32)
        for i, path in enumerate(paths):
            digest.update(path.name.encode())
            digest.update(bytes.fromhex(core.sha(path)))
            if i >= 20:
                with np.load(path) as z:
                    maps[i - 20] = z["anomaly_map"]
        assert digest.hexdigest() == receipt["branches"][s]
        assert np.isfinite(maps).all() and maps.min() >= 0
        upper = float(maps.max()) * 1.0001 + 1e-8
        pair = [ev.PixelHistogram(0., upper, b) for b in (65536, 131072)]
        for i, n in enumerate(meta["test"]):
            positive, path, sha = labels[n]
            gt = np.zeros((448,448), bool)
            if positive:
                assert core.sha(rgb / path) == sha
                with Image.open(rgb / path) as im:
                    gt = np.asarray(im.convert("L").resize((448,448), Image.Resampling.NEAREST)) > 0
            _, count, _, weights = ev.components(gt)
            for h in pair:
                h.add(maps[i], gt, weights, count)
        pixel = [dict(h.result(), pixel_f1_max=f1_hist(h)) for h in pair]
        rows.append(dict(dataset=ds, category=cat, k=k, seed=s, method="whole_subspace",
                         **{m:pixel[0][m] for m in PIX},
                         bin_delta=max(abs(pixel[0][m]-pixel[1][m]) for m in PIX)))
    print("WHOLE_EVALUATED",ds,cat,k,flush=True)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=("visa", "mvtec"))
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    ds = a.dataset
    groups = ("1-4", "2-8") if ds == "visa" else ("1-2-4-8",)
    seals = {}
    for group in groups:
        seals.update(core.read(HERE / f"seal_{ds}_{group}.json"))
    jobs = [(ds, c, k, seals[f"predictions/{ds}/{c}/k{k}/complete.json"])
            for c in manifest(ds)[0] for k in (1,2,4,8)]
    assert len(jobs) == len(seals)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        rows = [r for group in pool.map(evaluate, jobs) for r in group]
    out = HERE / "metrics" / f"whole_{ds}"
    out.mkdir(parents=True, exist_ok=True)
    csv_out(out / "per_class_seed.csv", rows)
    draws = aggregate(rows, ("dataset","k","method","seed"), PIX)
    csv_out(out / "per_seed.csv", draws)
    csv_out(out / "summary.csv", aggregate(draws, ("dataset","k","method"), PIX))
    core.save(out / "verified.json", dict(cells=len(rows), source=core.sha(__file__),
              seals={g:core.sha(HERE / f"seal_{ds}_{g}.json") for g in groups},
              metrics=core.sha(RUNTIME / "crop6_evaluate.py"), summary=core.sha(out / "summary.csv"),
              max_bin_delta=max(r["bin_delta"] for r in rows)))
