"""Evaluate only a complete set of score receipts, with category-macro paired draws."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import importlib.util
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from score import HERE, BASE, CROSS, METHODS, SEEDS, core, manifest

RUNTIME = BASE / "hiad_course_20261117/course_runtime"
PIX = ("pixel_ap", "pixel_auroc", "aupro_030", "pixel_f1_max")
IMG = ("image_auroc", "image_ap", "image_f1_max", "matched_recall", "matched_fpr", "q95_recall", "q95_fpr")


def csv_out(path, rows):
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, rows[0].keys())
        out.writeheader()
        out.writerows(rows)


def truth(dataset):
    if dataset == "visa":
        path = RUNTIME / "full_manifest.json"
        assert core.sha(path) == "044eccf099784b82fe9cdf29f4a8ca13dd59896eddffbdf0c81f9bfa58e2228c"
        rows = {r["image"]:(r["label"], r.get("mask"), (r.get("mask_audit") or {}).get("sha256"))
                for r in core.read(path)["samples"]}
        return RUNTIME.parent / "data", rows
    p = CROSS / "mvtec/ground_truth.json"
    assert core.sha(p) == core.read(CROSS/"frozen_receipt.json")["ground_truth_sha256"]
    return CROSS / "mvtec/rgb", {n:(r["label"],r["mask"],r["mask_sha256"]) for n,r in core.read(p).items()}


def image_stats(y, arr):
    neg, pos = int((~y).sum()), int(y.sum())
    curves = []
    for v in arr[20:].T:
        fpr, tpr, _ = roc_curve(y, v, drop_intermediate=False)
        curves.append(dict(zip(np.rint(fpr*neg).astype(int), np.rint(tpr*pos).astype(int), strict=True)))
    common = set.intersection(*[set(c) for c in curves])
    fp = max(i for i in common if i <= int(.05*neg))
    result = []
    for j, v in enumerate(arr[20:].T):
        p, r, _ = precision_recall_curve(y, v)
        f1 = np.max(np.divide(2*p*r, p+r, out=np.zeros_like(p), where=p+r>0))
        threshold = float(np.quantile(arr[:20,j], .95))
        alarms = v > threshold
        tp = curves[j][fp]
        negatives = np.sort(v[~y])
        exact = float(np.mean((np.searchsorted(negatives,v[y],side="left")+
                               np.searchsorted(negatives,v[y],side="right"))/(2*neg)))
        auc = roc_auc_score(y, v)
        assert abs(exact - auc) < 1e-12
        assert int((v[~y] > negatives[neg-1-fp]).sum()) == fp
        assert int((v[y] > negatives[neg-1-fp]).sum()) == tp
        result.append(dict(image_auroc=float(auc),image_ap=float(average_precision_score(y,v)),
                           image_f1_max=float(f1),matched_recall=tp/pos,matched_fpr=fp/neg,
                           q95_recall=float(alarms[y].mean()),q95_fpr=float(alarms[~y].mean()),
                           fp=fp,tp=tp,neg=neg,pos=pos,q95=threshold))
    return result


def f1_hist(h):
    tp = np.cumsum(h.positive[::-1])
    fp = np.cumsum(h.negative[::-1])
    return float(np.max(2*tp / np.maximum(tp+fp+tp[-1],1)))


def eval_cell(task):
    dataset, cat, k, expected = task
    src = HERE / "predictions" / dataset / cat / f"k{k}"
    assert core.sha(src/"complete.json") == expected
    receipt = core.read(src/"complete.json")
    for filename, h in receipt["files"].items():
        assert core.sha(src/filename) == h
    meta = manifest(dataset)[0][cat]
    names = meta["seeds"]["0"][str(k)]["calibration"] + meta["test"]
    assert names == receipt["query_ids"]
    assert receipt["references"] == [meta["seeds"][str(s)][str(k)]["references"] for s in SEEDS]
    if dataset == "visa":
        old = core.read(BASE/"subspace_course_parallel_20261117/metrics/results.json")
        old = {x["seed"]:x for x in old["cells"] if x["class"] == cat and x["k"] == k}
        assert all(receipt["branches"][s] == old[s]["source_digest"] for s in SEEDS)
    rgb, labels = truth(dataset)
    y = np.array([labels[im][0] for im in meta["test"]], dtype=bool)
    if dataset == "visa":
        assert all(not labels[n][0] for n in names[:20])
    else:
        assert all(Path(n).parts[:3] == (cat,"train","good") and (rgb/n).is_file() for n in names[:20])
    with np.load(src/"scores.npz") as z:
        assert z["ids"].tolist() == names and tuple(z["fields"]) == METHODS
        scores = z["scores"]
    stats = [image_stats(y,scores[:,s]) for s in SEEDS]
    if dataset == "visa":
        gi = METHODS.index("whole_subspace")
        assert all(abs(stats[s][gi]["image_auroc"]-old[s]["image_auroc"]) < 1e-10 for s in SEEDS)
    evspec = importlib.util.spec_from_file_location("metrics", RUNTIME/"crop6_evaluate.py")
    ev = importlib.util.module_from_spec(evspec)
    evspec.loader.exec_module(ev)
    maps = np.load(src/"heat.npy", mmap_mode="r")[20:]
    assert maps.shape == (len(y),3,448,448)
    upper = float(maps.max()) * 1.00001 + 1e-9
    hist = [[ev.PixelHistogram(0.,upper,b) for b in (65536,131072)] for _ in SEEDS]
    for i, n in enumerate(meta["test"]):
        label, mask, msha = labels[n]
        gt = np.zeros((448,448), bool)
        if label:
            assert core.sha(rgb/mask) == msha
            with Image.open(rgb/mask) as im:
                gt = np.asarray(im.convert("L").resize((448,448),Image.Resampling.NEAREST)) > 0
        _, count, _, weight = ev.components(gt)
        for s, pair in enumerate(hist):
            for h in pair:
                h.add(maps[i,s],gt,weight,count)
    rows = []
    for s, pair in enumerate(hist):
        px = [dict(h.result(), pixel_f1_max=f1_hist(h)) for h in pair]
        delta = max(abs(px[0][m]-px[1][m]) for m in PIX)
        for j, method in enumerate(METHODS):
            row = dict(dataset=dataset,category=cat,k=k,seed=s,method=method,**stats[s][j])
            row.update({m:(px[0][m] if j == 0 else None) for m in PIX})
            row["pixel_bin_delta"] = delta if j == 0 else None
            rows.append(row)
    print("EVALUATED",dataset,cat,k,flush=True)
    return rows


def aggregate(rows, keys, columns):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    out = []
    for group, group_rows in sorted(groups.items()):
        rec = dict(zip(keys,group,strict=True))
        for field in columns:
            values = [r[field] for r in group_rows if r[field] is not None]
            rec[field] = float(np.mean(values)) if values else None
        out.append(rec)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["visa","mvtec"])
    parser.add_argument("--shots", type=int, nargs="+", default=[1,4])
    parser.add_argument("--workers", type=int, default=10)
    a = parser.parse_args()
    suffix = a.dataset + "_" + "-".join(map(str,a.shots))
    seal = core.read(HERE/f"seal_{suffix}.json")
    spec, _ = manifest(a.dataset)
    jobs = [(a.dataset,c,k,seal[f"predictions/{a.dataset}/{c}/k{k}/complete.json"])
            for c in spec for k in a.shots]
    assert len(seal) == len(jobs)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        raw = [r for group in pool.map(eval_cell,jobs) for r in group]
    out = HERE / "metrics" / suffix
    out.mkdir(parents=True,exist_ok=True)
    csv_out(out/"per_class_seed.csv",raw)
    columns = IMG+PIX
    draws = aggregate(raw,("dataset","k","method","seed"),columns)
    csv_out(out/"per_seed.csv",draws)
    summary = aggregate(draws,("dataset","k","method"),columns)
    for r in summary:
        group = [x for x in draws if (x["k"],x["method"]) == (r["k"],r["method"])]
        assert len(group) == 3
        r.update({m+"_sd":float(np.std([x[m] for x in group], ddof=1)) if r[m] is not None else None for m in columns})
    csv_out(out/"summary.csv",summary)
    core.save(out/"verified.json",dict(cells=len(jobs)*3, score_seal=core.sha(HERE/f"seal_{suffix}.json"),
                                      source=core.sha(__file__), metrics=core.sha(RUNTIME/"crop6_evaluate.py"),
                                      max_bin_delta=max(r["pixel_bin_delta"] or 0 for r in raw)))
