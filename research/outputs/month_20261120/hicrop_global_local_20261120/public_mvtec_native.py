"""Run the original VerdictAD evaluator on the sealed MVTec public-reference predictions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

from evaluate import aggregate, csv_out, truth
from public_mvtec_score import ARMS, MAP, ROOT
from public_native import AUTHOR, FIELDS, FUSE_SHA, SOURCE_HASH, SUB, SUB_HASH
from score import HERE, core


OUT = ROOT / "native_metrics"


def evaluate_category(category):
    cv2.setNumThreads(1)
    sys.path[:0] = [str(AUTHOR), *[str(SUB / n) for n in ("extra_deps", "deps", "code/src")]]
    pred = ROOT / "predictions" / category
    pred_hash = core.read(ROOT / "metrics/seal.json")[category]
    assert pred_hash == core.sha(pred / "complete.json")
    rec = core.read(pred / "complete.json")
    assert all(core.sha(pred / n) == h for n, h in rec["files"].items())
    with np.load(pred / "scores.npz") as z:
        ids, methods, scores = z["ids"].tolist(), z["methods"].tolist(), z["scores"]
    spec = core.read(ROOT / "manifest.json")["classes"][category]
    assert ids == spec["test"] and rec["cells"] == spec["cells"] and methods == list(ARMS)
    heat = np.load(pred / "heat.npy", mmap_mode="r")
    rgb, labels = truth("mvtec")
    y = np.asarray([labels[n][0] for n in ids], np.uint8)
    gt = np.zeros((len(ids), 672, 672), np.uint8)
    for i in np.flatnonzero(y):
        _, path, checksum = labels[ids[i]]
        assert core.sha(rgb / path) == checksum
        with Image.open(rgb / path) as image:
            gt[i] = np.asarray(image.convert("L").resize((672, 672), Image.Resampling.NEAREST)) > 0

    cells = OUT / "cells"
    cells.mkdir(parents=True, exist_ok=True)
    rows = []
    for j, cell in enumerate(rec["cells"]):
        key = f"{category}_k{cell['k']}_s{cell['seed']}"
        receipt = cells / (key + ".json")
        identity = dict(source=core.sha(__file__), prediction=pred_hash, decisions=cell["decisions"],
                        evaluator=SOURCE_HASH, aupro=SUB_HASH, protocol=core.sha(HERE / "public_mvtec_native.md"))
        if receipt.is_file():
            prior = core.read(receipt)
            assert prior["identity"] == identity
            rows.extend(prior["rows"])
            continue
        decision_file = ROOT / "decisions" / (key + ".npz")
        assert core.sha(decision_file) == cell["decisions"]
        with np.load(decision_file) as z:
            assert z["ids"].tolist() == ids
            decisions = [dict(img_path=n, z_free=float(f), z_ref=float(r), boxes=b.tolist(), logits=l.tolist())
                         for n, f, r, b, l in zip(ids, z["z_free"], z["z_ref"], z["boxes"], z["logits"], strict=True)]
        with TemporaryDirectory(dir=HERE / "scratch") as scratch:
            work = Path(scratch)
            (work / f"{category}.json").write_text(json.dumps(decisions))
            pure = scores[:, j, methods.index("hicrop")]
            (work / f"imgscores_{category}.json").write_text(json.dumps(dict(paths=ids, img_true=y.tolist(), img_pred=pure.tolist())))
            maps = np.empty((len(ids), 672, 672), np.float16)
            for i in range(len(ids)):
                maps[i] = cv2.resize(heat[i, j, MAP[methods.index("hicrop")]], (672, 672), interpolation=cv2.INTER_LINEAR)
            np.savez(work / f"imgmaps_{category}.npz", maps=maps, gts=gt)
            del maps
            saved_argv = sys.argv
            try:
                sys.argv = [str(AUTHOR / "evaluate.py"), str(work), str(work), "--classes", category, "--subspacead", str(SUB / "code")]
                with (cells / (key + ".log")).open("w") as log, redirect_stdout(log):
                    values = runpy.run_path(str(AUTHOR / "evaluate.py"))["res"]
            finally:
                sys.argv = saved_argv
        group = []
        for method, image, pixel in (("hicrop", "0", "0"), ("hicrop_image_verdict", "1", "0"), ("hicrop_full_verdict", "1", "1")):
            measured = [values[n][0] for n in ("ia" + image, "ip" + image, "pa" + pixel, "pro" + pixel)]
            s = scores[:, j, methods.index(method)]
            assert abs(measured[0] - roc_auc_score(y, s)) < 1e-12
            assert abs(measured[1] - average_precision_score(y, s)) < 1e-12 and np.isfinite(measured).all()
            group.append(dict(dataset="mvtec", category=category, k=cell["k"], seed=cell["seed"], method=method,
                              **dict(zip(FIELDS, measured, strict=True))))
        core.save(receipt, dict(identity=identity, rows=group))
        rows.extend(group)
        print("NATIVE_MVTEC", key, flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    assert core.sha(AUTHOR / "evaluate.py") == SOURCE_HASH and core.sha(AUTHOR / "verdictad/fuse.py") == FUSE_SHA
    assert core.sha(SUB / "code/main.py") == SUB_HASH
    categories = sorted(core.read(ROOT / "metrics/seal.json"))
    assert len(categories) == 15
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [r for group in pool.map(evaluate_category, categories) for r in group]
    snapshots = sorted((OUT / "cells").glob("*.json"))
    assert len(rows) == 405 and len(snapshots) == 135
    seeds = aggregate(rows, ("dataset", "k", "method", "seed"), FIELDS)
    for name, table in (("per_class_seed", rows), ("per_seed", seeds), ("summary", aggregate(seeds, ("dataset", "k", "method"), FIELDS))):
        csv_out(OUT / (name + ".csv"), table)
    core.save(OUT / "verified.json", dict(cells=len(snapshots), score_seal=core.sha(ROOT / "metrics/seal.json"),
              source=core.sha(__file__), evaluator=SOURCE_HASH, aupro=SUB_HASH, summary=core.sha(OUT / "summary.csv"),
              cells_sha={p.name: core.sha(p) for p in snapshots}))
