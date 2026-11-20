"""CPU-only single-branch replay plus fused and separate Whole checks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "hifusion_union_area_20261119"))
from common import BINS, KLI, SEEDS, UPPER, key, mask, read, save, setup, sha

COURSE = KLI / "mvtec_course_20261118"
BASE = KLI / "mvtec_factorial_20261118"
SOURCE = BASE / "k4"
FUSED_PATH = BASE / "k4_metrics/results.json"
WHOLE_PATH = KLI / "mvtec_crop_retrieval_20261118/dino_cached_metrics/results.json"
ARMS = ("q0r0", "q0r1", "q1r0", "q1r1")
METRICS = ("pixel_ap", "image_auroc")
WORLD = None


def init(out):
    global WORLD
    manifest, rows, native, rgb, core, ev, hashes = setup("mvtec")
    assert manifest["seeds"] == list(SEEDS) and len(manifest["classes"]) == 15 and 4 in manifest["shots"]
    original = read(SOURCE / "complete.json")
    protocol = read(SOURCE / "protocol.json")
    fused = read(FUSED_PATH)
    separate = read(WHOLE_PATH)
    assert original["status"] == "SCORES_COMPLETE" and original["k"] == fused["k"] == 4
    assert original["manifest_sha256"] == protocol["manifest_sha256"] == fused["manifest_sha256"] == hashes["manifest"]
    assert protocol["core_sha256"] == hashes["geometry"] and protocol["original_grid_seal_sha256"] == hashes["source_seal"]
    assert protocol["producer_sha256"] == sha(BASE / "produce.py")
    assert protocol["tokens_per_reference_each_arm"] == 8192
    assert fused["producer_seal_sha256"] == sha(SOURCE / "complete.json")
    assert separate["source_seal_sha256"] == hashes["source_seal"]
    assert separate["arm_order"] == ["Whole", "LoFusion", "HiFusion"] and separate["seed_order"] == list(SEEDS)
    assert separate["pixel_histogram_bins"] == list(BINS)
    assert set(separate["cells"]) == set(manifest["classes"])
    hashes |= {"source_factorial_seal": sha(SOURCE / "complete.json"), "source_factorial_protocol": sha(SOURCE / "protocol.json"),
               "fused_results": sha(FUSED_PATH), "whole_results": sha(WHOLE_PATH)}
    table = {(r["class"], r["seed"], r["arm"]): r for r in fused["records"] if r["arm"] in ARMS}
    assert len(table) == 180
    WORLD = manifest, rows, native, rgb, core, ev, hashes, table, separate, Path(out)


def identity(m, native, cls):
    spec = m["classes"][cls]
    cal = spec["seeds"]["0"]["4"]["calibration"]
    ids = cal + spec["test"]
    index = read(SOURCE / cls / "index.json")
    orig = read(native / cls / "index.json")
    refs = {str(s): spec["seeds"][str(s)]["4"]["references"] for s in SEEDS}
    assert len(cal) == 20 and len(ids) == len(set(ids))
    assert all(spec["seeds"][str(s)]["4"]["calibration"] == cal for s in SEEDS)
    assert all(len(v) == 4 and not set(v).intersection(ids) for v in refs.values())
    assert index["ids"] == orig["query_images"] == ids
    assert index["k"] == 4 and index["references"] == refs
    assert all(set(r).issubset(orig["refs"]) for r in refs.values())
    return cal, spec["test"]


def hist(ev, upper=UPPER):
    return [ev.PixelHistogram(0., upper, b) for b in BINS]


def auc(y, scores):
    a = float(roc_auc_score(y, scores))
    pos, neg = scores[y], scores[~y]
    d = pos[:, None] - neg[None, :]
    assert abs(a - ((d > 0).sum() + .5 * (d == 0).sum()) / d.size) < 1e-12
    return a


def one_class(cls):
    m, rows, native, rgb, core, ev, hashes, anchors, independent, out = WORLD
    f = out / (cls + ".json")
    if f.exists():
        previous = read(f)
        assert previous["inputs"] == hashes and previous["script_sha256"] == sha(Path(__file__))
        assert previous["protocol_sha256"] == sha(HERE / "PROTOCOL.md")
        return
    cal, ids = identity(m, native, cls)
    index4 = m["shots"].index(4)
    upper = 0.
    grid_hashes = []
    for name in cal + ids:
        p, q = native / cls / key(name), SOURCE / cls / key(name)
        op, oq = sha(p), sha(q)
        with np.load(p, allow_pickle=False) as x, np.load(q, allow_pickle=False) as y:
            assert x["image"].item() == y["image"].item() == name
            assert y["original_grid_sha256"].item() == op
            upper = max(upper, *(float(x[arm][:, index4].max()) for arm in ("W", "L", "H")))
        grid_hashes.append((name, op, oq))
    upper += max(1e-6, 1e-6 * upper)
    single = {(si, a): hist(ev) for si in SEEDS for a in ARMS}
    fused = {(si, a): hist(ev) for si in SEEDS for a in ARMS[1:]}
    ind = {si: ev.PixelHistogram(0., upper, BINS[-1]) for si in SEEDS}
    raw_scores = np.zeros((len(ids), 3, 4), dtype=np.float64)
    fused_scores = np.zeros_like(raw_scores)
    for i, name in enumerate(ids):
        gt = mask(rgb, rows[name])
        _, n, _, weights = ev.components(gt)
        with np.load(native / cls / key(name), allow_pickle=False) as o, np.load(SOURCE / cls / key(name), allow_pickle=False) as z:
            keep, wh = o["keep"], tuple(o["wh"].tolist())
            grids = [o["W"][:, index4], z["u01"], z["u10"], z["u11"]]
        assert grids[0].shape == grids[1].shape == (3, 32, 32)
        assert grids[2].shape == grids[3].shape == (3, 4, 32, 32)
        for si in SEEDS:
            arms = [core.render_whole(grids[j][si]) if j < 2 else core.stitch(grids[j][si], wh, keep) for j in range(4)]
            whole = arms[0]
            for ai, (a, mp) in enumerate(zip(ARMS, arms)):
                assert mp.shape == gt.shape and np.isfinite(mp).all() and mp.min() >= 0. and mp.max() < UPPER
                raw_scores[i, si, ai] = core.top(mp)
                for h in single[si, a]:
                    h.add(mp, gt, weights, n)
                if ai:
                    fm = .5 * whole + .5 * mp
                    fused_scores[i, si, ai] = core.top(fm)
                    for h in fused[si, a]:
                        h.add(fm, gt, weights, n)
                else:
                    fused_scores[i, si, ai] = raw_scores[i, si, ai]
                    ind[si].add(mp, gt, weights, n)
    y = np.array([bool(rows[name]["label"]) for name in ids])
    result, checks, separate_checks = [], [], []
    metric_order = independent["metric_order"]
    independent_values = independent["cells"][cls]["values_seed_arm_metric"]
    for si in SEEDS:
        for ai, a in enumerate(ARMS):
            low, high = (h.result()["pixel_ap"] for h in single[si, a])
            value = auc(y, raw_scores[:, si, ai])
            result.append({"class": cls, "k": 4, "seed": si, "arm": a, "pixel_ap": low,
                           "pixel_ap_131072": high, "image_auroc": value})
            r = anchors[cls, si, a]
            old_ap = fused[si, a][0].result()["pixel_ap"] if ai else low
            old_auc = auc(y, fused_scores[:, si, ai]) if ai else value
            err = {"pixel_ap": abs(old_ap - r["pixel_ap"]), "image_auroc": abs(old_auc - r["image_auroc"])}
            checks.append({"seed": si, "arm": a, "absolute_difference": err})
            assert max(err.values()) <= 1e-9, (cls, si, a, err)
            if ai == 0:
                alternative = {"pixel_ap": ind[si].result()["pixel_ap"], "image_auroc": value}
                error = {f: abs(alternative[f] - independent_values[si][0][metric_order.index(f)]) for f in METRICS}
                separate_checks.append({"seed": si, "absolute_difference": error})
                assert max(error.values()) <= 1e-9, (cls, si, error, upper, alternative)
    save(f, {"category": cls, "records": result, "fused_checks": checks, "whole_checks": separate_checks,
             "inputs": hashes, "grid_sha256_per_query": grid_hashes, "independent_histogram_upper": upper,
             "script_sha256": sha(Path(__file__)), "protocol_sha256": sha(HERE / "PROTOCOL.md")})
    print("CLASS_COMPLETE", cls, len(ids), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    init(a.out)
    m, rows, native, rgb, core, ev, hashes, table, separate, out = WORLD
    missing = []
    for c in m["classes"]:
        cal, ids = identity(m, native, c)
        for path in native / c, SOURCE / c:
            missing.extend(str(path / key(x)) for x in cal + ids if not (path / key(x)).is_file())
    save(out / "input_availability.json", {"missing_npz": missing, "classes": len(m["classes"]),
                                           "queries_expected": sum(len(v["test"]) + 20 for v in m["classes"].values())})
    assert not missing, missing
    started = time.monotonic()
    classes = list(m["classes"])
    if a.smoke:
        classes = ["bottle"]
        one_class("bottle")
    else:
        with ProcessPoolExecutor(max_workers=a.workers, initializer=init, initargs=(a.out,)) as pool:
            list(pool.map(one_class, classes))
    save(out / "production_receipt.json", {"status": "SMOKE_COMPLETE" if a.smoke else "REPLAY_COMPLETE",
         "inputs": hashes, "class_files_sha256": {c: sha(out / (c + ".json")) for c in classes},
         "input_availability_sha256": sha(out / "input_availability.json"),
         "script_sha256": sha(Path(__file__)), "protocol_sha256": sha(HERE / "PROTOCOL.md"),
         "classes": classes, "new_encoder_forwards": 0, "seconds": time.monotonic() - started})
