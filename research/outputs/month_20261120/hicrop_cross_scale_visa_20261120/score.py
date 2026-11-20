"""Score the three VisA12 readouts without accessing test labels or masks."""

import argparse
import csv
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch

from pairing import aligned_features, fit_predictors, prediction_distances, reference_statistics


ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
OLD = {k: BASE / f"hicrop_v3_layer_control_k{k}_20261119" / "main" for k in (1, 4)}
ANCHORS = {1: "8bf7e14b3500bd028789b84e575a0c0f82c8c19df733e51ce1c24138a7cdd851",
           4: "5c246951aaa1ac43bd97e6c311a62e1b4cb998fa19b977cab3cbfb79c1c563eb"}
sys.path.insert(0, str(OLD[1].parent))
import produce as layer

core = layer.core
legacy = layer.legacy
SHOTS = (1, 4)
SEEDS = (0, 1, 2)
KEYS = [(k, s) for k in SHOTS for s in SEEDS]
ARMS = ("baseline", "paired", "shuffled")


def read_grid(k, name, image, idx):
    path = OLD[k] / name / (legacy.key(image) + ".npz")
    if core.sha(path) != idx["hashes"][image]:
        raise RuntimeError(f"Bad archived grid {path}")
    with np.load(path) as z:
        assert z["image"].item() == image
        return z["crop"], z["keep"], tuple(z["wh"])


def layer_views(model, image):
    arrays, wh = layer.views(image, 512, True)
    tokens = layer.encode(model, arrays)
    x, y = aligned_features(tokens, wh, core.boxes(*wh))
    return x, y, tuple(wh)


def anchor_indices(name, ids, references, seals):
    indices = {}
    for k in SHOTS:
        path = OLD[k] / name / "complete.json"
        assert core.sha(path) == seals[k]["classes"][name]
        index = core.read(path)
        assert index["identity"] == seals[k]["identity"] and index["ids"] == ids
        assert index["refs"] == [references[k, s] for s in SEEDS]
        assert set(index["hashes"]) == set(ids)
        indices[k] = index
    return indices


def fresh_nn_check(model, x_image, ref, original_grid):
    arrays, _ = layer.views(ref, 512, True)
    bank = layer.encode(model, legacy.rotate(arrays[1:], 512)).flatten(0, 1)
    ix = np.arange(4096)[::127]
    direct = (1 - (x_image[ix] @ bank.T).amax(1)).clamp_min(0).cpu().numpy()
    delta = float(np.max(np.abs(direct - original_grid.reshape(-1)[ix])))
    if delta > 2e-5:
        raise RuntimeError(f"RGB features disagree with the archived third-last grid by {delta}")
    return delta


def score_class(name, cell, hashes, seals, model, identity):
    started = time.monotonic()
    folder = ROOT / "scores"
    folder.mkdir(exist_ok=True)
    final = folder / f"{name}.csv"
    receipt = folder / f"{name}.json"
    if receipt.exists():
        r = core.read(receipt)
        assert r["identity"] == identity and r["scores_sha256"] == core.sha(final)
        print("REUSED", name, flush=True)
        return
    references = {(k, s): cell["seeds"][str(s)][str(k)]["references"] for k, s in KEYS}
    cal = cell["seeds"]["0"]["1"]["calibration"]
    ids = cal + cell["test"]
    assert len(cal) == 20 and len(ids) == len(set(ids))
    for (k, s), refs in references.items():
        assert len(set(refs)) == k and not set(refs).intersection(ids)
        assert cell["seeds"][str(s)][str(k)]["calibration"] == cal
        assert refs[0] == references[1, s][0]
    indices = anchor_indices(name, ids, references, seals)
    ref_set = sorted({im for refs in references.values() for im in refs})
    stats = {}
    for im in ref_set:
        assert core.sha(layer.DATA / im) == hashes[im]
        x, y, _ = layer_views(model, im)
        stats[im] = reference_statistics(x, y, im)
    fits = [fit_predictors([stats[im] for im in references[key]]) for key in KEYS]
    weights = torch.cat([fit[0] for fit in fits])
    bias = torch.cat([fit[1] for fit in fits])
    ridges = [fit[2] for fit in fits]
    del stats, fits

    temp = final.with_suffix(".partial.csv")
    angular_check = None
    with temp.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("category", "split", "image", "k", "seed", *ARMS))
        for i, im in enumerate(ids):
            assert core.sha(layer.DATA / im) == hashes[im]
            x, y, wh = layer_views(model, im)
            residual = prediction_distances(x, y, weights, bias).cpu().numpy()
            assert np.isfinite(residual).all()
            grids = {k: read_grid(k, name, im, indices[k]) for k in SHOTS}
            assert all(z[2] == wh for z in grids.values())
            assert np.array_equal(grids[1][1], grids[4][1])
            if i == 0:
                angular_check = fresh_nn_check(model, y, references[1, 0][0], grids[1][0][0])
            for j, (k, s) in enumerate(KEYS):
                all_nn, keep, _ = grids[k]
                nn = all_nn[s]
                raw = (nn, (nn + residual[2*j]) * 0.5, (nn + residual[2*j+1]) * 0.5)
                scores = [core.top(core.stitch(z, wh, keep)) for z in raw]
                assert np.isfinite(scores).all()
                writer.writerow((name, "calibration" if i < len(cal) else "test", im, k, s, *scores))
            if (i+1) % 50 == 0:
                stream.flush()
                print("SCORING", name, i+1, len(ids), flush=True)
    os.replace(temp, final)
    core.save(receipt, dict(identity=identity, category=name, references={f"{k}/{s}": references[k,s] for k,s in KEYS},
                            roi_nn_max_abs=angular_check, ridge=ridges, images=len(ids), score_rows=len(ids)*len(KEYS),
                            scores_sha256=core.sha(final), seconds=time.monotonic()-started,
                            peak_cuda_allocated=torch.cuda.max_memory_allocated()))
    print("CLASS_COMPLETE", name, flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("categories", nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(20261120)
    hashes = core.read(ROOT / "rgb_hashes.json")
    manifest = core.read(legacy.MF)["classes"]
    assert core.sha(legacy.MF) == legacy.EXPECT
    assert core.sha(layer.WEIGHT) == layer.EXPECTED_WEIGHT
    seals = {k: core.read(OLD[k] / "seal.json") for k in SHOTS}
    for k, seal in seals.items():
        assert core.sha(OLD[k] / "seal.json") == ANCHORS[k] and seal["status"] == "SCORES_SEALED"
        ident = seal["identity"]
        assert ident["source"] == core.sha(OLD[k].parent / "produce.py")
        assert ident["legacy"] == core.sha(legacy.__file__) and ident["core"] == core.sha(core.__file__)
        assert ident["weight"] == layer.EXPECTED_WEIGHT and ident["manifest"] == legacy.EXPECT
    identity = {f: core.sha(ROOT / f) for f in ("score.py", "pairing.py", "protocol.md", "rgb_hashes.json")}
    identity.update(manifest=legacy.EXPECT, weight=layer.EXPECTED_WEIGHT,
                    baseline_seals={str(k): v for k,v in ANCHORS.items()})
    model = torch.hub.load(str(layer.STRONG / "source/dinov3"), "dinov3_vitb16",
                           source="local", pretrained=False)
    model.load_state_dict(torch.load(layer.WEIGHT, weights_only=True, map_location="cpu"), strict=True)
    model.eval().requires_grad_(False).cuda()
    for name in args.categories:
        print("START", name, flush=True)
        torch.cuda.reset_peak_memory_stats()
        score_class(name, manifest[name], hashes, seals, model, identity)


if __name__ == "__main__":
    main()
