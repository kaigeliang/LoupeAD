"""Score fixed identities, seal per-class arrays, and record every branch input."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path
import os

import cv2
import numpy as np

from readout import HERE, BASE, combine, core

VISA_MANIFEST = BASE / "hiad_course_20261117/course_runtime/course_manifest.json"
VISA_HASH = "b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c"
CROSS = BASE / "hicrop_cross_encoder_20261119"
GLOBAL = BASE / "subspace_course_parallel_20261117/merged"
METHODS = ("hicrop_global", "local_soft", "local_hard", "whole_subspace", "spatial_top")
SEEDS = (0, 1, 2)


def image_key(name):
    return hashlib.sha256(name.encode()).hexdigest()[:20]


def manifest(dataset):
    path, expected = ((VISA_MANIFEST, VISA_HASH) if dataset == "visa" else
                      (CROSS / "manifest.json", core.read(CROSS / "frozen_receipt.json")["manifest_sha256"]))
    assert core.sha(path) == expected
    return core.read(path)["classes"], expected


def archived_grid_paths(k):
    early = BASE / f"hicrop_v3_layer_control_k{k}_20261119/main"
    last = BASE / ("hicrop_dinov3_k1_20261119/main" if k == 1 else "hifusion_backbone_k4_20261119/main")
    return early, last


def check_index(path, cat, names, refs):
    seal = core.read(path / "seal.json")
    record = path / cat / "complete.json"
    assert seal["status"] == "SCORES_SEALED" and seal["classes"][cat] == core.sha(record)
    idx = core.read(record)
    assert idx["identity"] == seal["identity"] and idx["ids"] == names and idx["refs"] == refs
    return idx["hashes"]


def open_global(dataset, cat, k, seed, names, refs):
    if dataset == "visa":
        cell = GLOBAL / "cells" / f"{cat}_s{seed}_k{k}"
        ident = core.read(cell / "identity.json")
        assert ident["references"] == refs and ident["query_ids"] == names
        assert core.read(cell / "complete.json")["status"] == "SCORES_COMPLETE"
        dirs = list((cell / "adapted").rglob("raw448"))
        assert len(dirs) == 1
        location = dirs[0]
    else:
        cell = HERE / "global" / dataset / cat / f"k{k}_s{seed}"
        ident = core.read(cell / "complete.json")
        assert ident["references"] == refs and ident["query_ids"] == names
        location = cell
    files = sorted(location.glob("q*.npz"))
    assert len(files) == len(names) and all(p.name == f"q{i:05}.npz" for i,p in enumerate(files))
    return files


def cell(task):
    dataset, cat, k = task
    cv2.setNumThreads(1)
    spec, manifest_hash = manifest(dataset)
    meta = spec[cat]
    splits = [meta["seeds"][str(s)][str(k)] for s in SEEDS]
    refs = [x["references"] for x in splits]
    cal = splits[0]["calibration"]
    names = cal + meta["test"]
    assert len(cal) == 20 and len(names) == len(set(names))
    assert all(x["calibration"] == cal for x in splits)
    assert all(len(set(r)) == k and not set(r).intersection(names) for r in refs)
    out = HERE / "predictions" / dataset / cat / f"k{k}"
    out.mkdir(parents=True, exist_ok=True)
    identity = dict(protocol=core.sha(HERE/"protocol.md"), readout=core.sha(HERE/"readout.py"),
                    scorer=core.sha(__file__), geometry=core.sha(core.__file__), manifest=manifest_hash,
                    dataset=dataset, category=cat, k=k)
    receipt = out / "complete.json"
    if receipt.exists():
        old = core.read(receipt)
        assert old["identity"] == identity and old["references"] == refs and old["query_ids"] == names
        assert all(core.sha(out / f) == h for f,h in old["files"].items())
        return str(receipt)
    branch_files = [open_global(dataset, cat, k, s, names, refs[s]) for s in SEEDS]
    archive = dataset == "visa" and k in (1, 4)
    if archive:
        sources = archived_grid_paths(k)
        grid_hashes = [check_index(p, cat, names, refs) for p in sources]
    else:
        grid_source = HERE / "grids" / dataset / cat / f"k{k}"
        index = core.read(grid_source / "complete.json")
        assert index["ids"] == names and index["refs"] == refs and index["manifest"] == manifest_hash
    hashers = [hashlib.sha256() for _ in SEEDS]
    maps_tmp = out / "heat.partial.npy"
    maps = np.lib.format.open_memmap(maps_tmp, mode="w+", shape=(len(names), 3, 448, 448), dtype="float32")
    score = np.empty((len(names), 3, len(METHODS)), np.float64)
    parity = 0.
    for i, name in enumerate(names):
        key = image_key(name) + ".npz"
        if archive:
            loaded = []
            for p, hashes in zip(sources, grid_hashes, strict=True):
                f = p / cat / key
                assert core.sha(f) == hashes[name]
                with np.load(f) as z:
                    assert z["image"].item() == name
                    loaded.append((z["crop"], tuple(z["wh"]), z["keep"]))
            early, wh, keep = loaded[0]
            late, wh2, keep2 = loaded[1]
            assert wh == wh2 and np.array_equal(keep, keep2)
        else:
            f = grid_source / key
            assert core.sha(f) == index["hashes"][name]
            with np.load(f) as z:
                assert z["image"].item() == name
                early, late, wh, keep = z["early"], z["late"], tuple(z["wh"]), z["keep"]
        for s in SEEDS:
            p = branch_files[s][i]
            hashers[s].update(p.name.encode())
            hashers[s].update(bytes.fromhex(core.sha(p)))
            with np.load(p) as z:
                g, gs = z["anomaly_map"], float(z["score"])
            heat, values = combine(early[s], late[s], wh, keep, g, gs)
            maps[i,s] = heat
            score[i,s] = values
            if i == 0:
                full = np.ones_like(keep)
                raw = (early[s] + late[s]) / 2
                ref = np.cbrt(core.stitch(raw, wh, full).astype(np.float64)**2 * g)
                parity = max(parity, float(np.abs(ref-heat).max()),
                             abs(values[2] - core.top(core.stitch(early[s], wh, keep))))
        if (i+1)%75 == 0:
            print("SCORED", dataset, cat, k, i+1, len(names), flush=True)
    assert parity < 1e-4
    maps.flush()
    del maps
    os.replace(maps_tmp, out / "heat.npy")
    with (out/"scores.partial.npz").open("wb") as f:
        np.savez(f, ids=names, fields=METHODS, scores=score)
    os.replace(out/"scores.partial.npz", out/"scores.npz")
    core.save(receipt, dict(identity=identity, references=refs, query_ids=names,
                            branches=[h.hexdigest() for h in hashers], parity=parity,
                            files={p:core.sha(out/p) for p in ("heat.npy", "scores.npz")}))
    print("SEALED", dataset, cat, k, flush=True)
    return str(receipt)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=["visa","mvtec"])
    p.add_argument("--shots", type=int, nargs="+", default=[1,4])
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    classes, _ = manifest(args.dataset)
    if args.dataset == "visa":
        seal = core.read(GLOBAL / "complete.json")
        assert seal["manifest_sha256"] == VISA_HASH and seal["status"] == "SCORES_COMPLETE"
    jobs = [(args.dataset, c, k) for c in classes for k in args.shots]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        receipts = list(pool.map(cell, jobs))
    name = "seal_" + args.dataset + "_" + "-".join(map(str, args.shots)) + ".json"
    core.save(HERE/name, {str(Path(x).relative_to(HERE)):core.sha(x) for x in receipts})
