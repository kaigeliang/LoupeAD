"""Build missing HiCrop grids from RGB, reusing prefix banks for nested shots."""
import argparse
import os
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from score import HERE, CROSS, SEEDS, check_index, archived_grid_paths, manifest, image_key, core

sys.path.insert(0,str(CROSS))
import run as native


def tap_features(model, arrays):
    return torch.stack([x.reshape(-1,x.shape[-1]) for x in native.features(model,arrays,"v3")])


def exact_nearest(queries, bank):
    levels = []
    for q, b in zip(queries,bank,strict=True):
        chunks = [(1-(part@b.T).amax(1)).clamp_min_(0) for part in q.split(256)]
        levels.append(torch.cat(chunks))
    return torch.stack(levels).reshape(2,4,32,32)


def anchors(dataset, cat, refs, names, tests):
    if dataset == "visa":
        roots = {k:archived_grid_paths(k) for k in (1,4)}
        checks = {k:[check_index(p,cat,names,refs[k]) for p in paths] for k,paths in roots.items()}
        def load(im):
            ret = {}
            views = []
            for k, paths in roots.items():
                grids = []
                for p, hashes in zip(paths,checks[k],strict=True):
                    f = p/cat/(image_key(im)+".npz")
                    assert core.sha(f) == hashes[im]
                    with np.load(f) as z:
                        assert z["image"].item() == im
                        views.append((tuple(z["wh"]),z["keep"]))
                        grids.append(z["crop"])
                ret[k] = np.stack(grids,axis=1)
            wh, keep = views[0]
            assert all(v == wh and np.array_equal(m,keep) for v,m in views)
            return ret,wh,keep
        return load
    src = CROSS / "mvtec/v3"
    seal = core.read(src/"seal.json")
    index = src/cat/"complete.json"
    assert seal["classes"][cat] == core.sha(index)
    idx = core.read(index)
    assert idx["ids"] == tests and idx["identity"] == seal["identity"]
    assert all(idx["refs"][str(s)][str(k)] == refs[k][s] for s in SEEDS for k in (1,4))
    def load(im):
        if im not in idx["hashes"]:
            return None
        f = src/cat/(image_key(im)+".npz")
        assert core.sha(f) == idx["hashes"][im]
        with np.load(f) as z:
            assert z["image"].item() == im
            return {k:z["grids"][:,i] for i,k in enumerate((1,4))},tuple(z["wh"]),z["keep"]
    return load


@torch.inference_mode()
def run(dataset, cats, shots):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(20261023)
    spec,rgb,hashes,msha = native.dataset(dataset)
    assert msha == manifest(dataset)[1]
    model,masker,side,wsha = native.load_models("v3")
    assert side == 512
    for cat in cats:
        meta = spec[cat]
        refs = {k:[meta["seeds"][str(s)][str(k)]["references"] for s in SEEDS] for k in (1,2,4,8)}
        cal = meta["seeds"]["0"]["1"]["calibration"]
        ids = cal+meta["test"]
        assert len(cal) == 20 and len(ids) == len(set(ids))
        for k, by_seed in refs.items():
            for s, chosen in enumerate(by_seed):
                assert chosen == refs[8][s][:k] and len(set(chosen)) == k and not set(chosen).intersection(ids)
                assert meta["seeds"][str(s)][str(k)]["calibration"] == cal
        read = anchors(dataset,cat,refs,ids,meta["test"])
        folders = {k:HERE/"grids"/dataset/cat/f"k{k}" for k in shots}
        for folder in folders.values():
            folder.mkdir(parents=True,exist_ok=True)
        identity = dict(source=core.sha(__file__),feature_code=core.sha(native.__file__),weight=wsha,manifest=msha)
        active = []
        for k, dest in folders.items():
            f = dest/"complete.json"
            if f.exists():
                rec = core.read(f)
                assert rec["identity"] == identity and rec["ids"] == ids and rec["refs"] == refs[k]
            else:
                active.append(k)
        if not active:
            continue
        bank = {}
        def get_bank(im):
            if im not in bank:
                assert core.sha(rgb/im) == hashes[im]
                views,_ = native.windows(rgb/im,side)
                bank[im] = tap_features(model,native.legacy.rotate(views,side))
            return bank[im]
        checks = []
        written = {k:{} for k in active}
        for i, im in enumerate(ids):
            anchor = read(im)
            prior, wh, keep = anchor if anchor is not None else ({},None,None)
            plan = {}
            chosen_by_key = {}
            for k in active:
                prefix = max((a for a in prior if a <= k),default=0)
                for s in SEEDS:
                    plan[k,s] = prefix
                    chosen_by_key[k,s] = refs[k][s][prefix:]
            needed = sorted({r for chosen in chosen_by_key.values() for r in chosen})
            arrays = None
            audit = i == 0 or (dataset == "mvtec" and i == len(cal))
            if audit:
                needed = sorted(set(needed) | {refs[1][0][0]})
            if needed:
                assert core.sha(rgb/im) == hashes[im]
                arrays, size = native.windows(rgb/im,side)
                if wh is None:
                    wh = size
                    from PIL import Image
                    with Image.open(rgb/im) as f:
                        whole = np.asarray(f.convert("RGB").resize((448,448),Image.Resampling.BILINEAR))
                    desc = native.legacy.encode(masker,[whole],raw=True)
                    keep = native.legacy.geometry.foreground_mask(desc[0],native.legacy.BACK)
                assert wh == size
                # VisA archived the four queries behind the full-frame view in batches of four.
                # Match that batching, including the last crop's single-image forward.
                if dataset == "visa":
                    arrays = [native.legacy.resized(rgb/im,side), *arrays]
                q = tap_features(model,arrays)[:,-4096:]
                distances = {r:exact_nearest(q,get_bank(r)).cpu().numpy() for r in needed}
                if audit:
                    r = refs[1][0][0]
                    if 1 in prior:
                        err = float(np.abs(distances[r]-prior[1][0]).max())
                    else:
                        patches = q[:,::251].double()
                        selected = get_bank(r).double()
                        exact = (1-patches@selected.transpose(1,2)).amin(-1).clamp_min_(0).cpu().numpy()
                        err = float(np.abs(distances[r].reshape(2,-1)[:,::251]-exact).max())
                        del selected
                    assert err < 2e-5, (cat, im, err)
                    checks.append(err)
            else:
                distances = {}
            for k in active:
                results = []
                for s in SEEDS:
                    prefix = plan[k,s]
                    pieces = ([prior[prefix][s]] if prefix else []) + [distances[r] for r in chosen_by_key[k,s]]
                    results.append(np.minimum.reduce(pieces))
                g = np.stack(results)
                assert g.shape == (3,2,4,32,32) and np.isfinite(g).all() and np.min(g) >= 0
                path = folders[k]/(image_key(im)+".npz")
                temp = path.with_suffix(".partial.npz")
                np.savez(temp,early=g[:,0],late=g[:,1],wh=wh,keep=keep,image=im)
                os.replace(temp,path)
                written[k][im] = core.sha(path)
            if i == 0 or (i+1)%40 == 0:
                print("LOCAL",dataset,cat,i+1,len(ids),flush=True)
        for k in active:
            core.save(folders[k]/"complete.json",dict(identity=identity,manifest=msha,ids=ids,refs=refs[k],
                                                      hashes=written[k],distance_checks=checks))
        print("LOCAL_COMPLETE",dataset,cat,active,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset",choices=["visa","mvtec"])
    p.add_argument("categories",nargs="+")
    p.add_argument("--shots",type=int,nargs="+",required=True)
    a = p.parse_args()
    run(a.dataset,a.categories,a.shots)
