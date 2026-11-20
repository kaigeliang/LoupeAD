"""Test within-image peak prominence with one frozen scalar per query."""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from PIL import Image

from evaluate import IMG, RUNTIME, aggregate, csv_out, image_stats, truth
from boundary import ColorGuide, maps
from score import CROSS, HERE, METHODS, SEEDS, archived_grid_paths, check_index, core, image_key, manifest, open_global


ARMS = ("hicrop_global", "coarse_prominence", "guided_prominence")


def prominence(field):
    rms = np.sqrt(np.mean(np.square(field, dtype=np.float64)))
    return core.top(field)/rms if rms else 1.


def score_job(job):
    ds, cat, k = job
    cv2.setNumThreads(1)
    cells, manifest_hash = manifest(ds)
    meta = cells[cat]
    ids = meta["seeds"]["0"][str(k)]["calibration"] + meta["test"]
    refs = [meta["seeds"][str(s)][str(k)]["references"] for s in SEEDS]
    src = HERE/"predictions"/ds/cat/f"k{k}"
    bound = HERE/"boundaries"/ds/cat/f"k{k}"
    rec = core.read(src/"complete.json")
    b = core.read(bound/"complete.json")
    assert rec["references"] == refs and rec["query_ids"] == ids and rec["identity"]["manifest"] == manifest_hash
    assert b["identity"]["prior"] == core.sha(src/"complete.json")
    assert core.sha(src/"scores.npz") == rec["files"]["scores.npz"]
    assert core.sha(src/"heat.npy") == rec["files"]["heat.npy"] and core.sha(bound/"heat.npy") == b["heat"]
    coarse = np.load(src/"heat.npy", mmap_mode="r")
    guided = np.load(bound/"heat.npy", mmap_mode="r")
    with np.load(src/"scores.npz") as f:
        assert f["ids"].tolist() == ids and tuple(f["fields"]) == METHODS
        primary = f["scores"][:,:,METHODS.index("hicrop_global")]
    global_paths = [open_global(ds, cat, k, s, ids, refs[s]) for s in SEEDS]
    archived = ds == "visa" and k in (1,4)
    if archived:
        stages = archived_grid_paths(k)
        hashes = [check_index(p,cat,ids,refs) for p in stages]
    else:
        grids = HERE/"grids"/ds/cat/f"k{k}"
        grid_index = core.read(grids/"complete.json")
        assert grid_index["refs"] == refs and grid_index["ids"] == ids
    rgb = RUNTIME.parent/"data" if ds=="visa" else CROSS/"mvtec/rgb"
    audit = core.read(HERE/"visa_rgb_allshots.json" if ds=="visa" else CROSS/"mvtec/image_hashes.json")
    values = np.empty((len(ids), len(SEEDS), len(ARMS)), np.float64)
    for i,n in enumerate(ids):
        if i<20:
            assert core.sha(rgb/n) == audit[n]
            with Image.open(rgb/n) as im:
                wh = im.size
                guide = ColorGuide(im.convert("RGB").resize((448,448),Image.Resampling.BILINEAR))
            key = image_key(n) + ".npz"
            if archived:
                taps = []
                for p, h in zip(stages, hashes, strict=True):
                    f = p/cat/key
                    assert core.sha(f) == h[n]
                    with np.load(f) as z:
                        assert z["image"].item()==n and tuple(z["wh"])==wh
                        taps.append((z["crop"],z["keep"]))
                early,keep = taps[0]
                late,other = taps[1]
                assert np.array_equal(keep,other)
            else:
                assert core.sha(grids/key) == grid_index["hashes"][n]
                with np.load(grids/key) as z:
                    assert z["image"].item()==n and tuple(z["wh"])==wh
                    early,late,keep = z["early"],z["late"],z["keep"]
        for s in SEEDS:
            if i<20:
                with np.load(global_paths[s][i]) as z:
                    refined = maps(early[s],late[s],wh,keep,guide,z["anomaly_map"])[2]
            else:
                refined = guided[i-20,s,2]
            d = primary[i,s]
            values[i,s] = (d,d*np.sqrt(prominence(coarse[i,s])),d*np.sqrt(prominence(refined)))
    assert np.isfinite(values).all() and (values>=0).all()
    dest = HERE/"metrics"/f"prominence_{ds}"
    path = dest/f"{cat}_k{k}.npz"
    tmp = path.with_suffix(".partial.npz")
    np.savez(tmp,ids=ids,scores=values,fields=ARMS)
    os.replace(tmp,path)
    print("SEALED",cat,k,flush=True)
    return path.name,dict(scores=core.sha(path),primary=core.sha(src/"complete.json"),boundary=core.sha(bound/"complete.json"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("dataset",choices=("visa","mvtec"))
    p.add_argument("--workers",type=int,default=8)
    a=p.parse_args()
    spec,_=manifest(a.dataset)
    dest=HERE/"metrics"/f"prominence_{a.dataset}"
    dest.mkdir(parents=True,exist_ok=True)
    jobs=[(a.dataset,c,k) for c in spec for k in (1,2,4,8)]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        receipts=dict(pool.map(score_job,jobs))
    seal=dest/"seal.json"
    core.save(seal,dict(cells=receipts,method=core.sha(HERE/"prominence_protocol.md"),source=core.sha(__file__)))
    _,labels=truth(a.dataset)
    rows=[]
    for ds,cat,k in jobs:
        path=dest/f"{cat}_k{k}.npz"
        assert core.sha(path)==receipts[path.name]["scores"]
        with np.load(path) as z:
            ids=z["ids"].tolist()[20:]
            assert ids==spec[cat]["test"] and tuple(z["fields"])==ARMS
            y=np.asarray([labels[n][0] for n in ids],dtype=bool)
            for s in SEEDS:
                for m,v in zip(ARMS,image_stats(y,z["scores"][:,s]),strict=True):
                    rows.append(dict(dataset=ds,category=cat,k=k,seed=s,method=m,**v))
    csv_out(dest/"per_class_seed.csv",rows)
    seeds=aggregate(rows,("dataset","k","method","seed"),IMG)
    csv_out(dest/"per_seed.csv",seeds)
    mean=aggregate(seeds,("dataset","k","method"),IMG)
    csv_out(dest/"summary.csv",mean)
    core.save(dest/"verified.json",dict(cells=len(jobs)*len(SEEDS),seal=core.sha(seal),summary=core.sha(dest/"summary.csv")))
