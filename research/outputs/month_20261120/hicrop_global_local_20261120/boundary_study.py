import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.util
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from evaluate import PIX,RUNTIME,aggregate,csv_out,f1_hist,truth
from boundary import ColorGuide, maps
from score import CROSS,HERE,SEEDS,archived_grid_paths,check_index,core,image_key,manifest,open_global

ARMS=("bilinear_half_product","guided_local","guided_product")


def produce(job):
    ds,cat,k=job
    cv2.setNumThreads(1)
    meta=manifest(ds)[0][cat]
    refs=[meta["seeds"][str(s)][str(k)]["references"] for s in SEEDS]
    ids=meta["seeds"]["0"][str(k)]["calibration"]+meta["test"]
    previous=HERE/"predictions"/ds/cat/f"k{k}"/"complete.json"
    rec=core.read(previous)
    assert rec["query_ids"]==ids and rec["references"]==refs
    dest=HERE/"boundaries"/ds/cat/f"k{k}"
    dest.mkdir(parents=True,exist_ok=True)
    stamp=dict(core=core.sha(core.__file__),method=core.sha(HERE/"boundary.py"),source=core.sha(__file__),
               protocol=core.sha(HERE/"boundary_protocol.md"),prior=core.sha(previous))
    if (dest/"complete.json").exists():
        assert core.read(dest/"complete.json")["identity"]==stamp
        return str(dest/"complete.json")
    if ds=="visa":
        rgb=RUNTIME.parent/"data"
        audit=core.read(HERE.parent/"hicrop_cross_scale_visa_20261120/rgb_hashes.json")
    else:
        rgb=CROSS/"mvtec/rgb"
        audit=core.read(CROSS/"mvtec/image_hashes.json")
    archived=ds=="visa" and k in (1,4)
    if archived:
        roots=archived_grid_paths(k)
        checks=[check_index(p,cat,ids,refs) for p in roots]
    else:
        src=HERE/"grids"/ds/cat/f"k{k}"
        idx=core.read(src/"complete.json")
        assert idx["ids"]==ids and idx["refs"]==refs
    gs=[open_global(ds,cat,k,s,ids,refs[s]) for s in SEEDS]
    hashers=[hashlib.sha256() for _ in SEEDS]
    arr=np.lib.format.open_memmap(dest/"heat.partial.npy",mode="w+",dtype=np.float32,shape=(len(ids)-20,3,3,448,448))
    worst=0.
    for i,n in enumerate(ids):
        for s in SEEDS:
            p=gs[s][i]
            hashers[s].update(p.name.encode())
            hashers[s].update(bytes.fromhex(core.sha(p)))
        if i<20:
            continue
        assert core.sha(rgb/n)==audit[n]
        with Image.open(rgb/n) as im:
            size=im.size
            guide=ColorGuide(im.convert("RGB").resize((448,448),Image.Resampling.BILINEAR))
        if i==20:
            fixed=guide.project(np.full((448,448),.4,np.float32))
            worst=float(np.abs(fixed-.4).max())
            assert worst<2e-5
        if archived:
            data=[]
            for root,check in zip(roots,checks,strict=True):
                path=root/cat/(image_key(n)+".npz")
                assert core.sha(path)==check[n]
                with np.load(path) as z:
                    assert z["image"].item()==n and tuple(z["wh"])==size
                    data.append((z["crop"],z["keep"]))
            early,keep=data[0]
            late,keep2=data[1]
            assert np.array_equal(keep,keep2)
        else:
            path=src/(image_key(n)+".npz")
            assert core.sha(path)==idx["hashes"][n]
            with np.load(path) as z:
                assert z["image"].item()==n and tuple(z["wh"])==size
                early,late,keep=z["early"],z["late"],z["keep"]
        for s in SEEDS:
            with np.load(gs[s][i]) as z:
                fields=maps(early[s],late[s],size,keep,guide,z["anomaly_map"])
            assert all(np.isfinite(v).all() and v.min()>=0 for v in fields)
            arr[i-20,s]=fields
    assert [h.hexdigest() for h in hashers]==rec["branches"]
    arr.flush()
    del arr
    os.replace(dest/"heat.partial.npy",dest/"heat.npy")
    core.save(dest/"complete.json",dict(identity=stamp,heat=core.sha(dest/"heat.npy"),constant_error=worst))
    print("BOUNDARY_SEALED",cat,k,flush=True)
    return str(dest/"complete.json")


def evaluate(job):
    ds,cat,k=job
    root=HERE/"boundaries"/ds/cat/f"k{k}"
    assert core.sha(root/"heat.npy")==core.read(root/"complete.json")["heat"]
    field=np.load(root/"heat.npy",mmap_mode="r")
    hi=field.max(axis=(0,3,4))*1.0001+1e-8
    spec=importlib.util.spec_from_file_location("metrics",RUNTIME/"crop6_evaluate.py")
    ev=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    hist={(s,a):[ev.PixelHistogram(0.,float(hi[s,a]),b) for b in (65536,131072)] for s in SEEDS for a in range(len(ARMS))}
    images=manifest(ds)[0][cat]["test"]
    rgb,labs=truth(ds)
    assert field.shape==(len(images),3,len(ARMS),448,448)
    for i,n in enumerate(images):
        y,path,h=labs[n]
        gt=np.zeros((448,448),bool)
        if y:
            assert core.sha(rgb/path)==h
            with Image.open(rgb/path) as im: gt=np.asarray(im.convert("L").resize((448,448),Image.Resampling.NEAREST))>0
        _,num,_,w=ev.components(gt)
        for key,pair in hist.items():
            for h in pair: h.add(field[i,key[0],key[1]],gt,w,num)
    result=[]
    for (s,a),pair in hist.items():
        m=[dict(h.result(),pixel_f1_max=f1_hist(h)) for h in pair]
        result.append(dict(dataset=ds,category=cat,k=k,seed=s,method=ARMS[a],**{f:m[0][f] for f in PIX},
                           bin_delta=max(abs(m[1][f]-m[0][f]) for f in PIX)))
    print("BOUNDARY_EVALUATED",cat,k,flush=True)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("dataset",choices=["visa","mvtec"])
    p.add_argument("--shots",type=int,nargs="+",required=True)
    p.add_argument("--workers",type=int,default=8)
    a=p.parse_args()
    suffix=a.dataset+"_"+"-".join(map(str,a.shots))
    prev=core.read(HERE/f"seal_{suffix}.json")
    jobs=[(a.dataset,c,k) for c in manifest(a.dataset)[0] for k in a.shots]
    assert len(prev)==len(jobs) and all(core.sha(HERE/f)==h for f,h in prev.items())
    out=HERE/"metrics"/("boundary_"+suffix)
    out.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        receipts=list(pool.map(produce,jobs))
        core.save(out/"seal.json",{str(Path(p).relative_to(HERE)):core.sha(p) for p in receipts})
        rows=[x for pack in pool.map(evaluate,jobs) for x in pack]
    csv_out(out/"per_class_seed.csv",rows)
    seeds=aggregate(rows,("dataset","k","method","seed"),PIX)
    csv_out(out/"per_seed.csv",seeds)
    summary=aggregate(seeds,("dataset","k","method"),PIX)
    for r in summary:
        group=[x for x in seeds if (x["k"],x["method"])==(r["k"],r["method"])]
        r.update({m+"_sd":float(np.std([t[m] for t in group],ddof=1)) for m in PIX})
    csv_out(out/"summary.csv",summary)
    core.save(out/"verified.json",dict(cells=len(jobs)*3,seal=core.sha(out/"seal.json"),max_bin_delta=max(x["bin_delta"] for x in rows)))
