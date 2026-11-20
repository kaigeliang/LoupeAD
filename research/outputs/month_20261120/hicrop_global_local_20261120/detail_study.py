"""Evaluate fixed frequency decompositions of sealed patch-distance maps."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.util
import os

import cv2
import numpy as np
from PIL import Image

from evaluate import PIX, RUNTIME, aggregate, csv_out, f1_hist, truth
from score import HERE, SEEDS, core, manifest, open_global
from detail import fields


ARMS=("smooth_global","preserve_detail")


def score_job(task):
    ds,cat,k=task
    cv2.setNumThreads(1)
    meta=manifest(ds)[0][cat]
    refs=[meta["seeds"][str(s)][str(k)]["references"] for s in SEEDS]
    ids=meta["seeds"]["0"][str(k)]["calibration"]+meta["test"]
    source=HERE/"boundaries"/ds/cat/f"k{k}"
    parent=HERE/"predictions"/ds/cat/f"k{k}"/"complete.json"
    rec=core.read(parent)
    b=core.read(source/"complete.json")
    assert rec["references"]==refs and rec["query_ids"]==ids
    assert b["identity"]["prior"]==core.sha(parent) and b["heat"]==core.sha(source/"heat.npy")
    base=np.load(source/"heat.npy",mmap_mode="r")
    dest=HERE/"detail_maps"/ds/cat/f"k{k}"
    dest.mkdir(parents=True,exist_ok=True)
    identity=dict(prior=core.sha(parent),guided=core.sha(source/"complete.json"),source=core.sha(__file__),
                  method=core.sha(HERE/"detail.py"),protocol=core.sha(HERE/"detail_protocol.md"))
    receipt=dest/"complete.json"
    if receipt.exists():
        assert identity==core.read(receipt)["identity"]
        return str(receipt)
    gs=[open_global(ds,cat,k,s,ids,refs[s]) for s in SEEDS]
    hashers=[hashlib.sha256() for s in SEEDS]
    out=np.lib.format.open_memmap(dest/"heat.partial.npy",mode="w+",dtype=np.float32,shape=(len(ids)-20,3,2,448,448))
    upper=np.zeros((len(SEEDS),len(ARMS)))
    for i,n in enumerate(ids):
        for s in SEEDS:
            path=gs[s][i]
            hashers[s].update(path.name.encode())
            hashers[s].update(bytes.fromhex(core.sha(path)))
            if i<20: continue
            with np.load(path) as z: gm=z["anomaly_map"]
            loc=base[i-20,s,1]
            if i==20:
                assert np.allclose(base[i-20,s,2],np.cbrt(loc*loc*gm),rtol=1e-6,atol=1e-7)
            new=np.stack(fields(loc,gm))
            assert np.isfinite(new).all() and new.min()>=0
            out[i-20,s]=new
            upper[s]=np.maximum(upper[s],new.max(axis=(1,2)))
    assert [h.hexdigest() for h in hashers]==rec["branches"]
    out.flush()
    del out
    os.replace(dest/"heat.partial.npy",dest/"heat.npy")
    core.save(receipt,dict(identity=identity,upper=upper.tolist(),scores=core.sha(dest/"heat.npy")))
    print("DETAIL_SEALED",cat,k,flush=True)
    return str(receipt)


def evaluate(task):
    ds,cat,k=task
    dest=HERE/"detail_maps"/ds/cat/f"k{k}"
    rec=core.read(dest/"complete.json")
    assert core.sha(dest/"heat.npy")==rec["scores"]
    maps=np.load(dest/"heat.npy",mmap_mode="r")
    spec=importlib.util.spec_from_file_location("pixel_metrics",RUNTIME/"crop6_evaluate.py")
    ev=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    upper=np.asarray(rec["upper"])*1.0001+1e-8
    hist={(s,a):[ev.PixelHistogram(0.,upper[s,a],bins) for bins in (65536,131072)]
          for s in SEEDS for a in range(len(ARMS))}
    rgb,labels=truth(ds)
    ids=manifest(ds)[0][cat]["test"]
    for i,n in enumerate(ids):
        gt=np.zeros((448,448),bool)
        y,mask,sha=labels[n]
        if y:
            assert core.sha(rgb/mask)==sha
            with Image.open(rgb/mask) as im:
                gt=np.asarray(im.convert("L").resize((448,448),Image.Resampling.NEAREST))>0
        _,count,_,w=ev.components(gt)
        for (s,a),pair in hist.items():
            for h in pair: h.add(maps[i,s,a],gt,w,count)
    rows=[]
    for (s,a),pair in hist.items():
        nums=[dict(h.result(),pixel_f1_max=f1_hist(h)) for h in pair]
        rows.append(dict(dataset=ds,category=cat,k=k,seed=s,method=ARMS[a],**{m:nums[0][m] for m in PIX},
                         bin_delta=max(abs(nums[0][m]-nums[1][m]) for m in PIX)))
    print("DETAIL_EVALUATED",cat,k,flush=True)
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("dataset",choices=("visa","mvtec"))
    p.add_argument("--shots",type=int,nargs="+",required=True)
    p.add_argument("--workers",type=int,default=8)
    a=p.parse_args()
    c=np.full((64,64),.4,np.float32)
    assert all(np.max(abs(v-.4))<1e-5 for v in fields(c,c))
    assert all(np.all(v==0) for v in fields(np.zeros_like(c),c))
    jobs=[(a.dataset,c,k) for c in manifest(a.dataset)[0] for k in a.shots]
    dest=HERE/"metrics"/("detail_"+a.dataset+"_"+"-".join(map(str,a.shots)))
    dest.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        receipts=list(pool.map(score_job,jobs))
        core.save(dest/"seal.json",{str(p):core.sha(p) for p in receipts})
        rows=[r for grp in pool.map(evaluate,jobs) for r in grp]
    csv_out(dest/"per_class_seed.csv",rows)
    seeds=aggregate(rows,("dataset","k","method","seed"),PIX)
    csv_out(dest/"per_seed.csv",seeds)
    mean=aggregate(seeds,("dataset","k","method"),PIX)
    csv_out(dest/"summary.csv",mean)
    core.save(dest/"verified.json",dict(cells=len(jobs)*3,seal=core.sha(dest/"seal.json"),metrics=core.sha(dest/"summary.csv"),
                                        max_bin_delta=max(r["bin_delta"] for r in rows)))
