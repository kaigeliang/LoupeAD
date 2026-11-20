"""Evaluate restoration of local responses only where foreground is missing from a query."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from evaluate import PIX,RUNTIME,aggregate,csv_out,f1_hist,truth
from public_evaluate import module
from score import HERE,SEEDS,archived_grid_paths,check_index,core,image_key,manifest
from support import prior
from support_study import produce as full_maps


ARMS=("normal_fallback","missing_part","shifted_atlas")


def weights(query,atlas,conf):
    q=np.asarray(query,np.float32).reshape(32,32)
    union=np.maximum(q,atlas).sum()
    j=float(np.minimum(q,atlas).sum()/union) if union else 0.
    return (1.-q)*np.maximum(2.*atlas-1.,0.)*np.float32(conf*j)


def prepare(job):
    ds,c,k,out=job
    cv2.setNumThreads(1)
    meta,mh=manifest(ds)
    m=meta[c]
    refs=[m["seeds"][str(s)][str(k)]["references"] for s in SEEDS]
    test=m["test"];ids=m["seeds"]["0"][str(k)]["calibration"]+test
    nf=HERE/"support_references"/(ds+".npz")
    nr=core.read(nf.with_suffix(".json"))
    assert core.sha(nf)==nr["sha"] and mh==nr["manifest"]
    with np.load(nf) as d:
        names=d["ids"].tolist();masks=d["masks"];conf=d["reliability"]
    groups=[[names.index(n) for n in g] for g in refs]
    atlas=[prior(masks[g]) for g in groups]
    levels=[float(np.mean(conf[g])) for g in groups]
    fixed=HERE/"boundaries"/ds/c/f"k{k}"
    full=HERE/"support_maps"/ds/c/f"k{k}"
    if not (full/"complete.json").exists():full_maps((ds,c,k))
    fr=core.read(full/"complete.json")
    assert core.sha(fixed/"heat.npy")==core.read(fixed/"complete.json")["heat"]
    assert core.sha(full/"heat.npy")==fr["files"]["heat.npy"] and refs==fr["references"]
    if ds=="visa" and k in (1,4):
        first=archived_grid_paths(k)[0]
        hashes=check_index(first,c,ids,refs)
        path=first/c
    else:
        path=HERE/"grids"/ds/c/f"k{k}"
        index=core.read(path/"complete.json")
        assert index["refs"]==refs and index["ids"]==ids
        hashes=index["hashes"]
    maps=np.zeros((len(test),3,2,32,32),np.float32)
    for i,n in enumerate(test):
        f=path/(image_key(n)+".npz")
        assert core.sha(f)==hashes[n]
        with np.load(f) as d:
            assert d["image"].item()==n
            q=d["keep"]
        for s,a in enumerate(atlas):
            if levels[s]>=.25:
                maps[i,s,0]=weights(q,a,levels[s])
                maps[i,s,1]=weights(q,np.roll(a,(16,16),axis=(0,1)),levels[s])
    assert np.isfinite(maps).all() and maps.min()>=0 and maps.max()<=1.00001
    dest=out/f"{ds}_{c}_k{k}.npz"
    np.savez_compressed(dest,ids=test,weights=maps)
    return dict(dataset=ds,category=c,k=k,source=core.sha(nf),manifest=mh,refs=refs,levels=levels,
                fixed=core.sha(fixed/"complete.json"),full=core.sha(full/"complete.json"),weights=core.sha(dest))


def evaluate(task):
    rec,out=task
    cv2.setNumThreads(1)
    ds,c,k=rec["dataset"],rec["category"],rec["k"]
    fx=HERE/"boundaries"/ds/c/f"k{k}";fu=HERE/"support_maps"/ds/c/f"k{k}"
    assert core.sha(fx/"complete.json")==rec["fixed"] and core.sha(fu/"complete.json")==rec["full"]
    standard=np.load(fx/"heat.npy",mmap_mode="r")[:,:,2]
    dense=np.load(fu/"heat.npy",mmap_mode="r")[:,:,0]
    src=out/f"{ds}_{c}_k{k}.npz"
    assert core.sha(src)==rec["weights"]
    with np.load(src) as d:ids=d["ids"].tolist();fields=d["weights"]
    rgb,labels=truth(ds)
    px=module("histogram",RUNTIME/"crop6_evaluate.py")
    hi=np.maximum(standard.max((0,2,3)),dense.max((0,2,3)))*1.0001+1e-8
    hist={(s,a):[px.PixelHistogram(0.,float(hi[s]),n) for n in (65536,131072)] for s in SEEDS for a in range(3)}
    for i,n in enumerate(ids):
        gt=np.zeros((448,448),bool)
        if labels[n][0]:
            _,p,h=labels[n];assert core.sha(rgb/p)==h
            with Image.open(rgb/p) as im:gt=np.asarray(im.convert("L").resize((448,448),Image.Resampling.NEAREST))>0
        _,count,_,w=px.components(gt)
        for s in SEEDS:
            h0=dense[i,s] if rec["levels"][s]<.25 else standard[i,s]
            residual=np.maximum(dense[i,s]-h0,0.)
            for a in range(3):
                field=h0 if a==0 else h0+cv2.resize(fields[i,s,a-1],(448,448),interpolation=cv2.INTER_LINEAR)*residual
                for h in hist[s,a]:h.add(field,gt,w,count)
    with (HERE/"metrics/fallback/per_class_seed.csv").open() as f:
        baseline={int(r["seed"]):r for r in csv.DictReader(f) if (r["dataset"],r["category"],r["k"],r["method"])==(ds,c,str(k),ARMS[0])}
    rows=[]
    for (s,a),pair in hist.items():
        low,high=[dict(h.result(),pixel_f1_max=f1_hist(h)) for h in pair]
        if a==0:assert max(abs(float(baseline[s][m])-low[m]) for m in PIX)<.001
        rows.append(dict(dataset=ds,category=c,k=k,seed=s,method=ARMS[a],**{m:low[m] for m in PIX},
                         bin_delta=max(abs(low[m]-high[m]) for m in PIX)))
    print("MISSING_PART_EVALUATED",ds,c,k,flush=True)
    return rows


def main(shots,workers):
    out=HERE/"metrics"/("missing_part_"+"-".join(map(str,shots)))
    out.mkdir(parents=True,exist_ok=True)
    tasks=[(ds,c,k,out) for ds in ("visa","mvtec") for c in sorted(manifest(ds)[0]) for k in shots]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        recs=list(pool.map(prepare,tasks))
        core.save(out/"seal.json",dict(protocol=core.sha(HERE/"missing_part_protocol.md"),source=core.sha(__file__),records=recs))
        rows=[r for group in pool.map(evaluate,[(rec,out) for rec in recs]) for r in group]
    seeds=aggregate(rows,("dataset","k","method","seed"),PIX)
    mean=aggregate(seeds,("dataset","k","method"),PIX)
    for name,x in (("per_class_seed",rows),("per_seed",seeds),("summary",mean)):
        csv_out(out/(name+".csv"),x)
    by={(r["dataset"],r["k"],r["method"]):r for r in mean}
    fine=aggregate([dict(r,bin_delta=float(r["bin_delta"])) for r in rows],("dataset","k","method"),("bin_delta",))
    tol={(r["dataset"],r["k"],r["method"]):r["bin_delta"] for r in fine}
    advance=all(by[ds,k,ARMS[1]][m]+tol[ds,k,ARMS[1]]+tol[ds,k,ARMS[0]]>=by[ds,k,ARMS[0]][m]
                for ds in ("visa","mvtec") for k in shots for m in PIX) and all(
                by["mvtec",k,ARMS[1]][m]>max(by["mvtec",k,ARMS[0]][m],by["mvtec",k,ARMS[2]][m])
                for k in shots for m in ("pixel_ap","aupro_030"))
    core.save(out/"verified.json",dict(cells=len(recs)*3,advance=advance,summary=core.sha(out/"summary.csv"),
              seal=core.sha(out/"seal.json"),max_bin_delta=max(r["bin_delta"] for r in rows)))
    print("MISSING_PART_RESULT",shots,advance,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shots",nargs="+",type=int,default=[1,4])
    p.add_argument("--workers",type=int,default=8)
    a=p.parse_args()
    main(a.shots,a.workers)
