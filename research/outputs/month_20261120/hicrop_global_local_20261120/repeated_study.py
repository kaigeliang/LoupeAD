"""Compare self-similar component readouts with the fixed two-encoder model."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import os

import cv2
import numpy as np
from PIL import Image

from evaluate import PIX,RUNTIME,aggregate,csv_out,f1_hist,truth
from public_evaluate import rank
from score import HERE,core,manifest
from prominence import image_score
from repeated import maps,setup

ARMS=("current","instance_scalar","instance_aligned")
IM=("image_auroc","image_ap","image_f1_max","matched_recall","matched_fpr")


def produce(job):
    cat,k=job
    cv2.setNumThreads(1)
    ids=manifest("visa")[0][cat]["test"]
    src=HERE/"boundaries/visa"/cat/f"k{k}"
    assert core.sha(src/"heat.npy")==core.read(src/"complete.json")["heat"]
    old=np.load(src/"heat.npy",mmap_mode="r")[:,:,2]
    prom=HERE/"metrics/prominence_visa"
    p=prom/f"{cat}_k{k}.npz"
    assert core.sha(p)==core.read(prom/"seal.json")["cells"][p.name]["scores"]
    with np.load(p) as z:
        assert z["ids"].tolist()[20:]==ids
        base=z["scores"][20:,:,z["fields"].tolist().index("hicrop_global")]
        primary=z["scores"][20:,:,z["fields"].tolist().index("guided_prominence")]
    audit=core.read(HERE/"visa_rgb_allshots.json")
    dest=HERE/"repeats"/cat/f"k{k}"
    dest.mkdir(parents=True,exist_ok=True)
    changes=[]
    for i,n in enumerate(ids):
        rgb=RUNTIME.parent/"data"/n
        assert core.sha(rgb)==audit[n]
        with Image.open(rgb) as im:
            parts,links=setup(np.asarray(im.convert("RGB").resize((448,448),Image.Resampling.BILINEAR)))
        if parts:changes.append((i,parts,links))
    temp=dest/"heat.tmp.npy"
    fields=np.lib.format.open_memmap(temp,mode="w+",dtype=np.float32,shape=(len(changes),3,2,448,448))
    scores=np.repeat(primary[:,:,None],3,axis=2)
    for j,(i,parts,links) in enumerate(changes):
        for s in (0,1,2):
            h=old[i,s]
            assert abs(image_score(base[i,s],h)-primary[i,s])<1e-9
            res=maps(h,parts,links)
            for a,v in enumerate(res,1):
                assert np.isfinite(v).all() and (v>=0).all()
                fields[j,s,a-1]=v
                scores[i,s,a]=image_score(base[i,s],v)
    fields.flush()
    del fields
    os.replace(temp,dest/"heat.npy")
    np.savez(dest/"scores.npz",scores=scores,ids=ids,fields=ARMS,indices=[i for i,_,_ in changes])
    receipt=dest/"complete.json"
    core.save(receipt,dict(inputs=[core.sha(src/"complete.json"),core.sha(p)],method=core.sha(HERE/"repeated.py"),
                          protocol=core.sha(HERE/"repeated_protocol.md"),source=core.sha(__file__),images=len(ids),
                          enabled=len(changes),files={n:core.sha(dest/n) for n in ("heat.npy","scores.npz")}))
    print("REPEAT_SEALED",cat,k,len(changes),len(ids),flush=True)
    return receipt


def evaluate(job):
    cat,k=job
    dest=HERE/"repeats"/cat/f"k{k}"
    rec=core.read(dest/"complete.json")
    assert all(core.sha(dest/n)==v for n,v in rec["files"].items())
    with np.load(dest/"scores.npz") as z:
        ids=z["ids"].tolist(); scores=z["scores"]; changed={i:j for j,i in enumerate(z["indices"].tolist())}
    rgb,labels=truth("visa")
    y=np.array([labels[n][0] for n in ids],bool)
    stats=[rank(y,scores[:,s]) for s in range(3)]
    path=HERE/"boundaries/visa"/cat/f"k{k}"
    old=np.load(path/"heat.npy",mmap_mode="r")[:,:,2]
    new=np.load(dest/"heat.npy",mmap_mode="r")
    assert old.shape==(len(ids),3,448,448) and new.shape==(len(changed),3,2,448,448)
    hi=float(old.max())
    if len(changed):hi=max(hi,float(new.max()))
    evspec=importlib.util.spec_from_file_location("pixel_evaluator",RUNTIME/"crop6_evaluate.py")
    ev=importlib.util.module_from_spec(evspec);evspec.loader.exec_module(ev)
    hist={(s,a):[ev.PixelHistogram(0.,hi*1.0001+1e-8,b) for b in (65536,131072)] for s in range(3) for a in range(3)}
    for i,n in enumerate(ids):
        gt=np.zeros((448,448),bool)
        if y[i]:
            _,p,sha=labels[n]
            assert core.sha(rgb/p)==sha
            with Image.open(rgb/p) as im:gt=np.asarray(im.convert("L").resize((448,448),Image.Resampling.NEAREST))>0
        _,count,_,w=ev.components(gt)
        for (s,a),pair in hist.items():
            field=new[changed[i],s,a-1] if a and i in changed else old[i,s]
            for h in pair:h.add(field,gt,w,count)
    rows=[]
    for (s,a),pair in hist.items():
        px=[dict(h.result(),pixel_f1_max=f1_hist(h)) for h in pair]
        rows.append(dict(dataset="visa",category=cat,k=k,seed=s,method=ARMS[a],**stats[s][a],**{m:px[0][m] for m in PIX},
                        enabled=len(changed),queries=len(ids),bin_delta=max(abs(px[0][f]-px[1][f]) for f in PIX)))
    print("REPEAT_EVALUATED",cat,k,flush=True)
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--shots",nargs="+",type=int,default=[1,4])
    p.add_argument("--workers",type=int,default=8)
    a=p.parse_args()
    jobs=[(c,k) for c in manifest("visa")[0] for k in a.shots]
    out=HERE/"metrics"/("repeat_visa_"+"-".join(map(str,a.shots)))
    out.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        receipts=list(pool.map(produce,jobs))
        core.save(out/"seal.json",{str(p.relative_to(HERE)):core.sha(p) for p in receipts})
        rows=[r for pack in pool.map(evaluate,jobs) for r in pack]
    csv_out(out/"per_class_seed.csv",rows)
    seeds=aggregate(rows,("dataset","k","method","seed"),IM+PIX)
    csv_out(out/"per_seed.csv",seeds)
    avg=aggregate(seeds,("dataset","k","method"),IM+PIX)
    csv_out(out/"summary.csv",avg)
    core.save(out/"verified.json",dict(cells=len(jobs)*3,seal=core.sha(out/"seal.json"),max_bin_delta=max(x["bin_delta"] for x in rows)))
