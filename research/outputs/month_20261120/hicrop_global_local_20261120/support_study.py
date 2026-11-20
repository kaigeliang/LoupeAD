"""Evaluate fixed, full, and normal-reference foreground support on both benchmarks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.util
import os

import cv2
import numpy as np
from PIL import Image

from evaluate import PIX, RUNTIME, aggregate, csv_out, f1_hist, truth
from boundary import ColorGuide
from prominence import image_score
from public_evaluate import IMG, rank
from score import CROSS,HERE,SEEDS,archived_grid_paths,check_index,core,image_key,manifest,open_global
from support import grid_canvas,prior,weight

ARMS=("fixed_half","full","normal_support")


def folder(ds,c,k):
    return HERE/"support_maps"/ds/c/f"k{k}"


def produce(job):
    ds,c,k=job
    cv2.setNumThreads(1)
    spec,manifest_sha=manifest(ds)
    meta=spec[c]
    ids=meta["seeds"]["0"][str(k)]["calibration"]+meta["test"]
    refs=[meta["seeds"][str(s)][str(k)]["references"] for s in SEEDS]
    normal=HERE/"support_references"/f"{ds}.npz"
    ref_rec=core.read(normal.with_suffix(".json"))
    assert ref_rec["sha"]==core.sha(normal) and ref_rec["manifest"]==manifest_sha
    with np.load(normal) as z:
        names=z["ids"].tolist()
        masks=z["masks"]; conf=z["reliability"]
    group=[[names.index(n) for n in base] for base in refs]
    model=[(prior(masks[i]),float(conf[i].mean())) for i in group]
    rgb=RUNTIME.parent/"data" if ds=="visa" else CROSS/"mvtec/rgb"
    images=core.read(HERE/"visa_rgb_allshots.json" if ds=="visa" else CROSS/"mvtec/image_hashes.json")
    source=HERE/"predictions"/ds/c/f"k{k}"
    rec=core.read(source/"complete.json")
    assert rec["query_ids"]==ids and rec["references"]==refs
    native=[open_global(ds,c,k,s,ids,refs[s]) for s in SEEDS]
    for s,paths in enumerate(native):
        digest=hashlib.sha256()
        for p in paths:
            digest.update(p.name.encode());digest.update(bytes.fromhex(core.sha(p)))
        assert digest.hexdigest()==rec["branches"][s]
    archived=ds=="visa" and k in (1,4)
    if archived:
        roots=archived_grid_paths(k)
        indices=[check_index(p,c,ids,refs) for p in roots]
    else:
        grid=HERE/"grids"/ds/c/f"k{k}"
        index=core.read(grid/"complete.json")
        assert index["ids"]==ids and index["refs"]==refs
    prom=HERE/"metrics"/f"prominence_{ds}"/f"{c}_k{k}.npz"
    assert core.sha(prom)==core.read(prom.parent/"seal.json")["cells"][prom.name]["scores"]
    with np.load(prom) as z:
        assert z["ids"].tolist()==ids
        coarse=z["scores"][20:,:,z["fields"].tolist().index("hicrop_global")]
        original=z["scores"][20:,:,z["fields"].tolist().index("guided_prominence")]
    old=HERE/"boundaries"/ds/c/f"k{k}"
    assert core.sha(old/"heat.npy")==core.read(old/"complete.json")["heat"]
    base=np.load(old/"heat.npy",mmap_mode="r")[:,:,2]
    dest=folder(ds,c,k)
    dest.mkdir(parents=True,exist_ok=True)
    temp=dest/"heat.partial.npy"
    out=np.lib.format.open_memmap(temp,mode="w+",dtype=np.float32,shape=(len(ids)-20,3,2,448,448))
    scores=np.zeros((len(ids)-20,3,len(ARMS)),np.float64)
    upper=np.zeros((3,len(ARMS)))
    for i,n in enumerate(ids[20:]):
        assert core.sha(rgb/n)==images[n]
        with Image.open(rgb/n) as im:
            size=im.size
            guide=ColorGuide(im.convert("RGB").resize((448,448),Image.Resampling.BILINEAR))
        key=image_key(n)+".npz"
        if archived:
            taps=[]
            for path,checks in zip(roots,indices,strict=True):
                f=path/c/key
                assert core.sha(f)==checks[n]
                with np.load(f) as z:
                    assert tuple(z["wh"])==size and z["image"].item()==n
                    taps.append((z["crop"],z["keep"]))
            early,q=taps[0];late,q2=taps[1]
            assert np.array_equal(q,q2)
        else:
            assert core.sha(grid/key)==index["hashes"][n]
            with np.load(grid/key) as z:
                assert tuple(z["wh"])==size and z["image"].item()==n
                early,late,q=z["early"],z["late"],z["keep"]
        q=q.reshape(32,32)
        for s,(atlas,confidence) in enumerate(model):
            raw=grid_canvas(early[s],late[s],size)
            with np.load(native[s][i+20]) as z:
                whole=z["anomaly_map"]
            if i==0:
                w=.5+.5*cv2.resize(q.astype(np.float32),(448,448),interpolation=cv2.INTER_NEAREST)
                match=np.cbrt(guide.project(raw*w)**2*whole)
                assert np.max(np.abs(match-base[i,s]))<5e-6
            scores[i,s,0]=original[i,s]
            upper[s,0]=max(upper[s,0],float(base[i,s].max()))
            w=cv2.resize(weight(q,atlas,confidence),(448,448),interpolation=cv2.INTER_NEAREST)
            assert .5-1e-5<=w.min() and w.max()<=1.00001
            for a,field in enumerate((raw,raw*w),1):
                h=np.cbrt(guide.project(field)**2*whole)
                out[i,s,a-1]=h
                scores[i,s,a]=image_score(coarse[i,s],h)
                upper[s,a]=max(upper[s,a],float(h.max()))
    out.flush();del out
    os.replace(temp,dest/"heat.npy")
    np.savez(dest/"scores.npz",ids=ids[20:],scores=scores,methods=ARMS)
    receipt=dest/"complete.json"
    core.save(receipt,dict(upper=upper.tolist(),confidence=[m[1] for m in model],references=refs,
                 manifest=manifest_sha,normal=ref_rec["sha"],source=core.sha(__file__),
                 base=core.read(old/"complete.json")["heat"],method=core.sha(HERE/"support.py"),
                 protocol=core.sha(HERE/"support_protocol.md"),inputs=core.sha(source/"complete.json"),
                 files={n:core.sha(dest/n) for n in ("heat.npy","scores.npz")}))
    print("SUPPORT_SEALED",ds,c,k,flush=True)
    return receipt


def evaluate(job):
    ds,c,k=job
    dest=folder(ds,c,k)
    rec=core.read(dest/"complete.json")
    assert all(core.sha(dest/f)==v for f,v in rec["files"].items())
    src=HERE/"boundaries"/ds/c/f"k{k}"/"heat.npy"
    assert core.sha(src)==rec["base"]
    old=np.load(src,mmap_mode="r")[:,:,2]
    new=np.load(dest/"heat.npy",mmap_mode="r")
    with np.load(dest/"scores.npz") as z:
        assert tuple(z["methods"])==ARMS
        ids=z["ids"].tolist();scores=z["scores"]
    rgb,labels=truth(ds)
    y=np.asarray([labels[n][0] for n in ids],bool)
    stats=[rank(y,scores[:,s]) for s in SEEDS]
    mod=importlib.util.spec_from_file_location("pixel_evaluator",RUNTIME/"crop6_evaluate.py")
    ev=importlib.util.module_from_spec(mod);mod.loader.exec_module(ev)
    hist={(s,a):[ev.PixelHistogram(0.,rec["upper"][s][a]*1.0001+1e-8,b) for b in (65536,131072)]
          for s in SEEDS for a in range(len(ARMS))}
    for i,n in enumerate(ids):
        gt=np.zeros((448,448),bool)
        if y[i]:
            _,p,digest=labels[n]
            assert core.sha(rgb/p)==digest
            with Image.open(rgb/p) as im:gt=np.asarray(im.convert("L").resize((448,448),Image.Resampling.NEAREST))>0
        _,num,_,w=ev.components(gt)
        for (s,a),pair in hist.items():
            field=old[i,s] if a==0 else new[i,s,a-1]
            for h in pair:h.add(field,gt,w,num)
    rows=[]
    for (s,a),pair in hist.items():
        px=[dict(h.result(),pixel_f1_max=f1_hist(h)) for h in pair]
        rows.append(dict(dataset=ds,category=c,k=k,seed=s,method=ARMS[a],**stats[s][a],
                         **{m:px[0][m] for m in PIX},confidence=rec["confidence"][s],
                         bin_delta=max(abs(px[0][m]-px[1][m]) for m in PIX)))
    print("SUPPORT_EVALUATED",ds,c,k,flush=True)
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--shots",nargs="+",type=int,required=True)
    p.add_argument("--workers",type=int,default=8)
    a=p.parse_args()
    out=HERE/"metrics"/("normal_support_"+"-".join(map(str,a.shots)))
    out.mkdir(parents=True,exist_ok=True)
    jobs=[(ds,c,k) for ds in ("visa","mvtec") for c in manifest(ds)[0] for k in a.shots]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        receipts=list(pool.map(produce,jobs))
        core.save(out/"seal.json",{str(path.relative_to(HERE)):core.sha(path) for path in receipts})
        rows=[r for group in pool.map(evaluate,jobs) for r in group]
    csv_out(out/"per_class_seed.csv",rows)
    draws=aggregate(rows,("dataset","k","method","seed"),IMG+PIX)
    csv_out(out/"per_seed.csv",draws)
    csv_out(out/"summary.csv",aggregate(draws,("dataset","k","method"),IMG+PIX))
    core.save(out/"verified.json",dict(cells=len(jobs)*3,seal=core.sha(out/"seal.json"),
              summary=core.sha(out/"summary.csv"),max_bin_delta=max(r["bin_delta"] for r in rows)))
