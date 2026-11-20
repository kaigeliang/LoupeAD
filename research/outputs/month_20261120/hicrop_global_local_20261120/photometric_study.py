"""Replay fixed HiCrop with reference-calibrated photometric gains."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import os

import cv2
import numpy as np
from PIL import Image

from evaluate import PIX, RUNTIME, aggregate, csv_out, f1_hist, truth
from photometric import counts, descriptor, fit, gain
from prominence import image_score
from public_evaluate import IMG, rank
from score import CROSS, HERE, SEEDS, core, manifest


ARMS = ("current", "marginal_colour", "conditional_colour")


def location(ds,c,k):
    return HERE / "photometry" / ds / c / f"k{k}"


def produce(job):
    ds,c,k = job
    cv2.setNumThreads(1)
    meta = manifest(ds)[0][c]
    refs = [meta["seeds"][str(s)][str(k)]["references"] for s in SEEDS]
    ids = meta["test"]
    rgb = RUNTIME.parent/"data" if ds=="visa" else CROSS/"mvtec/rgb"
    audit = core.read(HERE/"visa_rgb_allshots.json" if ds=="visa" else CROSS/"mvtec/image_hashes.json")
    def image(n):
        assert core.sha(rgb/n)==audit[n]
        with Image.open(rgb/n) as src:
            return np.asarray(src.convert("RGB").resize((448,448),Image.Resampling.BILINEAR))

    src = HERE/"boundaries"/ds/c/f"k{k}"
    b = core.read(src/"complete.json")
    assert b["heat"]==core.sha(src/"heat.npy")
    heat = np.load(src/"heat.npy",mmap_mode="r")[:,:,2]
    path = HERE/"metrics"/f"prominence_{ds}"/f"{c}_k{k}.npz"
    assert core.read(path.parent/"seal.json")["cells"][path.name]["scores"] == core.sha(path)
    with np.load(path) as z:
        assert z["ids"].tolist()[20:]==ids
        current = z["scores"][20:,:,z["fields"].tolist().index("guided_prominence")]
        coarse = z["scores"][20:,:,z["fields"].tolist().index("hicrop_global")]
    normal = {n:counts(image(n)) for group in refs for n in set(group)}
    assert not set(normal).intersection(ids)
    models = [fit([normal[n] for n in group]) for group in refs]
    out = location(ds,c,k)
    out.mkdir(parents=True,exist_ok=True)
    temp = out/"percentiles.partial.npy"
    store = np.lib.format.open_memmap(temp,mode="w+",dtype=np.int8,shape=(len(ids),3,2,448,448))
    scores = np.empty((len(ids),3,3),np.float64)
    upper = np.zeros((3,3))
    for i,n in enumerate(ids):
        context, idx = descriptor(image(n))
        for s,(marginal,conditional) in enumerate(models):
            h = heat[i,s]
            assert abs(image_score(coarse[i,s],h)-current[i,s]) < 1e-9
            scores[i,s,0]=current[i,s]
            upper[s,0]=max(upper[s,0],float(h.max()))
            for a,q in enumerate((marginal[idx],conditional[context,idx])):
                store[i,s,a]=q
                refined=h*gain(q)
                scores[i,s,a+1]=image_score(coarse[i,s],refined)
                upper[s,a+1]=max(upper[s,a+1],float(refined.max()))
    store.flush()
    del store
    os.replace(temp,out/"percentiles.npy")
    np.savez(out/"scores.npz",ids=ids,scores=scores,methods=ARMS)
    receipt = out/"complete.json"
    core.save(receipt,dict(upper=upper.tolist(),references=refs,boundary=b["heat"],main_scores=core.sha(path),
              method=core.sha(HERE/"photometric.py"),source=core.sha(__file__),protocol=core.sha(HERE/"photometric_protocol.md"),
              files={f:core.sha(out/f) for f in ("scores.npz","percentiles.npy")}))
    print("PHOTOMETRIC_SEALED",ds,c,k,flush=True)
    return receipt


def evaluate(job):
    ds,c,k = job
    out = location(ds,c,k)
    rec = core.read(out/"complete.json")
    assert all(core.sha(out/f)==v for f,v in rec["files"].items())
    q = np.load(out/"percentiles.npy",mmap_mode="r")
    prior = HERE/"boundaries"/ds/c/f"k{k}"/"heat.npy"
    assert core.sha(prior)==rec["boundary"]
    heat=np.load(prior,mmap_mode="r")[:,:,2]
    with np.load(out/"scores.npz") as z:
        assert tuple(z["methods"])==ARMS
        ids=z["ids"].tolist()
        scores=z["scores"]
    rgb, labels=truth(ds)
    y=np.asarray([labels[n][0] for n in ids],bool)
    image=[rank(y,scores[:,s]) for s in SEEDS]
    spec=importlib.util.spec_from_file_location("pixel_evaluator",RUNTIME/"crop6_evaluate.py")
    ev=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    hist={(s,a):[ev.PixelHistogram(0.,rec["upper"][s][a]*1.0001+1e-8,b) for b in (65536,131072)]
          for s in SEEDS for a in range(len(ARMS))}
    for i,n in enumerate(ids):
        gt=np.zeros((448,448),bool)
        if y[i]:
            _,path,h=labels[n]
            assert core.sha(rgb/path)==h
            with Image.open(rgb/path) as im:
                gt=np.asarray(im.convert("L").resize((448,448),Image.Resampling.NEAREST))>0
        _,num,_,weights=ev.components(gt)
        for (s,a),pair in hist.items():
            field=heat[i,s] if a==0 else heat[i,s]*gain(q[i,s,a-1])
            for h in pair:
                h.add(field,gt,weights,num)
    rows=[]
    for (s,a),pair in hist.items():
        px=[dict(h.result(),pixel_f1_max=f1_hist(h)) for h in pair]
        rows.append(dict(dataset=ds,category=c,k=k,seed=s,method=ARMS[a],**image[s][a],
                         **{m:px[0][m] for m in PIX},bin_delta=max(abs(px[0][m]-px[1][m]) for m in PIX)))
    print("PHOTOMETRIC_EVALUATED",ds,c,k,flush=True)
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("dataset",choices=("visa","mvtec"))
    p.add_argument("--shots",nargs="+",type=int,required=True)
    p.add_argument("--workers",type=int,default=6)
    a=p.parse_args()
    out=HERE/"metrics"/("photometric_"+a.dataset+"_"+"-".join(map(str,a.shots)))
    out.mkdir(parents=True,exist_ok=True)
    jobs=[(a.dataset,c,k) for c in manifest(a.dataset)[0] for k in a.shots]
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
