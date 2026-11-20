"""Compare all HiCrop and GATE draws on identical queries, calibrators, and false-positive counts."""
import csv
import importlib.util
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np
from PIL import Image

from evaluate import IMG,PIX,RUNTIME,aggregate,csv_out,f1_hist,image_stats,truth
from score import HERE,core,manifest


def compare(cat):
    home=HERE/"gate/scores"/cat
    seal=core.read(home/"complete.json")
    assert all(core.sha(home/f)==h for f,h in seal["files"].items())
    base=manifest("visa")[0][cat]
    ids=base["seeds"]["0"]["1"]["calibration"]+base["test"]
    rgb,labs=truth("visa")
    y=np.asarray([labs[n][0] for n in ids[20:]],bool)
    with np.load(home/"scores.npz") as data:
        assert data["ids"].tolist()==ids and data["shots"].tolist()==[1,2,4,8] and data["seeds"].tolist()==[0,1,2]
        gate=data["scores"]
    grids=np.load(home/"heat.npy",mmap_mode="r")[20:]
    assert grids.shape==(len(y),4,3,448,448)
    lo=grids.min(axis=(0,3,4));hi=grids.max(axis=(0,3,4))
    spec=importlib.util.spec_from_file_location("pixel_metrics",RUNTIME/"crop6_evaluate.py")
    ev=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    hist={(i,s):[ev.PixelHistogram(float(lo[i,s]),float(hi[i,s]+max((hi[i,s]-lo[i,s])*1e-6,1e-12)),b)
                        for b in (65536,131072)] for i in range(4) for s in range(3)}
    for i,n in enumerate(ids[20:]):
        gt=np.zeros((448,448),bool)
        if y[i]:
            _,p,h=labs[n]
            assert core.sha(rgb/p)==h
            with Image.open(rgb/p) as im: gt=np.asarray(im.convert("L").resize((448,448),Image.Resampling.NEAREST))>0
        _,num,_,w=ev.components(gt)
        for (j,s),pair in hist.items():
            for h in pair: h.add(grids[i,j,s],gt,w,num)
    rows=[]
    prom=HERE/"metrics/prominence_visa"
    hc_seal=core.read(prom/"seal.json")["cells"]
    for j,k in enumerate((1,2,4,8)):
        p=prom/f"{cat}_k{k}.npz"
        assert core.sha(p)==hc_seal[p.name]["scores"]
        with np.load(p) as z:
            assert z["ids"].tolist()==ids
            ours=z["scores"][:,:,z["fields"].tolist().index("guided_prominence")]
        bound=HERE/"metrics"/("boundary_visa_1-4" if k in (1,4) else "boundary_visa_2-8")
        with (bound/"per_class_seed.csv").open() as f:
            pixels={int(r["seed"]):r for r in csv.DictReader(f) if r["category"]==cat and int(r["k"])==k and r["method"]=="guided_product"}
        for s in range(3):
            ds=image_stats(y,np.stack([ours[:,s],gate[:,j,s]],axis=1))
            px=[dict(h.result(),pixel_f1_max=f1_hist(h)) for h in hist[j,s]]
            for m,stat in zip(("hicrop","gate"),ds,strict=True):
                row=dict(dataset="visa",category=cat,k=k,seed=s,method=m,**stat)
                row.update({f:float(pixels[s][f]) if m=="hicrop" else px[0][f] for f in PIX})
                row["bin_delta"]=float(pixels[s]["bin_delta"]) if m=="hicrop" else max(abs(px[0][f]-px[1][f]) for f in PIX)
                rows.append(row)
    print("GATE_EVALUATED",cat,flush=True)
    return rows


if __name__=="__main__":
    cats=list(manifest("visa")[0])
    root=HERE/"gate"
    while not all((root/"scores"/c/"complete.json").is_file() for c in cats): time.sleep(30)
    out=root/"metrics"
    out.mkdir(parents=True,exist_ok=True)
    core.save(out/"seal.json",{c:core.sha(root/"scores"/c/"complete.json") for c in cats})
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows=[r for group in pool.map(compare,cats) for r in group]
    csv_out(out/"per_class_seed.csv",rows)
    draws=aggregate(rows,("dataset","k","method","seed"),IMG+PIX)
    csv_out(out/"per_seed.csv",draws)
    mean=aggregate(draws,("dataset","k","method"),IMG+PIX)
    for rec in mean:
        group=[v for v in draws if (v["k"],v["method"])==(rec["k"],rec["method"])]
        assert len(group)==3
        rec.update({m+"_sd":float(np.std([r[m] for r in group],ddof=1)) for m in IMG+PIX})
    csv_out(out/"summary.csv",mean)
    core.save(out/"verified.json",dict(cells=144,seal=core.sha(out/"seal.json"),summary=core.sha(out/"summary.csv"),
                        max_pixel_bin_delta=max(r["bin_delta"] for r in rows)))
