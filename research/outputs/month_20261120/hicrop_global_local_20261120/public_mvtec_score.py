"""Independent public MVTec transfer of HiCrop's separate image and localization outputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import os
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image

from evaluate import PIX,RUNTIME,aggregate,csv_out,f1_hist,truth
from public_evaluate import FUSE_SHA,IMG,module,rank
from score import CROSS,HERE,core
from boundary import ColorGuide,maps
from prominence import image_score
from readout import combine
from support import grid_canvas


ROOT=HERE/"public_mvtec"
RGB=CROSS/"mvtec/rgb"
ARMS=("whole_subspace","whole_verdict","hicrop","hicrop_image_verdict","hicrop_full_verdict")
MAP=(0,1,2,2,3)


def routes():
    import torch
    from local_branch import native
    from fallback import full_support,normal_confidence
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    spec=core.read(ROOT/"manifest.json")
    model,_,_,weight=native.load_models("v2")
    result={};scores={}
    with torch.inference_mode():
        for cat,m in spec["classes"].items():
            for cell in m["cells"]:
                for n in cell["references"]:
                    assert n not in m["test"] and core.sha(RGB/n)==m["sha256"][n]
                    if n not in scores:
                        with Image.open(RGB/n) as im:scores[n]=normal_confidence(model,im)
                conf=[scores[n] for n in cell["references"]]
                key=f"{cat}/{cell['k']}/{cell['seed']}"
                result[key]=dict(references=cell["references"],reliability=conf,full=full_support(conf))
    assert len(result)==135
    core.save(ROOT/"routes.json",dict(draws=result,weights=weight,normal_images=len(scores),normal_sha=core.sha(HERE/"fallback.py"),
              manifest=core.sha(ROOT/"manifest.json"),source=core.sha(__file__),protocol=core.sha(HERE/"public_mvtec_protocol.md")))
    print("PUBLIC_MVTEC_ROUTED",sum(r["full"] for r in result.values()),len(result),flush=True)


def produce(cat):
    from global_transfer import post_process_map
    cv2.setNumThreads(1)
    manifest=core.read(ROOT/"manifest.json")
    m=manifest["classes"][cat]
    cells=m["cells"];ids=m["test"]
    mh=core.sha(ROOT/"manifest.json")
    assert manifest["protocol"]==core.sha(HERE/"public_mvtec_protocol.md")
    routes=core.read(ROOT/"routes.json")
    assert routes["manifest"]==mh
    fusion=HERE/"public/author/fuse.py"
    assert core.sha(fusion)==FUSE_SHA
    author=module("verdict_fuse",fusion)
    branches={};sources={}
    for arm in ("local","whole"):
        path=ROOT/"branches"/arm/f"{cat}.npz"
        rec=core.read(path.with_suffix(".json"))
        assert rec["identity"]["manifest"]==mh and rec["cells"]==cells and rec["scores"]==core.sha(path)
        assert rec["identity"]["source"]==core.sha(HERE/"public_branches.py")
        with np.load(path) as data:
            assert data["ids"].tolist()==ids
            branches[arm]={n:data[n] for n in data.files if n!="ids"}
        sources[arm]=rec["scores"]
    local,whole=branches["local"],branches["whole"]
    decisions=[];which=[]
    for v in cells:
        key=f"{cat}/{v['k']}/{v['seed']}"
        route=routes["draws"][key]
        assert route["references"]==v["references"]
        which.append(route["full"])
        path=ROOT/"decisions"/(key.replace("/","_k",1).replace("/","_s")+".npz")
        assert core.sha(path)==v["decisions"]
        with np.load(path) as d:
            assert d["ids"].tolist()==ids and set(d.files)=={"ids","z_free","z_ref","boxes","logits"}
            decisions.append({n:d[n] for n in d.files if n!="ids"})
    dest=ROOT/"predictions"/cat
    dest.mkdir(parents=True,exist_ok=True)
    receipt=dest/"complete.json"
    ident=dict(manifest=mh,protocol=manifest["protocol"],routes=core.sha(ROOT/"routes.json"),inputs=sources,
               predict=core.sha(__file__),fusion=FUSE_SHA)
    if receipt.exists():
        assert core.read(receipt)["identity"]==ident
        return receipt
    temp=dest/"heat.partial.npy"
    arr=np.lib.format.open_memmap(temp,mode="w+",dtype=np.float32,shape=(len(ids),len(cells),4,448,448))
    upper=np.zeros((len(cells),4),np.float64)
    vals=np.empty((len(ids),len(cells),len(ARMS)),np.float64)
    for i,n in enumerate(ids):
        assert core.sha(RGB/n)==m["sha256"][n]
        with Image.open(RGB/n) as im:
            size=im.size
            guide=ColorGuide(im.convert("RGB").resize((448,448),Image.Resampling.BILINEAR))
        assert tuple(local["wh"][i])==size
        for j,d in enumerate(decisions):
            g=cv2.resize(post_process_map(whole["field"][i,j],672),(448,448),interpolation=cv2.INTER_LINEAR)
            gs=float(whole["image_score"][i,j])
            early,late=local["grid"][i,j];keep=local["keep"][i]
            _,raw=combine(early,late,size,keep,g,gs)
            fixed=maps(early,late,size,keep,guide,g)[2]
            hs=image_score(raw[0],fixed)
            if which[j]:
                dense=guide.project(grid_canvas(early,late,size))
                h=np.cbrt(dense**2*g)
            else:
                h=fixed
            z=(d["z_free"][i]+d["z_ref"][i])*.5
            w=author.window_weights(d["boxes"][i],d["logits"][i],h.shape,gamma=.25)
            gated=author.gate_score(hs,z,.5)
            vals[i,j]=(gs,author.gate_score(gs,z,.5),hs,gated,gated)
            fields=np.stack((g,g*w,h,h*w))
            assert np.isfinite(fields).all() and fields.min()>=0
            upper[j]=np.maximum(upper[j],fields.max((1,2)))
            arr[i,j]=fields
    assert np.isfinite(vals).all()
    arr.flush();del arr
    os.replace(temp,dest/"heat.npy")
    np.savez(dest/"scores.npz",ids=ids,methods=ARMS,scores=vals)
    core.save(receipt,dict(identity=ident,cells=cells,upper=upper.tolist(),full=which,
              files={n:core.sha(dest/n) for n in ("scores.npz","heat.npy")}))
    print("PUBLIC_MVTEC_SEALED",cat,flush=True)
    return receipt


def evaluate(cat):
    dest=ROOT/"predictions"/cat
    rec=core.read(dest/"complete.json")
    assert all(core.sha(dest/n)==h for n,h in rec["files"].items())
    rows=[]
    with np.load(dest/"scores.npz") as z:ids=z["ids"].tolist();scores=z["scores"]
    rgb,labels=truth("mvtec")
    y=np.asarray([labels[n][0] for n in ids],bool)
    maps=np.load(dest/"heat.npy",mmap_mode="r")
    ev=module("pixel_eval",RUNTIME/"crop6_evaluate.py")
    hist={(j,a):[ev.PixelHistogram(0.,rec["upper"][j][a]*1.0001+1e-8,b) for b in (65536,131072)]
          for j in range(len(rec["cells"])) for a in range(4)}
    for i,n in enumerate(ids):
        gt=np.zeros((448,448),bool)
        if y[i]:
            _,p,sha=labels[n]
            assert core.sha(rgb/p)==sha
            with Image.open(rgb/p) as im:gt=np.asarray(im.convert("L").resize((448,448),Image.Resampling.NEAREST))>0
        _,num,_,w=ev.components(gt)
        for (j,a),pair in hist.items():
            for h in pair:h.add(maps[i,j,a],gt,w,num)
    for j,cell in enumerate(rec["cells"]):
        image=rank(y,scores[:,j])
        for a,name in enumerate(ARMS):
            px=[dict(h.result(),pixel_f1_max=f1_hist(h)) for h in hist[j,MAP[a]]]
            rows.append(dict(dataset="mvtec",category=cat,k=cell["k"],seed=cell["seed"],method=name,
                       **image[a],**{f:px[0][f] for f in PIX},full_support=rec["full"][j],
                       bin_delta=max(abs(px[0][f]-px[1][f]) for f in PIX)))
    print("PUBLIC_MVTEC_EVALUATED",cat,flush=True)
    return rows


def finish(workers):
    cats=list(core.read(ROOT/"manifest.json")["classes"])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while True:
            left=[c for c in cats if not (ROOT/"predictions"/c/"complete.json").is_file()]
            if not left:break
            ready=[c for c in left if (ROOT/"routes.json").is_file() and
                   all((ROOT/"branches"/b/f"{c}.json").is_file() for b in ("local","whole"))]
            if ready:list(pool.map(produce,ready))
            else:time.sleep(20)
        out=ROOT/"metrics";out.mkdir(exist_ok=True)
        core.save(out/"seal.json",{c:core.sha(ROOT/"predictions"/c/"complete.json") for c in cats})
        rows=[r for group in pool.map(evaluate,cats) for r in group]
    csv_out(out/"per_class_seed.csv",rows)
    seeds=aggregate(rows,("dataset","k","method","seed"),IMG+PIX)
    csv_out(out/"per_seed.csv",seeds)
    csv_out(out/"summary.csv",aggregate(seeds,("dataset","k","method"),IMG+PIX))
    core.save(out/"verified.json",dict(cells=len(rows)//len(ARMS),classes=len(cats),source=core.sha(__file__),
              max_bin_delta=max(r["bin_delta"] for r in rows),seal=core.sha(out/"seal.json"),summary=core.sha(out/"summary.csv")))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("routes","finish"))
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    if a.action=="routes":routes()
    else:finish(a.workers)
