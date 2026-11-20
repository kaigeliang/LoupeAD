"""Produce the fixed HiCrop RGB outputs on the extra published-sampler draws."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image

from boundary import ColorGuide,maps
from fallback import full_support,normal_confidence
from global_transfer import post_process_map
from prominence import image_score
from readout import combine
from score import HERE,core
from support import grid_canvas


EXT=HERE/"extension"
RGB=HERE.parent/"hiad_course_20261117/data"


def routes():
    import torch
    from local_branch import native
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model,_,_,wh=native.load_models("v2")
    meta=core.read(EXT/"manifest.json")["classes"]
    by_name={}
    by_cat={}
    with torch.inference_mode():
        for c,m in meta.items():
            rows=[]
            for cell in m["cells"]:
                for n in cell["references"]:
                    if n not in by_name:
                        assert core.sha(RGB/n)==m["sha256"][n]
                        with Image.open(RGB/n) as im:
                            by_name[n]=normal_confidence(model,im)
                r=[by_name[n] for n in cell["references"]]
                rows.append(dict(k=cell["k"],seed=cell["seed"],references=cell["references"],confidence=r,full=full_support(r)))
            by_cat[c]=rows
    core.save(EXT/"routes.json",dict(manifest=core.sha(EXT/"manifest.json"),weights=wh,classes=by_cat,normals=len(by_name)))


def produce(c):
    cv2.setNumThreads(1)
    mf=EXT/"manifest.json"
    meta=core.read(mf)["classes"][c]
    route=core.read(EXT/"routes.json")
    assert route["manifest"]==core.sha(mf)
    dest=EXT/"predictions"/c
    dest.mkdir(parents=True,exist_ok=True)
    branches={}
    stamp=dict(manifest=core.sha(mf),routes=core.sha(EXT/"routes.json"),code=core.sha(__file__),sources={})
    for name in ("whole","local"):
        path=EXT/"branches"/name/(c+".npz")
        rec=core.read(path.with_suffix(".json"))
        assert rec["identity"]["manifest"]==stamp["manifest"] and rec["cells"]==meta["cells"]
        assert rec["scores"]==core.sha(path)
        stamp["sources"][name]=rec["scores"]
        with np.load(path) as d:
            assert d["ids"].tolist()==meta["test"]
            branches[name]={key:d[key] for key in d.files if key!="ids"}
    if (dest/"complete.json").is_file():
        assert core.read(dest/"complete.json")["identity"]==stamp
        return
    local,whole=branches["local"],branches["whole"]
    n=len(meta["test"]);g=len(meta["cells"])
    h=np.lib.format.open_memmap(dest/"heat.partial.npy",mode="w+",dtype=np.float32,shape=(n,g,448,448))
    vals=np.empty((n,g),np.float64)
    for i,name in enumerate(meta["test"]):
        assert core.sha(RGB/name)==meta["sha256"][name]
        with Image.open(RGB/name) as im:
            size=im.size
            guide=ColorGuide(np.asarray(im.convert("RGB").resize((448,448),Image.Resampling.BILINEAR)))
        assert tuple(local["wh"][i])==size
        for j,cell in enumerate(meta["cells"]):
            r=route["classes"][c][j]
            assert (r["k"],r["seed"],r["references"])==(cell["k"],cell["seed"],cell["references"])
            early,late=local["grid"][i,j];keep=local["keep"][i]
            gm=cv2.resize(post_process_map(whole["field"][i,j],672),(448,448),interpolation=cv2.INTER_LINEAR)
            _,score=combine(early,late,size,keep,gm,float(whole["image_score"][i,j]))
            fixed=maps(early,late,size,keep,guide,gm)[2]
            vals[i,j]=image_score(score[0],fixed)
            heat=np.cbrt(guide.project(grid_canvas(early,late,size))**2*gm) if r["full"] else fixed
            assert np.isfinite(heat).all()
            h[i,j]=heat
    assert np.isfinite(vals).all()
    h.flush();del h
    os.replace(dest/"heat.partial.npy",dest/"heat.npy")
    np.savez(dest/"scores.npz",ids=meta["test"],scores=vals)
    core.save(dest/"complete.json",dict(identity=stamp,cells=meta["cells"],files={v:core.sha(dest/v) for v in ("heat.npy","scores.npz")}))
    print("EXTENSION_VISUAL_SEALED",c,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("routes","finish"))
    a=p.parse_args()
    if a.action=="routes":
        routes()
    else:
        cats=sorted(core.read(EXT/"manifest.json")["classes"])
        with ProcessPoolExecutor(max_workers=5) as pool:
            while True:
                pending=[c for c in cats if not (EXT/"predictions"/c/"complete.json").is_file()]
                if not pending:break
                ready=[c for c in pending if (EXT/"routes.json").is_file() and all((EXT/"branches"/k/(c+".json")).is_file() for k in ("whole","local"))]
                if ready:list(pool.map(produce,ready))
                else:time.sleep(20)
