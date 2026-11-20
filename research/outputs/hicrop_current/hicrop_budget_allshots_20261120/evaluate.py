"""Evaluate the sealed extension with the exact 4-shot evaluation recipe."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/"hicrop_budget_study_20261120"
sys.path.insert(0,str(BASE))
from budget_host import EVALUATOR, MV, VISA
from evaluate_budget import BINS, UPPER, METRICS
from run_extension import SHOTS, SEEDS, GEOMS, RULES, core, dataset, legacy, render, source_ds, stamp

WORLD=None


def init(ds):
    global WORLD
    cv2.setNumThreads(1)
    spec,rgb,_,manifest=dataset(ds)
    source=source_ds(ds)
    dst=HERE/"scores"/ds
    seal=core.read(dst/"seal.json")
    assert seal["status"]=="SCORES_COMPLETE" and set(seal["classes"])==set(spec)
    assert seal["identity"]==stamp(ds,manifest,source)
    if ds=="mvtec":
        p=MV/"ground_truth.json"
        assert core.sha(p)=="c3dc8a227a63fba71ab84b930684dd4bb59ca745847d4729dd23ecea615c1222"
        rows=core.read(p)
    else:
        rows={r["image"]:dict(label=r["label"],mask=r.get("mask"),mask_sha256=(r.get("mask_audit") or {}).get("sha256"))
              for r in core.read(VISA)["samples"]}
    assert core.sha(EVALUATOR)=="0864df34b31c259c19958e30e4916efe695914838078b796a19a2cc356f01234"
    loader=importlib.util.spec_from_file_location("course_metrics",EVALUATOR)
    ev=importlib.util.module_from_spec(loader); loader.loader.exec_module(ev)
    WORLD=(ds,dst,source,spec,rgb,rows,seal,ev)


def one_class(cat):
    ds,dst,source,spec,rgb,rows,seal,ev=WORLD
    out=dst/cat/"evaluation.json"
    root=dst/cat
    ident=seal["classes"][cat]
    code=core.sha(__file__)
    if out.exists():
        x=core.read(out)
        assert x["producer_class_sha256"]==ident and x["evaluator_sha256"]==code
        return x["cells"]
    assert core.sha(root/"complete.json")==ident
    idx=core.read(root/"complete.json")
    assert idx["ids"]==spec[cat]["test"] and idx["identity"]==seal["identity"]
    keys=[(k,s,g,r) for k in SHOTS for s in SEEDS for g in GEOMS for r in RULES]
    hist={k:ev.PixelHistogram(0,UPPER,BINS) for k in keys}
    neg={k:np.zeros(BINS,np.int64) for k in keys}
    tiny={k:np.zeros(BINS,np.float64) for k in keys}
    scores={k:[] for k in keys}
    labs=[]
    n_tiny=0
    for name in idx["ids"]:
        row=rows[name]
        labs.append(bool(row["label"]))
        gtruth=np.zeros((448,448),bool)
        if row["label"]:
            p=rgb/row["mask"]
            assert core.sha(p)==row["mask_sha256"]
            with Image.open(p) as f:
                gtruth=np.asarray(f.convert("L").resize((448,448),Image.Resampling.NEAREST))>0
        cc,n,areas,weights=ev.components(gtruth)
        small=areas[1:]<=200
        n_tiny+=int(small.sum())
        select=small[cc[gtruth]-1] if n else np.empty(0,dtype=bool)
        base=legacy.key(name)+".npz"
        fn=root/base
        fo=source/cat/base
        assert {"new_raw":core.sha(fn),"crop_nn_original_raw":core.sha(fo)}==idx["files"][name]
        with np.load(fn,allow_pickle=False) as z,np.load(fo,allow_pickle=False) as native:
            assert z["image"].item()==native["image"].item()==name
            keep=z["keep"]
            wh=tuple(z["wh"])
            assert np.array_equal(keep,native["keep"]) and wh==tuple(native["wh"])
            raw={(g,r):z[g+"_"+r] for g,r in (("w840","nn"),("w840","pca"),("crop","pca"))}
            raw["crop","nn"]=native["H"].transpose(1,0,2,3,4)[[0,1,3]]
        for ki,k in enumerate(SHOTS):
            for s in SEEDS:
                for g in GEOMS:
                    for r in RULES:
                        key=(k,s,g,r)
                        mp=render(raw[g,r][ki,s],keep,wh)
                        assert np.isfinite(mp).all() and 0.<=mp.min()<=mp.max()<UPPER
                        scores[key].append(core.top(mp))
                        hist[key].add(mp,gtruth,weights,n)
                        q=(mp.astype(np.float64)*(BINS/UPPER)).astype(np.int32)
                        neg[key]+=np.bincount(q[~gtruth],minlength=BINS)
                        if select.any():
                            tiny[key]+=np.bincount(q[gtruth][select],weights=weights[select],minlength=BINS)
    result=[]
    assert len(labs)==len(idx["ids"]) and 0<sum(labs)<len(labs)
    for x in keys:
        k,s,g,r=x
        p=neg[x][::-1]
        a=np.cumsum(p);cut=.01*a[-1]
        j=np.searchsorted(a,cut);f=(cut-(a[j-1] if j else 0))/p[j]
        t=tiny[x][::-1];assert np.isclose(t.sum(),n_tiny)
        h=hist[x].result()
        result.append(dict(dataset=ds,category=cat,k=k,seed=s,geometry=g,rule=r,
                           image_auroc=float(roc_auc_score(labs,scores[x])),
                           **{m:h[m] for m in METRICS[1:]},
                           tiny_count=n_tiny,tiny_sum=float(t[:j].sum()+f*t[j]),
                           source="reused_original_NN_grids" if (g,r)==("crop","nn") else "new"))
    core.save(out,{"cells":result,"producer_class_sha256":ident,"evaluator_sha256":code})
    print("EVALUATED",ds,cat,flush=True)
    return result


def main():
    a=argparse.ArgumentParser()
    a.add_argument("ds",choices=["visa","mvtec"])
    a.add_argument("--workers",type=int,default=4)
    args=a.parse_args()
    init(args.ds)
    ds,dst,source,spec,rgb,rows,seal,ev=WORLD
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init,initargs=(ds,)) as pool:
        result=[x for rr in pool.map(one_class, sorted(spec)) for x in rr]
    assert len(result)==len(spec)*36
    core.save(dst/"evaluation.json",{"status":"COMPLETE","evaluator_sha256":core.sha(__file__),
                                     "score_seal_sha256":core.sha(dst/"seal.json"),
                                     "classes_eval_sha256":{c:core.sha(dst/c/"evaluation.json") for c in spec},
                                     "cells":result})
    print("EVALUATION_COMPLETE",ds,len(result),flush=True)


if __name__=="__main__":
    main()
