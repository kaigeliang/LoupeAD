import argparse
import importlib.util
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score
from run import HERE,SHOTS,SEEDS,core,legacy,dataset

ARMS=("earlier","original","equal_mean")
METRICS=("image_auroc","pixel_ap","pixel_auroc","aupro_030")

def evaluate_class(task):
    enc,ds,cls=task
    spec,rgb,_,msha=dataset(ds)
    src=HERE/ds/enc
    seal=core.read(src/"seal.json")
    index_file=src/cls/"complete.json"
    assert seal["identity"]["source"]==core.sha(HERE/"run.py") and seal["identity"]["manifest"]==msha
    assert seal["classes"][cls]==core.sha(index_file)
    idx=core.read(index_file)
    assert idx["identity"]==seal["identity"] and idx["ids"]==spec[cls]["test"]
    for s,k in itertools.product(SEEDS,SHOTS):
        assert idx["refs"][str(s)][str(k)]==spec[cls]["seeds"][str(s)][str(k)]["references"]
    if ds=="visa":
        rows={r["image"]:(r["label"],r.get("mask"),(r.get("mask_audit") or {}).get("sha256")) for r in core.read(legacy.BASE/"course_runtime/full_manifest.json")["samples"]}
    else:
        truth=HERE/"mvtec/ground_truth.json"
        assert core.sha(truth)==core.read(HERE/"frozen_receipt.json")["ground_truth_sha256"]
        rows={n:(r["label"],r["mask"],r["mask_sha256"]) for n,r in core.read(truth).items()}
    mod=importlib.util.spec_from_file_location("metrics",legacy.BASE/"course_runtime/crop6_evaluate.py")
    ev=importlib.util.module_from_spec(mod)
    mod.loader.exec_module(ev)
    upper=2.0001
    if enc=="wrn":
        max_raw=0.
        for name in idx["ids"]:
            with np.load(src/cls/(legacy.key(name)+".npz")) as z:
                max_raw=max(max_raw,float(z["grids"].max()))
        upper=max_raw*1.001+1e-5
    keys=list(itertools.product(SEEDS,SHOTS,ARMS))
    hist={a:[ev.PixelHistogram(0.,upper,b) for b in (65536,131072)] for a in keys}
    vals={a:[] for a in keys}
    labels=[]
    for name in idx["ids"]:
        path=src/cls/(legacy.key(name)+".npz")
        assert core.sha(path)==idx["hashes"][name]
        label,mask,expected=rows[name];labels.append(label)
        gt=np.zeros((448,448),bool)
        if label:
            assert core.sha(rgb/mask)==expected
            with Image.open(rgb/mask) as im: gt=np.asarray(im.convert("L").resize((448,448),Image.Resampling.NEAREST))>0
        _,n,_,weights=ev.components(gt)
        with np.load(path) as z:
            assert z["image"].item()==name
            grids,wh,keep=z["grids"],tuple(z["wh"]),z["keep"]
        for si,s in enumerate(SEEDS):
            for ki,k in enumerate(SHOTS):
                earlier,original=[core.stitch(g,wh,keep) for g in grids[si,ki]]
                for a,mp in zip(ARMS,(earlier,original,(earlier+original)*.5)):
                    key=(s,k,a)
                    assert np.isfinite(mp).all() and 0<=mp.min()<=mp.max()<upper
                    vals[key].append(core.top(mp))
                    for h in hist[key]: h.add(mp,gt,weights,n)
    result=[]
    for key in keys:
        s,k,a=key
        lo,hi=[h.result() for h in hist[key]]
        result.append(dict(category=cls,seed=s,k=k,arm=a,image_auroc=float(roc_auc_score(labels,vals[key])),**{m:lo[m] for m in METRICS[1:]},bin_delta=max(abs(lo[m]-hi[m]) for m in METRICS[1:])))
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("encoder");p.add_argument("dataset");a=p.parse_args()
    src=HERE/a.dataset/a.encoder
    seal=core.read(src/"seal.json"); cats=sorted(seal["classes"])
    assert len(cats)==(12 if a.dataset=="visa" else 15)
    with ProcessPoolExecutor(max_workers=4) as pool:
        results=[]
        for c,rows in zip(cats,pool.map(evaluate_class,[(a.encoder,a.dataset,c) for c in cats])):
            results.extend(rows); print("EVALUATED",c,flush=True)
    assert len(results)==len(cats)*3*len(SHOTS)*3
    core.save(src/"results.json",dict(seal_sha=core.sha(src/"seal.json"),evaluator_sha=core.sha(__file__),metrics_sha=core.sha(legacy.BASE/"course_runtime/crop6_evaluate.py"),records=results))
