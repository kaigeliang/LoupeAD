"""Evaluate sealed four-shot grids and check anchors before changing the scoring rule."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import importlib.util
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score
from score_budget import ROOT, GEOMS, DRAWS, render, core, dataset, legacy, identity
from budget_host import MV, VISA, EVALUATOR

BINS=131072
UPPER=2.01
METRICS=("image_auroc","pixel_ap","pixel_auroc","aupro_030")


def evaluate_class(task):
    ds, rule, cat=task
    spec, rgb, _, manifest=dataset(ds)
    base=ROOT/"scores"/ds/rule
    if rule=="pca":
        from score_pca import identity as pca_identity
        stamp=pca_identity(ds,rule,manifest)
    else:
        stamp=identity(ds,rule,manifest)
    seal=core.read(base/"seal.json")
    idx_file=base/cat/"complete.json"
    idx=core.read(idx_file)
    assert seal["identity"]==idx["identity"]==stamp
    assert core.sha(idx_file)==seal["classes"][cat]
    ids=spec[cat]["test"]
    assert ids==idx["ids"] and idx["references"]==[spec[cat]["seeds"][str(s)]["4"]["references"] for s in DRAWS]
    if ds=="mvtec":
        assert core.sha(MV/"ground_truth.json")=="c3dc8a227a63fba71ab84b930684dd4bb59ca745847d4729dd23ecea615c1222"
        gt_info=core.read(MV/"ground_truth.json")
    else:
        gt_info={r["image"]:dict(label=r["label"],mask=r.get("mask"),mask_sha256=(r.get("mask_audit") or {}).get("sha256")) for r in core.read(VISA)["samples"]}
    loader=importlib.util.spec_from_file_location("course_metrics",EVALUATOR)
    ev=importlib.util.module_from_spec(loader)
    loader.loader.exec_module(ev)
    keys=[(g,s) for g in GEOMS for s in DRAWS]
    hist={k:ev.PixelHistogram(0.,UPPER,BINS) for k in keys}
    neg={k:np.zeros(BINS,np.int64) for k in keys}
    tiny={k:np.zeros(BINS,np.float64) for k in keys}
    n_tiny=0
    scores={k:[] for k in keys}
    labels=[]
    for name in ids:
        r=gt_info[name]
        labels.append(r["label"])
        gt=np.zeros((448,448),dtype=bool)
        if r["label"]:
            assert core.sha(rgb/r["mask"])==r["mask_sha256"]
            with Image.open(rgb/r["mask"]) as im:
                gt=np.asarray(im.convert("L").resize((448,448),Image.Resampling.NEAREST))>0
        cc,n,areas,weights=ev.components(gt)
        groups=areas[1:]<=200
        n_tiny+=int(groups.sum())
        sel=groups[cc[gt]-1] if n else np.empty(0,dtype=bool)
        for geom in GEOMS:
            path=base/cat/(legacy.key(name)+"_"+geom+".npz")
            assert core.sha(path)==idx["files"][name][geom]
            with np.load(path) as z:
                assert z["image"].item()==name
                for s in DRAWS:
                    k=(geom,s)
                    h=render(z["grid"][s],z["keep"],z["wh"])
                    assert np.isfinite(h).all() and 0<=h.min()<=h.max()<UPPER
                    scores[k].append(core.top(h))
                    hist[k].add(h,gt,weights,n)
                    bins=(h.astype(np.float64)*(BINS/UPPER)).astype(np.int32)
                    neg[k]+=np.bincount(bins[~gt],minlength=BINS)
                    if n and sel.any():
                        tiny[k]+=np.bincount(bins[gt][sel],weights=weights[sel],minlength=BINS)
    out=[]
    for k in keys:
        g,s=k
        fp=neg[k][::-1].cumsum()
        target=.01*fp[-1]
        i=np.searchsorted(fp,target)
        f=(target-(fp[i-1] if i else 0))/neg[k][-1-i]
        rev=tiny[k][::-1]
        assert np.isclose(rev.sum(),n_tiny)
        cov=rev[:i].sum()+f*rev[i]
        out.append(dict(category=cat,geometry=g,seed=s,image_auroc=roc_auc_score(labels,scores[k]),
                        **{m:hist[k].result()[m] for m in METRICS[1:]},tiny_sum=cov,tiny_count=n_tiny))
    return out


def main(ds,rule):
    base=ROOT/"scores"/ds/rule
    spec=dataset(ds)[0]
    assert set(core.read(base/"seal.json")["classes"])==set(spec)
    with ProcessPoolExecutor(max_workers=3) as ex:
        cells=[r for rows in ex.map(evaluate_class,[(ds,rule,c) for c in sorted(spec)]) for r in rows]
    report={}
    for g in GEOMS:
        rows=[r for r in cells if r["geometry"]==g]
        summary={m:100*np.mean([r[m] for r in rows]) for m in METRICS}
        summary["tiny_coverage"]=100*sum(r["tiny_sum"] for r in rows)/sum(r["tiny_count"] for r in rows)
        report[g]=summary
    valid=True
    errors={}
    if ds=="mvtec" and rule=="nn":
        anchors=core.read(ROOT/"anchor.json")
        for g,metrics in anchors.items():
            for m,v in metrics.items():
                errors[g+"_"+m]=report[g][m]-v
        valid=bool(max(map(abs,errors.values()))<.05)
    core.save(base/"evaluation.json",dict(summary=report,anchor_pass=valid,anchor_delta=errors,
                                          seal=core.sha(base/"seal.json"),evaluator=core.sha(__file__),cells=cells))
    assert valid,errors

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("dataset");p.add_argument("rule")
    a=p.parse_args();main(a.dataset,a.rule)
