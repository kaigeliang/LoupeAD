"""Assess fixed half-weight background support on the sealed grids."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import time
import cv2
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score
from run import HERE,BASE,SHOTS,SEEDS,core,legacy,dataset
METRICS = ("image_auroc", "pixel_ap", "pixel_auroc", "aupro_030")

def get_cell(task):
    ds,enc,c=task
    cv2.setNumThreads(1)
    spec,rgb,_,_=dataset(ds)
    ids=spec[c]["test"]
    archived=(ds,enc)==("visa","v3")
    if archived:
        earlier=[BASE/f"hicrop_v3_layer_control_k{k}_20261119/main" for k in SHOTS]
        last=[BASE/"hicrop_dinov3_k1_20261119/main",BASE/"hifusion_backbone_k4_20261119/main"]
        paths=earlier+last
    else:
        root=HERE/"common_retrieval" if enc=="wrn" else HERE
        paths=[root/ds/enc]
    indices=[]
    for path in paths:
        idx=path/c/"complete.json"
        seal=core.read(path/"seal.json")
        assert core.sha(idx)==seal["classes"][c]
        indices.append(core.read(idx))
    if ds=="visa":
        rows={r["image"]:(r["label"],r.get("mask"),(r.get("mask_audit") or {}).get("sha256")) for r in core.read(legacy.BASE/"course_runtime/full_manifest.json")["samples"]}
    else:
        path=HERE/"mvtec/ground_truth.json"
        assert core.sha(path)==core.read(HERE/"frozen_receipt.json")["ground_truth_sha256"]
        rows={n:(r["label"],r["mask"],r["mask_sha256"]) for n,r in core.read(path).items()}
    evspec=importlib.util.spec_from_file_location("metrics",legacy.BASE/"course_runtime/crop6_evaluate.py")
    ev=importlib.util.module_from_spec(evspec);evspec.loader.exec_module(ev)
    keys=[(s,k) for s in SEEDS for k in SHOTS]
    hist={key:[ev.PixelHistogram(0.,2.0001,b) for b in (65536,131072)] for key in keys}
    scores={key:[] for key in keys}
    labels=[]; coverage=[]
    for name in ids:
        label,mask,msha=rows[name];labels.append(label)
        gt=np.zeros((448,448),bool)
        if label:
            assert core.sha(rgb/mask)==msha
            with Image.open(rgb/mask) as im:gt=np.asarray(im.convert("L").resize((448,448),Image.Resampling.NEAREST))>0
        _,n,_,weights=ev.components(gt)
        data=[]
        for path,index in zip(paths,indices,strict=True):
            f=path/c/(legacy.key(name)+".npz")
            assert core.sha(f)==index["hashes"][name]
            with np.load(f) as z:
                assert z["image"].item()==name
                data.append((z["crop" if archived else "grids"],z["wh"],z["keep"]))
        _,wh,keep=data[0]
        assert all(np.array_equal(x[1],wh) and np.array_equal(x[2],keep) for x in data)
        full=np.ones_like(keep)
        if gt.any():
            support=cv2.resize(keep.astype(np.uint8),(448,448),interpolation=cv2.INTER_NEAREST)
            coverage.append(float(support[gt].mean()))
        for si,s in enumerate(SEEDS):
            for ki,k in enumerate(SHOTS):
                if archived: g0,g1=data[ki][0][s],data[ki+len(SHOTS)][0][s]
                else:g0,g1=data[0][0][si,ki]
                grids=(g0+g1)*.5
                heat=(core.stitch(grids,wh,full)+core.stitch(grids,wh,keep))*.5
                scores[s,k].append(core.top(heat))
                for h in hist[s,k]:h.add(heat,gt,weights,n)
    out=[]
    for s,k in keys:
        low,high=[h.result() for h in hist[s,k]]
        out.append(dict(category=c,k=k,seed=s,image_auroc=float(roc_auc_score(labels,scores[s,k])),**{m:low[m] for m in METRICS[1:]},bin_delta=max(abs(low[m]-high[m]) for m in METRICS[1:])))
    return dict(records=out,defect_mask_coverage=float(np.mean(coverage)),category=c)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("dataset");p.add_argument("encoder");a=p.parse_args()
    classes=sorted(dataset(a.dataset)[0])
    with ProcessPoolExecutor(max_workers=3) as pool:
        data=list(pool.map(get_cell,[(a.dataset,a.encoder,c) for c in classes]))
    dest=HERE/"soft_control"/a.dataset/a.encoder
    core.save(dest/"results.json",dict(cells=data,source_sha=core.sha(__file__),protocol_sha=core.sha(HERE/"soft_protocol.md")))
