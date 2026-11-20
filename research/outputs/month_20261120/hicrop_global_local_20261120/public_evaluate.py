"""Score HiCrop and SubspaceAD with identical published references and the same optional verifier."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from evaluate import PIX, RUNTIME, aggregate, csv_out, f1_hist, truth
from score import HERE, core
from readout import combine
from boundary import ColorGuide, maps
from prominence import image_score

PUB=HERE/"public"
ARMS=("whole_subspace","whole_verdict","hicrop","hicrop_verdict")
DETECT=ARMS+("hicrop_coarse_image",)
IMG=("image_auroc","image_ap","image_f1_max","matched_recall","matched_fpr")
FUSE_SHA="c03355c73ebe4aa29c6ab0c36a41125a1b6018002a6fb579b5f71dcb6f36951b"


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def produce(cat):
    from global_transfer import post_process_map
    cv2.setNumThreads(1)
    mpath=PUB/"manifest.json"
    manifest=core.read(mpath)
    meta=manifest["classes"][cat]
    cells=meta["cells"]
    names=meta["test"]
    assert len(cells)==9 and len(set(names))==len(names)
    assert manifest["protocol"]==core.sha(HERE/"public_protocol.md")
    fusion=PUB/"author/fuse.py"
    assert core.sha(fusion)==FUSE_SHA
    author=module("released_fusion",fusion)
    dest=PUB/"predictions"/cat
    dest.mkdir(parents=True,exist_ok=True)
    branches={}
    inputs={}
    for br in ("local","whole"):
        f=PUB/"branches"/br/f"{cat}.npz"
        idx=core.read(f.with_suffix(".json"))
        assert idx["identity"]["source"]==core.sha(HERE/"public_branches.py") and idx["identity"]["manifest"]==core.sha(mpath)
        assert idx["scores"]==core.sha(f) and idx["category"]==cat and idx["cells"]==cells
        with np.load(f) as z:
            assert z["ids"].tolist()==names
            branches[br]={n:z[n] for n in z.files if n!="ids"}
        inputs[br]=idx["scores"]
    stamp=dict(protocol=manifest["protocol"],source=core.sha(__file__),manifest=core.sha(mpath),fusion=FUSE_SHA,
               prominence=core.sha(HERE/"prominence.py"),guide=core.sha(HERE/"boundary.py"),
               combine=core.sha(HERE/"readout.py"),inputs=inputs)
    receipt=dest/"complete.json"
    if receipt.exists():
        assert core.read(receipt)["identity"]==stamp
        return receipt
    decisions=[]
    for c in cells:
        f=PUB/"decisions"/f"{cat}_k{c['k']}_s{c['seed']}.npz"
        assert core.sha(f)==c["decisions"]
        with np.load(f) as z:
            assert z["ids"].tolist()==names and set(z.files)=={"ids","z_free","z_ref","boxes","logits"}
            decisions.append({key:z[key] for key in z.files if key!="ids"})
    local,whole=branches["local"],branches["whole"]
    arr=np.lib.format.open_memmap(dest/"heat.tmp.npy",mode="w+",dtype="float32",shape=(len(names),len(cells),len(ARMS),448,448))
    values=np.empty((len(names),len(cells),len(DETECT)),np.float64)
    upper=np.zeros((len(cells),len(ARMS)),np.float64)
    for i,n in enumerate(names):
        rgb=RUNTIME.parent/"data"/n
        assert core.sha(rgb)==meta["sha256"][n]
        with Image.open(rgb) as src:
            size=src.size
            guide=ColorGuide(src.convert("RGB").resize((448,448),Image.Resampling.BILINEAR))
        assert tuple(local["wh"][i])==size
        keep=local["keep"][i]
        for j,(c,d) in enumerate(zip(cells,decisions,strict=True)):
            gm=cv2.resize(post_process_map(whole["field"][i,j],672),(448,448),interpolation=cv2.INTER_LINEAR)
            gs=whole["image_score"][i,j]
            early,late=local["grid"][i,j]
            _,raw=combine(early,late,size,keep,gm,gs)
            hm=maps(early,late,size,keep,guide,gm)[2]
            hs=image_score(raw[0],hm)
            image_logit=(d["z_free"][i]+d["z_ref"][i])/2
            weights=author.window_weights(d["boxes"][i],d["logits"][i],hm.shape,gamma=.25)
            vs=(gs,author.gate_score(gs,image_logit,.5),hs,author.gate_score(hs,image_logit,.5),raw[0])
            fields=np.stack([gm,gm*weights,hm,hm*weights])
            assert np.isfinite(fields).all() and fields.min()>=0 and np.isfinite(vs).all()
            if i==0:
                assert np.array_equal(fields[3],author.apply_windows(hm,d["boxes"][i],d["logits"][i],.25))
            arr[i,j]=fields
            upper[j]=np.maximum(upper[j],fields.max(axis=(1,2)))
            values[i,j]=vs
    arr.flush()
    del arr
    os.replace(dest/"heat.tmp.npy",dest/"heat.npy")
    np.savez(dest/"scores.npz",ids=names,scores=values,methods=DETECT)
    core.save(receipt,dict(identity=stamp,cells=cells,methods=ARMS,upper=upper.tolist(),
                           files={n:core.sha(dest/n) for n in ("heat.npy","scores.npz")}))
    print("PUBLIC_SEALED",cat,flush=True)
    return receipt


def rank(y,mat):
    curves=[]
    pos,neg=int(y.sum()),int((~y).sum())
    for col in mat.T:
        fpr,tpr,_=roc_curve(y,col,drop_intermediate=False)
        curves.append(dict(zip(np.rint(fpr*neg).astype(int),np.rint(tpr*pos).astype(int),strict=True)))
    common=set.intersection(*(set(c) for c in curves))
    fp=max(n for n in common if n<=int(.05*neg))
    output=[]
    for j,v in enumerate(mat.T):
        p,r,_=precision_recall_curve(y,v)
        f1=float(np.max(np.divide(2*p*r,p+r,out=np.zeros_like(r),where=p+r>0)))
        tp=int(curves[j][fp])
        output.append(dict(image_auroc=float(roc_auc_score(y,v)),image_ap=float(average_precision_score(y,v)),
                           image_f1_max=f1,matched_recall=tp/pos,matched_fpr=fp/neg,tp=tp,fp=fp,pos=pos,neg=neg))
    return output


def evaluate(cat):
    d=PUB/"predictions"/cat
    audit=core.read(d/"complete.json")
    assert all(core.sha(d/n)==h for n,h in audit["files"].items())
    original=core.read(PUB/"manifest.json")["classes"][cat]
    assert original["cells"]==audit["cells"]
    ids=original["test"]
    rgb,labs=truth("visa")
    y=np.array([labs[n][0] for n in ids],dtype=bool)
    field=np.load(d/"heat.npy",mmap_mode="r")
    assert field.shape==(len(ids),len(audit["cells"]),len(ARMS),448,448)
    with np.load(d/"scores.npz") as z:
        assert z["ids"].tolist()==ids and tuple(z["methods"])==DETECT
        scores=z["scores"]
    ev=module("pixel_metrics",RUNTIME/"crop6_evaluate.py")
    upper=np.array(audit["upper"])*1.0001+1e-8
    score_count=len(audit["cells"])
    hist={(j,a):[ev.PixelHistogram(0.,upper[j,a],b) for b in (65536,131072)]
          for j in range(score_count) for a in range(len(ARMS))}
    for i,n in enumerate(ids):
        gt=np.zeros((448,448),bool)
        if y[i]:
            _,path,sha=labs[n]
            assert core.sha(rgb/path)==sha
            with Image.open(rgb/path) as im:
                gt=np.asarray(im.convert("L").resize((448,448),Image.Resampling.NEAREST))>0
        _,count,_,weight=ev.components(gt)
        for (j,a),pair in hist.items():
            for h in pair: h.add(field[i,j,a],gt,weight,count)
    rows=[]
    assert score_count==9
    for j,c in enumerate(audit["cells"]):
        images=rank(y,scores[:,j])
        for a,m in enumerate(DETECT):
            row=dict(dataset="visa_public",category=cat,k=c["k"],seed=c["seed"],method=m,**images[a])
            if m in ARMS:
                met=[dict(h.result(),pixel_f1_max=f1_hist(h)) for h in hist[j,a]]
                row.update({f:met[0][f] for f in PIX})
                row["bin_delta"]=max(abs(met[0][f]-met[1][f]) for f in PIX)
            else:
                row.update({f:None for f in PIX})
                row["bin_delta"]=None
            rows.append(row)
    print("PUBLIC_EVALUATED",cat,flush=True)
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("score","evaluate"))
    p.add_argument("--categories",nargs="+")
    p.add_argument("--workers",type=int,default=6)
    a=p.parse_args()
    cats=list(core.read(PUB/"manifest.json")["classes"])
    dest=PUB/"metrics"
    dest.mkdir(exist_ok=True)
    if a.stage=="score":
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            list(pool.map(produce,a.categories or cats))
    else:
        assert not a.categories and len(cats)==12
        seal={c:core.sha(PUB/"predictions"/c/"complete.json") for c in cats}
        core.save(dest/"seal.json",dict(classes=seal,protocol=core.sha(HERE/"public_protocol.md"),source=core.sha(__file__)))
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            rows=[r for group in pool.map(evaluate,cats) for r in group]
        csv_out(dest/"per_class_seed.csv",rows)
        seeds=aggregate(rows,("dataset","k","method","seed"),IMG+PIX)
        csv_out(dest/"per_seed.csv",seeds)
        means=aggregate(seeds,("dataset","k","method"),IMG+PIX)
        for row in means:
            group=[r for r in seeds if (r["k"],r["method"])==(row["k"],row["method"])]
            assert len(group)==3
            row.update({m+"_sd":float(np.std([r[m] for r in group],ddof=1)) if row[m] is not None else None for m in IMG+PIX})
        csv_out(dest/"summary.csv",means)
        core.save(dest/"verified.json",dict(cells=108,classes=12,queries=sum(r["pos"]+r["neg"] for r in rows if r["method"]=="hicrop" and r["seed"]==42 and r["k"]==1),
                        max_pixel_bin_delta=max(r["bin_delta"] or 0 for r in rows),seal=core.sha(dest/"seal.json"),metrics=core.sha(dest/"summary.csv")))
