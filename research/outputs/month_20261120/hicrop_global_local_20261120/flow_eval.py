"""Run the original Flownomaly metrics for the reference draws shared with HiCrop."""
import argparse
import csv
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
import torch
from torch.nn.functional import interpolate
from flownomaly.data import generate_supports
from flownomaly.metrics import PixelMetrics, image_metrics


ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
FLOW=ROOT/"flow"
VIS=BASE/"hiad_course_20261117"
MVT=BASE/"hicrop_cross_encoder_20261119"
FIELDS=("image_auroc","image_aupr","image_f1","pixel_auroc","aupro_030","pixel_f1")


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    os.replace(tmp,path)


def csv_out(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def setup(ds):
    if ds=="visa":
        pub=ROOT/"public"
        rgb=VIS/"data"
        f=VIS/"course_runtime/full_manifest.json"
        assert sha(f)=="044eccf099784b82fe9cdf29f4a8ca13dd59896eddffbdf0c81f9bfa58e2228c"
        data=json.loads(f.read_bytes())["samples"]
        train=[r["image"] for r in data if r["official_split"]=="train"]
        test={r["image"]:(r["label"],r.get("mask"),(r.get("mask_audit") or {}).get("sha256"))
              for r in data if r["official_split"]!="train"}
    else:
        pub=ROOT/"public_mvtec"
        rgb=MVT/"mvtec/rgb"
        detail=json.loads((MVT/"frozen_receipt.json").read_bytes())
        imgs=MVT/"mvtec/image_hashes.json";gt=MVT/"mvtec/ground_truth.json"
        assert sha(imgs)==detail["hashes_sha256"] and sha(gt)==detail["ground_truth_sha256"]
        train=[n for n in json.loads(imgs.read_bytes()) if "/train/good/" in n]
        test={n:(r["label"],r["mask"],r["mask_sha256"]) for n,r in json.loads(gt.read_bytes()).items()}
    return pub,rgb,train,test


def align(ds):
    pub,_,train,test=setup(ds)
    inputs=json.loads((pub/"manifest.json").read_bytes())["classes"]
    indexed=defaultdict(list)
    for name in train:
        indexed[name.split("/")[0]].append(SimpleNamespace(image_path=name,anomaly_type="good"))
    assert set(indexed)==set(inputs)
    assert set(test)=={q for m in inputs.values() for q in m["test"]}
    expected={}
    for k in (1,2,4):
        for seed in (42,43,44):
            draw=generate_supports(ds,indexed,k,seed)
            for c,normal in draw.items():
                expected[c,k,seed]=[x.image_path for x in normal]
    matched={}
    for c,m in inputs.items():
        rows=[]
        for j,cell in enumerate(m["cells"]):
            actual=expected.get((c,cell["k"],cell["seed"]))
            if actual==cell["references"]:
                rows.append(dict(index=j,k=cell["k"],seed=cell["seed"],references=actual))
        matched[c]=rows
    sources=json.loads((FLOW/"sources.json").read_bytes())
    assert all(sha(FLOW/n)==h for n,h in sources["files"].items())
    result=dict(dataset=ds,normal_images=len(train),queries=len(test),classes=matched,
                source=sha(FLOW/"sources.json"),public=sha(pub/"manifest.json"),study=sha(__file__),
                protocol=sha(ROOT/"flow_protocol.md"),reconstructed=[dict(category=c,k=k,seed=s,references=v)
                for (c,k,s),v in expected.items()])
    save(FLOW/ds/"alignment.json",result)
    print("FLOW_ALIGNED",ds,len(test),{str(k):sum(r["k"]==k for group in matched.values() for r in group)
                                        for k in (1,2,4)},flush=True)


def evaluate(ds,cats):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    pub,rgb,_,labels=setup(ds)
    out=FLOW/ds
    match=json.loads((out/"alignment.json").read_bytes())
    seal=json.loads((pub/"metrics/seal.json").read_bytes())
    seal=seal["classes"] if ds=="visa" else seal
    for c in cats:
        pred=pub/"predictions"/c
        stamp=dict(align=sha(out/"alignment.json"),pred=sha(pred/"complete.json"),
                   evaluator=sha(FLOW/"source/flownomaly/metrics.py"),script=sha(__file__))
        assert stamp["pred"]==seal[c]
        dest=out/"cells"/(c+".json")
        if dest.is_file():
            assert json.loads(dest.read_bytes())["identity"]==stamp
            continue
        rec=json.loads((pred/"complete.json").read_bytes())
        assert all(sha(pred/n)==digest for n,digest in rec["files"].items())
        info=match["classes"][c]
        js=[g["index"] for g in info]
        for j,g in zip(js,info,strict=True):
            assert rec["cells"][j]["references"]==g["references"]
        with np.load(pred/"scores.npz") as data:
            ids=data["ids"].tolist()
            cols=data["methods"].tolist()
            scores=data["scores"]
        idx=rec["methods"].index("hicrop") if ds=="visa" else 2
        heat=np.load(pred/"heat.npy",mmap_mode="r")
        shapes=[]
        limits=np.stack((np.full(len(js),np.inf),np.full(len(js),-np.inf)))
        def full(i,shape):
            raw=np.ascontiguousarray(heat[i,js,idx],dtype=np.float32)
            return interpolate(torch.from_numpy(raw)[:,None],size=shape,mode="bilinear",align_corners=False)[:,0].numpy()
        for i,n in enumerate(ids):
            with Image.open(rgb/n) as im:
                shape=(im.height,im.width)
            shapes.append(shape)
            x=full(i,shape)
            limits[0]=np.minimum(limits[0],x.min((1,2)))
            limits[1]=np.maximum(limits[1],x.max((1,2)))
        accum=[PixelMetrics(float(low),float(high)) for low,high in limits.T]
        y=[]
        for i,n in enumerate(ids):
            lab,path,digest=labels[n]
            y.append(int(lab))
            gt=np.zeros(shapes[i],np.uint8)
            if lab:
                assert sha(rgb/path)==digest
                with Image.open(rgb/path) as im:
                    gt=np.where(np.asarray(im.convert("L"))>0,255,0).astype(np.uint8)
                assert gt.shape==shapes[i]
            x=full(i,shapes[i])
            for field,acc in zip(x,accum,strict=True):
                acc.add(field,gt)
        rows=[]
        for j,g,acc in zip(js,info,accum,strict=True):
            px=acc.result()
            for label,m in (("visual","hicrop"),("image_verdict","hicrop_verdict" if ds=="visa" else "hicrop_image_verdict")):
                im=image_metrics(scores[:,j,cols.index(m)].tolist(),y)
                rows.append(dict(dataset=ds,category=c,k=g["k"],seed=g["seed"],method=label,
                                 image_auroc=im["auroc"],image_aupr=im["aupr"],image_f1=im["f1"],
                                 pixel_auroc=px["auroc"],aupro_030=px["aupro"],pixel_f1=px["f1"]))
        save(dest,dict(identity=stamp,dimensions=sorted({str(s) for s in shapes}),rows=rows,
                       torch=torch.__version__,numpy=np.__version__))
        print("FLOW_EVALUATED",ds,c,len(rows)//2,flush=True)


def finish(ds):
    out=FLOW/ds
    drawings=json.loads((out/"alignment.json").read_bytes())["classes"]
    records=[json.loads((out/"cells"/(c+".json")).read_bytes()) for c in drawings]
    rows=[r for p in records for r in p["rows"]]
    assert len(rows)==2*sum(map(len,drawings.values()))
    by={}
    for keys in (("dataset","k","method","seed"),("dataset","k","method")):
        data=rows if not by else reduced
        by=defaultdict(list)
        for r in data:
            by[tuple(r[n] for n in keys)].append(r)
        reduced=[dict(zip(keys,key),contributors=len(vals),**{f:float(np.mean([r[f] for r in vals])) for f in FIELDS})
                 for key,vals in sorted(by.items())]
        if "seed" in keys:
            assert all(r["contributors"]==len(drawings) for r in reduced)
            csv_out(out/"per_seed.csv",reduced)
    csv_out(out/"per_class_seed.csv",rows)
    csv_out(out/"summary.csv",reduced)
    save(out/"verified.json",dict(cells=len(rows)//2,classes=len(drawings),alignment=sha(out/"alignment.json"),
                                  source=sha(__file__),summary=sha(out/"summary.csv")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("align","evaluate","finish"))
    p.add_argument("dataset",choices=("visa","mvtec"))
    p.add_argument("--categories",nargs="+")
    a=p.parse_args()
    if a.stage=="align":
        align(a.dataset)
    elif a.stage=="evaluate":
        evaluate(a.dataset,a.categories or sorted(json.loads((FLOW/a.dataset/"alignment.json").read_bytes())["classes"]))
    else:
        finish(a.dataset)
