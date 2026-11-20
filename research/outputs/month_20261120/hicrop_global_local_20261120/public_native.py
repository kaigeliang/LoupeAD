"""Evaluate sealed HiCrop public-reference predictions with VerdictAD's original evaluator."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import json
from pathlib import Path
import runpy
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

from evaluate import aggregate,csv_out,truth
from import_semantics import release_id
from public_evaluate import ARMS, FUSE_SHA
from score import BASE,HERE,core


PUB=HERE/"public"
AUTHOR=PUB/"author/native"
SUB=BASE/"subspace_course_parallel_20261117/source"
SOURCE_HASH="dfc36f085a900a449becac376192971d2a2d22167f8521b8135e649ab058cbd4"
SUB_HASH="25f03bdb7cdd1face8be6cc67ab7435a63f444bd559c853e2a0a85d94026c207"
FIELDS=("image_auroc","image_ap","pixel_auroc","aupro_030")


def compare(category):
    cv2.setNumThreads(1)
    sys.path[:0]=[str(AUTHOR),*[str(SUB/n) for n in ("extra_deps","deps","code/src")]]
    pred=PUB/"predictions"/category
    seal=core.read(PUB/"metrics/seal.json")
    assert seal["classes"][category]==core.sha(pred/"complete.json")
    rec=core.read(pred/"complete.json")
    assert all(core.sha(pred/f)==v for f,v in rec["files"].items())
    with np.load(pred/"scores.npz") as z:
        ids=z["ids"].tolist()
        cols=z["methods"].tolist()
        scores=z["scores"]
    meta=core.read(PUB/"manifest.json")["classes"][category]
    assert ids==meta["test"] and rec["cells"]==meta["cells"] and set(rec["methods"])==set(ARMS)
    maps=np.load(pred/"heat.npy",mmap_mode="r")
    rgb,labels=truth("visa")
    gt=np.zeros((len(ids),672,672),np.uint8)
    y=np.asarray([labels[n][0] for n in ids],np.uint8)
    for i,n in enumerate(ids):
        if y[i]:
            _,path,check=labels[n]
            assert core.sha(rgb/path)==check
            with Image.open(rgb/path) as im:
                gt[i]=np.asarray(im.convert("L").resize((672,672),Image.Resampling.NEAREST))>0
    names=[release_id("visa",category,n) for n in ids]
    out=PUB/"native_metrics"/"cells"
    out.mkdir(parents=True,exist_ok=True)
    result=[]
    for j,cell in enumerate(rec["cells"]):
        key=f"{category}_k{cell['k']}_s{cell['seed']}"
        receipt=out/(key+".json")
        identity=dict(source=core.sha(__file__),prediction=seal["classes"][category],decisions=cell["decisions"],
                      evaluator=SOURCE_HASH,compute_aupro=SUB_HASH,protocol=core.sha(HERE/"public_native_protocol.md"))
        if receipt.is_file():
            prior=core.read(receipt)
            assert prior["identity"]==identity
            result+=prior["rows"]
            continue
        zpath=PUB/"decisions"/f"{key}.npz"
        assert core.sha(zpath)==cell["decisions"]
        with np.load(zpath) as z:
            assert z["ids"].tolist()==ids
            decisions=[dict(img_path=n,z_ref=float(z["z_ref"][i]),z_free=float(z["z_free"][i]),
                       boxes=zboxes.tolist(),logits=zlogits.tolist())
                       for i,(n,zboxes,zlogits) in enumerate(zip(names,z["boxes"],z["logits"],strict=True))]
        image_score=scores[:,j,cols.index("hicrop")].tolist()
        with tempfile.TemporaryDirectory(dir=HERE/"scratch") as temp:
            path=Path(temp)
            (path/f"{category}.json").write_text(json.dumps(decisions))
            (path/f"imgscores_{category}.json").write_text(json.dumps(dict(paths=names,img_true=y.tolist(),img_pred=image_score)))
            raw=np.empty((len(ids),672,672),np.float16)
            for i in range(len(ids)):
                raw[i]=cv2.resize(maps[i,j,rec["methods"].index("hicrop")],(672,672),interpolation=cv2.INTER_LINEAR)
            np.savez(path/f"imgmaps_{category}.npz",maps=raw,gts=gt)
            del raw
            saved=sys.argv
            try:
                sys.argv=[str(AUTHOR/"evaluate.py"),str(path),str(path),"--subspacead",str(SUB/"code"),
                          "--classes",category]
                with (out/(key+".log")).open("w") as log, redirect_stdout(log):
                    values=runpy.run_path(str(AUTHOR/"evaluate.py"))["res"]
            finally:
                sys.argv=saved
        rows=[]
        for suffix,name in ((0,"hicrop"),(1,"hicrop_verdict")):
            vals=[values[f+str(suffix)][0] for f in ("ia","ip","pa","pro")]
            original=scores[:,j,cols.index(name)]
            assert abs(roc_auc_score(y,original)-vals[0]) < 1e-12
            assert abs(average_precision_score(y,original)-vals[1]) < 1e-12 and np.isfinite(vals).all()
            rows.append(dict(dataset="visa",category=category,k=cell["k"],seed=cell["seed"],method=name,
                             **dict(zip(FIELDS,vals,strict=True))))
        core.save(receipt,dict(identity=identity,rows=rows))
        result+=rows
        print("NATIVE_VERDICT_EVALUATED",key,flush=True)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=8)
    a=p.parse_args()
    assert core.sha(AUTHOR/"evaluate.py")==SOURCE_HASH and core.sha(AUTHOR/"verdictad/fuse.py")==FUSE_SHA
    assert core.sha(SUB/"code/main.py")==SUB_HASH
    cats=list(core.read(PUB/"metrics/seal.json")["classes"])
    assert len(cats)==12
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        rows=[r for group in pool.map(compare,cats) for r in group]
    out=PUB/"native_metrics"
    assert len(rows)==216
    csv_out(out/"per_class_seed.csv",rows)
    seeds=aggregate(rows,("dataset","k","method","seed"),FIELDS)
    csv_out(out/"per_seed.csv",seeds)
    csv_out(out/"summary.csv",aggregate(seeds,("dataset","k","method"),FIELDS))
    core.save(out/"verified.json",dict(cells=108,score_seal=core.sha(PUB/"metrics/seal.json"),
              protocol=core.sha(HERE/"public_native_protocol.md"),source=core.sha(__file__),
              verdictad_source=SOURCE_HASH,subspacead_source=SUB_HASH,summary=core.sha(out/"summary.csv"),
              cells_sha={p.name:core.sha(p) for p in sorted((out/"cells").glob("*.json"))}))
