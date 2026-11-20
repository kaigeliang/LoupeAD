"""Evaluate full-bank HiCrop from the sealed four-shot VisA DINOv3 experiment."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "hifusion_backbone_k4_20261119"
sys.path.insert(0,str(SOURCE))
from produce import core, DATA, legacy

def run(cat):
    grid = SOURCE / "main"
    seal = core.read(grid/"seal.json")
    meta = core.read(legacy.MF)["classes"][cat]
    assert seal["status"] == "SCORES_SEALED"
    assert seal["identity"]["manifest"] == core.sha(legacy.MF) == legacy.EXPECT
    assert seal["identity"]["source"] == core.sha(SOURCE/"produce.py")
    folder = grid/cat
    assert core.sha(folder/"complete.json") == seal["classes"][cat]
    idx = core.read(folder/"complete.json")
    assert idx["identity"] == seal["identity"]
    ids = meta["seeds"]["0"]["4"]["calibration"] + meta["test"]
    assert idx["ids"] == ids and idx["refs"] == [meta["seeds"][str(s)]["4"]["references"] for s in (0,1,2)]
    full = legacy.BASE/"course_runtime/full_manifest.json"
    assert core.sha(full) == "044eccf099784b82fe9cdf29f4a8ca13dd59896eddffbdf0c81f9bfa58e2228c"
    rows = {r["image"]:r for r in core.read(full)["samples"]}
    evpath = legacy.BASE/"course_runtime/crop6_evaluate.py"
    spec = importlib.util.spec_from_file_location("metrics",evpath)
    ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
    hist = [[ev.PixelHistogram(0,2.0001,b) for b in (65536,131072)] for _ in range(3)]
    scores=[]
    fused=[]
    for name in meta["test"]:
        path = folder/(legacy.key(name)+".npz")
        assert core.sha(path) == idx["hashes"][name]
        gt=np.zeros((448,448),bool)
        row=rows[name]
        if row["label"]:
            mask=DATA/row["mask"]
            assert core.sha(mask)==row["mask_audit"]["sha256"]
            with Image.open(mask) as im: gt=np.asarray(im.convert("L").resize((448,448),Image.Resampling.NEAREST))>0
        _,n,_,weights=ev.components(gt)
        with np.load(path) as z:
            assert z["image"].item()==name
            h,w,keep,wh=z["crop"],z["whole"],z["keep"],tuple(z["wh"])
        cs=[]; fs=[]
        for s in range(3):
            c=core.stitch(h[s],wh,keep)
            assert np.isfinite(c).all() and c.min()>=0 and c.max()<2.0001
            for histogram in hist[s]: histogram.add(c,gt,weights,n)
            cs.append(core.top(c));fs.append(core.top(.5*c+.5*core.render_whole(w[s])))
        scores.append(cs);fused.append(fs)
    previous=core.read(grid/"results.json")
    assert previous["seal_sha"]==core.sha(grid/"seal.json")
    y=[rows[name]["label"] for name in meta["test"]]
    records=[]
    for s in range(3):
        anchor=next(r for r in previous["fresh_records"] if r["class"]==cat and r["arm"]=="v3_hi" and r["seed"]==s)
        assert abs(roc_auc_score(y,np.asarray(fused)[:,s])-anchor["image_auroc"])<1.e-12
        lo,hi=[histogram.result() for histogram in hist[s]]
        metrics=("pixel_auroc","pixel_ap","aupro_030")
        score=np.asarray(scores)[:,s]
        records.append(dict(category=cat,seed=s,**{m:lo[m] for m in metrics},image_auroc=roc_auc_score(y,score),image_ap=average_precision_score(y,score),
                            high_bins={m:hi[m] for m in metrics},fused_auc_anchor=anchor["image_auroc"]))
    return records

if __name__=="__main__":
    classes=sorted(core.read(legacy.MF)["classes"])
    with ProcessPoolExecutor(max_workers=3) as pool: cells=sum(pool.map(run,classes),[])
    assert len(cells)==36
    out=dict(cells=cells,source_seal_sha256=core.sha(SOURCE/"main/seal.json"),script_sha256=core.sha(Path(__file__)))
    (HERE/"v3_cells.json").write_text(json.dumps(out,indent=2)+'\n')
