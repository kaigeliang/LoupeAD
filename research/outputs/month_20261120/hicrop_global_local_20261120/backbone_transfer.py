"""Swap only the crop features in the fixed HiCrop whole-image detector."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import os

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from evaluate import PIX, RUNTIME, aggregate, csv_out, f1_hist, truth
from boundary import ColorGuide
from local_branch import native
from prominence import image_score
from public_evaluate import IMG, module, rank
from readout import combine, project
from score import CROSS, HERE, SEEDS, core, image_key, manifest, open_global
from support import grid_canvas


SHOTS = (1, 4)
ENCODERS = ("v2", "wrn")
ARMS = ("v3", "v2", "wrn", "v2_v3")
OUT = HERE / "backbone_transfer"


def reconstruct(early, late, size, keep, guide, global_map, global_score, full):
    mask = .5 + .5*cv2.resize(keep.astype(np.float32), (448,448), interpolation=cv2.INTER_NEAREST)
    local = grid_canvas(early, late, size)
    half = np.cbrt(guide.project(local*mask)**2 * global_map)
    local_image = core.top(gaussian_filter(project(early, core.canvas_boxes(*size))*mask, 4))
    score = image_score(np.sqrt(local_image*global_score), half)
    heat = np.cbrt(guide.project(local)**2*global_map) if full else half
    return score, heat


def predict_class(job):
    ds, cat = job
    cv2.setNumThreads(1)
    meta, rgb, hashes, manifest_hash = native.dataset(ds)
    spec = meta[cat]
    ids = spec["test"]
    cells = [(k,s) for k in SHOTS for s in SEEDS]
    routes_file = HERE/"metrics/fallback/routes.json"
    routes = core.read(routes_file)["draws"]
    full = [routes[f"{ds}/{cat}/{k}/{s}"]["full"] for k,s in cells]
    refs = [spec["seeds"][str(s)][str(k)]["references"] for k,s in cells]
    assert all(ref==routes[f"{ds}/{cat}/{k}/{s}"]["references"] for ref,(k,s) in zip(refs,cells,strict=True))
    sources = {}
    by_encoder = {}
    for enc in ENCODERS:
        root = (CROSS/"common_retrieval" if enc=="wrn" else CROSS)/ds/enc
        ix = root/cat/"complete.json"
        seal = core.read(root/"seal.json")
        assert seal["classes"][cat]==core.sha(ix)
        detail=core.read(ix)
        assert detail["identity"]==seal["identity"] and detail["ids"]==ids and detail["identity"]["manifest"]==manifest_hash
        assert all(detail["refs"][str(s)][str(k)]==ref for ref,(k,s) in zip(refs,cells,strict=True))
        by_encoder[enc] = root/cat, detail
        sources[enc] = core.sha(ix)
    whole_files = []
    for ref,(k,s) in zip(refs,cells,strict=True):
        names=spec["seeds"][str(s)][str(k)]["calibration"]+ids
        paths=open_global(ds,cat,k,s,names,ref)
        signature=hashlib.sha256()
        for p in paths:
            signature.update(p.name.encode())
            signature.update(bytes.fromhex(core.sha(p)))
        receipt=core.read(HERE/"predictions"/ds/cat/f"k{k}"/"complete.json")
        assert signature.hexdigest()==receipt["branches"][s]
        sources[f"whole_{k}_{s}"]=signature.hexdigest()
        whole_files.append(paths[-len(ids):])
    safe=OUT/"predictions"/ds/cat
    safe.mkdir(parents=True,exist_ok=True)
    identity=dict(source=core.sha(__file__),protocol=core.sha(HERE/"backbone_transfer.md"), manifest=manifest_hash,
                  inputs=sources, refs=refs, routes=core.sha(routes_file))
    if (safe/"complete.json").is_file():
        stored=core.read(safe/"complete.json")
        assert stored["identity"]==identity and all(core.sha(safe/n)==h for n,h in stored["files"].items())
        return ds,cat,core.sha(safe/"complete.json")
    tmp=safe/"heat.partial.npy"
    heat=np.lib.format.open_memmap(tmp,mode="w+",dtype=np.float32,shape=(len(ids),len(cells),2,448,448))
    scores=np.zeros((len(ids),len(cells),2),np.float64)
    upper=np.zeros((len(cells),2))
    for i,name in enumerate(ids):
        assert core.sha(rgb/name)==hashes[name]
        with Image.open(rgb/name) as im:
            wh=im.size
            guide=ColorGuide(im.convert("RGB").resize((448,448),Image.Resampling.BILINEAR))
        grids={}
        masks=[]
        for enc,(folder,detail) in by_encoder.items():
            f=folder/(image_key(name)+".npz")
            assert core.sha(f)==detail["hashes"][name]
            with np.load(f) as z:
                assert z["image"].item()==name and tuple(z["wh"])==wh
                grids[enc]=z["grids"]
                masks.append(z["keep"])
        assert np.array_equal(*masks)
        for j,(k,s) in enumerate(cells):
            with np.load(whole_files[j][i]) as z:
                gm,gs=z["anomaly_map"],float(z["score"])
            for a,enc in enumerate(ENCODERS):
                early,late=grids[enc][s,SHOTS.index(k)]
                sc,field=reconstruct(early,late,wh,masks[0],guide,gm,gs,full[j])
                if i==0 and enc=="v2":
                    _,independent=combine(early,late,wh,masks[0],gm,gs)
                    pure=reconstruct(early,late,wh,masks[0],guide,gm,gs,False)[1]
                    assert abs(sc-image_score(independent[0],pure))<1e-7
                scores[i,j,a]=sc
                upper[j,a]=max(upper[j,a],float(field.max()))
                heat[i,j,a]=field
    assert np.isfinite(scores).all() and np.isfinite(upper).all() and np.all(upper>0)
    heat.flush()
    del heat
    os.replace(tmp,safe/"heat.npy")
    np.savez(safe/"scores.npz",ids=ids,scores=scores)
    core.save(safe/"complete.json",dict(identity=identity,cells=cells,full=full,upper=upper.tolist(),
              files={n:core.sha(safe/n) for n in ("scores.npz","heat.npy")}))
    print("BACKBONES_SEALED",ds,cat,flush=True)
    return ds,cat,core.sha(safe/"complete.json")


def evaluate_class(job):
    ds,cat,digest=job
    cv2.setNumThreads(1)
    src=OUT/"predictions"/ds/cat
    assert core.sha(src/"complete.json")==digest
    rec=core.read(src/"complete.json")
    assert all(core.sha(src/n)==h for n,h in rec["files"].items())
    with np.load(src/"scores.npz") as z:
        ids,alternatives=z["ids"].tolist(),z["scores"]
    new=np.load(src/"heat.npy",mmap_mode="r")
    rgb,lab=truth(ds)
    labels=np.array([bool(lab[n][0]) for n in ids])
    gt=[]
    for n in ids:
        mask=np.zeros((448,448),bool)
        if lab[n][0]:
            _,p,h=lab[n]
            assert core.sha(rgb/p)==h
            with Image.open(rgb/p) as im:
                mask=np.asarray(im.convert("L").resize((448,448),Image.Resampling.NEAREST))>0
        gt.append(mask)
    evaluator=module("pixel_histogram",RUNTIME/"crop6_evaluate.py")
    with (HERE/"metrics/fallback/per_class_seed.csv").open() as f:
        base={(int(r["k"]),int(r["seed"])):r for r in csv.DictReader(f)
              if (r["dataset"],r["category"],r["method"])==(ds,cat,"normal_fallback")}
    rows=[]
    for k in SHOTS:
        fixed=HERE/"boundaries"/ds/cat/f"k{k}"
        assert core.sha(fixed/"heat.npy")==core.read(fixed/"complete.json")["heat"]
        standard=np.load(fixed/"heat.npy",mmap_mode="r")[:,:,2]
        dense=None
        if any(rec["full"][j] for j,(kk,s) in enumerate(rec["cells"]) if k==kk):
            path=HERE/"support_maps"/ds/cat/f"k{k}"
            assert core.sha(path/"heat.npy")==core.read(path/"complete.json")["files"]["heat.npy"]
            dense=np.load(path/"heat.npy",mmap_mode="r")[:,:,0]
        old=HERE/"metrics"/("prominence_"+ds)/f"{cat}_k{k}.npz"
        assert core.sha(old)==core.read(old.parent/"seal.json")["cells"][old.name]["scores"]
        with np.load(old) as z:
            assert z["ids"].tolist()[-len(ids):]==ids
            prior=z["scores"][-len(ids):,:,z["fields"].tolist().index("guided_prominence")]
        for j,(kk,s) in enumerate(rec["cells"]):
            if kk!=k:
                continue
            maps=dense[:,s] if rec["full"][j] else standard[:,s]
            upper=max(maps.max(),*rec["upper"][j])*1.0001+1e-8
            hist=[[evaluator.PixelHistogram(0.,float(upper),n) for n in (65536,131072)] for a in ARMS]
            for i,mask in enumerate(gt):
                _,count,_,w=evaluator.components(mask)
                h0,h1,h2=maps[i],new[i,j,0],new[i,j,1]
                for hs,field in zip(hist,(h0,h1,h2,np.sqrt(h0*h1)),strict=True):
                    for h in hs:
                        h.add(field,mask,w,count)
            v3,v2,wrn=prior[:,s],alternatives[:,j,0],alternatives[:,j,1]
            ranks=rank(labels,np.stack((v3,v2,wrn,np.sqrt(v3*v2)),axis=1))
            for name,hs,rnk in zip(ARMS,hist,ranks,strict=True):
                low,high=[dict(h.result(),pixel_f1_max=f1_hist(h)) for h in hs]
                if name=="v3":
                    assert max(abs(low[m]-float(base[k,s][m])) for m in PIX)<.001
                    assert max(abs(rnk[m]-float(base[k,s][m])) for m in ("image_auroc","matched_recall"))<1e-10
                rows.append(dict(dataset=ds,category=cat,k=k,seed=s,method=name,**rnk,**{m:low[m] for m in PIX},
                                 bin_delta=max(abs(low[m]-high[m]) for m in PIX)))
    print("BACKBONES_EVALUATED",ds,cat,flush=True)
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=8)
    args=parser.parse_args()
    jobs=[(ds,c) for ds in ("visa","mvtec") for c in sorted(manifest(ds)[0])]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records=list(pool.map(predict_class,jobs))
        dest=OUT/"metrics"
        dest.mkdir(parents=True,exist_ok=True)
        core.save(dest/"seal.json",dict(records=records))
        rows=[r for group in pool.map(evaluate_class,records) for r in group]
    assert len(rows)==162*len(ARMS)
    seeds=aggregate(rows,("dataset","k","method","seed"),IMG+PIX)
    summary=aggregate(seeds,("dataset","k","method"),IMG+PIX)
    for name,table in (("per_class_seed",rows),("per_seed",seeds),("summary",summary)):
        csv_out(dest/(name+".csv"),table)
    core.save(dest/"verified.json",dict(cells=len(rows)//len(ARMS),source=core.sha(__file__),seal=core.sha(dest/"seal.json"),
              summary=core.sha(dest/"summary.csv"),max_bin_delta=max(r["bin_delta"] for r in rows)))
