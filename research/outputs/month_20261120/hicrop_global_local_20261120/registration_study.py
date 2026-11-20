"""Seal and evaluate geometrically conditioned localization on frozen course draws."""
import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import cv2
import numpy as np
from PIL import Image
import torch

from evaluate import PIX, RUNTIME, aggregate, csv_out, f1_hist, truth
from local_branch import native
from public_evaluate import module
from registration import factors, keypoints, reference_index, transform
from score import HERE, core, manifest


METHODS = ("visual_map", "registered", "misregistered")


def folder(ds, shots):
    return HERE / "metrics" / ("registration_" + ds + "_" + "-".join(map(str, shots)))


def rgb448(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize((448,448),Image.Resampling.BILINEAR))


@torch.inference_mode()
def produce(ds, shots, categories):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    m, rgb, hashes, mh = native.dataset(ds)
    model, _, _, weight = native.load_models("v2")
    sift = cv2.SIFT_create(nfeatures=900)
    out = folder(ds, shots)
    out.mkdir(parents=True,exist_ok=True)
    stamp = dict(protocol=core.sha(HERE/"registration_protocol.md"), scorer=core.sha(__file__),
                 registration=core.sha(HERE/"registration.py"), manifest=mh, weight=weight)
    for category in categories or sorted(m):
        meta = m[category]
        receipt = out/(category+".json")
        dest = out/(category+".npz")
        if receipt.is_file():
            rec=core.read(receipt)
            assert rec["identity"]==stamp and rec["sha256"]==core.sha(dest)
            continue
        cells = [(k,s,meta["seeds"][str(s)][str(k)]["references"]) for k in shots for s in range(3)]
        names = sorted(set(n for _,_,group in cells for n in group))
        ids = meta["test"]
        assert set(names).isdisjoint(ids) and all(core.sha(rgb/n)==hashes[n] for n in [*names,*ids])
        refs = [rgb448(rgb/n) for n in names]
        normal = []
        for v in refs:
            points, desc = keypoints(cv2.cvtColor(v,cv2.COLOR_RGB2GRAY),sift)
            normal.append((points,reference_index(desc)))
        norm_tokens = torch.as_tensor(native.legacy.encode(model,refs),device="cuda")
        indices = [[names.index(n) for n in group] for _,_,group in cells]
        fields = np.ones((len(ids),len(cells),2,32,32),np.float32)
        accepted = np.zeros((len(ids),len(names)),bool)
        for offset in range(0,len(ids),8):
            images = [rgb448(rgb/n) for n in ids[offset:offset+8]]
            tokens = torch.as_tensor(native.legacy.encode(model,images),device="cuda")
            for b,image in enumerate(images):
                i = offset+b
                query = keypoints(cv2.cvtColor(image,cv2.COLOR_RGB2GRAY),sift)
                maps = {}
                for r,ref in enumerate(normal):
                    affine = transform(query,ref)
                    if affine is not None:
                        maps[r] = factors(tokens[b],norm_tokens[r],affine)
                        accepted[i,r] = True
                for j,group in enumerate(indices):
                    valid = [maps[r] for r in group if r in maps]
                    if valid:
                        fields[i,j] = np.minimum.reduce(valid)
        assert np.isfinite(fields).all() and fields.min()>=1 and fields.max()<=2
        tmp = dest.with_suffix(".partial.npz")
        np.savez_compressed(tmp,ids=ids,normal_images=names,weights=fields,accepted=accepted)
        os.replace(tmp,dest)
        core.save(receipt,dict(identity=stamp,sha256=core.sha(dest),cells=cells,
                  valid_queries=[int(accepted[:,ix].any(1).sum()) for ix in indices],queries=len(ids)))
        print("REGISTERED_FIELDS",category,accepted.sum(),len(ids)*len(names),flush=True)


def eval_category(category, ds, shots):
    cv2.setNumThreads(1)
    out=folder(ds,shots)
    rec=core.read(out/(category+".json"))
    assert core.sha(out/(category+".npz"))==rec["sha256"]
    with np.load(out/(category+".npz")) as data:
        ids=data["ids"].tolist()
        weights=data["weights"]
    meta=manifest(ds)[0][category]
    assert ids==meta["test"]
    route=core.read(HERE/"metrics/fallback/routes.json")["draws"]
    rgb,labels=truth(ds)
    ev=module("histogram",RUNTIME/"crop6_evaluate.py")
    with (HERE/"metrics/fallback/per_class_seed.csv").open() as stream:
        baseline={(int(r["k"]),int(r["seed"])):r for r in csv.DictReader(stream) if r["dataset"]==ds
                  and r["category"]==category and r["method"]=="normal_fallback"}
    rows=[]
    for j,(k,seed,refs) in enumerate(rec["cells"]):
        assert refs==meta["seeds"][str(seed)][str(k)]["references"]
        full=route[f"{ds}/{category}/{k}/{seed}"]["full"]
        src=HERE/("support_maps" if full else "boundaries")/ds/category/f"k{k}"
        seal=core.read(src/"complete.json")
        a=0 if full else 2
        base=np.load(src/"heat.npy",mmap_mode="r")[:,seed,a]
        upper=seal["upper"][seed][a]*1.0001+1e-8 if full else float(base.max()*np.float32(1.0001)+np.float32(1e-8))
        hist=[[ev.PixelHistogram(0.,upper*(1 if m==0 else 2),n) for n in (65536,131072)] for m in range(3)]
        for i,name in enumerate(ids):
            gt=np.zeros((448,448),bool)
            if labels[name][0]:
                _,mask,h=labels[name]
                assert core.sha(rgb/mask)==h
                with Image.open(rgb/mask) as im:
                    gt=np.asarray(im.convert("L").resize((448,448),Image.Resampling.NEAREST))>0
            _,count,_,w=ev.components(gt)
            for m,pair in enumerate(hist):
                x=base[i]
                if m:
                    x=x*cv2.resize(weights[i,j,m-1],(448,448),interpolation=cv2.INTER_LINEAR)
                for histo in pair:
                    histo.add(x,gt,w,count)
        for m,method in enumerate(METHODS):
            low,high=[dict(h.result(),pixel_f1_max=f1_hist(h)) for h in hist[m]]
            if m==0:
                assert max(abs(float(baseline[k,seed][f])-low[f]) for f in PIX)<.00001
            rows.append(dict(dataset=ds,category=category,k=k,seed=seed,method=method,
                        valid_queries=rec["valid_queries"][j],queries=len(ids),**{f:low[f] for f in PIX},
                        bin_delta=max(abs(low[f]-high[f]) for f in PIX)))
    print("REGISTERED_EVALUATED",category,flush=True)
    return rows


def evaluate(ds,shots,workers):
    out=folder(ds,shots)
    cats=sorted(manifest(ds)[0])
    stamps={}
    map_hashes={}
    for c in cats:
        stamps[c]=core.sha(out/(c+".json"))
        for k in shots:
            src=HERE/"boundaries"/ds/c/f"k{k}"
            map_hashes[f"{c}/{k}"]=core.sha(src/"heat.npy")
            assert map_hashes[f"{c}/{k}"]==core.read(src/"complete.json")["heat"]
            if any(core.read(HERE/"metrics/fallback/routes.json")["draws"][f"{ds}/{c}/{k}/{s}"]["full"] for s in range(3)):
                support=HERE/"support_maps"/ds/c/f"k{k}"
                map_hashes[f"{c}/{k}/full"]=core.sha(support/"heat.npy")
                assert map_hashes[f"{c}/{k}/full"]==core.read(support/"complete.json")["files"]["heat.npy"]
    core.save(out/"seal.json",dict(receipts=stamps,base_maps=map_hashes,
                                  route=core.sha(HERE/"metrics/fallback/routes.json")))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=[r for group in pool.map(partial(eval_category,ds=ds,shots=shots),cats) for r in group]
    seeds=aggregate(rows,("dataset","k","method","seed"),PIX)
    means=aggregate(seeds,("dataset","k","method"),PIX)
    csv_out(out/"per_class_seed.csv",rows)
    csv_out(out/"per_seed.csv",seeds)
    csv_out(out/"summary.csv",means)
    r={(v["k"],v["method"]):v for v in means}
    advance=all(r[k,METHODS[1]][m]>max(r[k,METHODS[0]][m],r[k,METHODS[2]][m])
                for k in shots for m in ("pixel_ap","aupro_030")) and all(
                r[k,METHODS[1]][m]>=r[k,METHODS[0]][m] for k in shots for m in ("pixel_auroc","pixel_f1_max"))
    assert len(rows)==len(cats)*len(shots)*3*len(METHODS)
    core.save(out/"verified.json",dict(cells=len(rows)//len(METHODS),advance=advance,summary=core.sha(out/"summary.csv"),
              seal=core.sha(out/"seal.json"),max_bin_delta=max(r["bin_delta"] for r in rows)))
    print("REGISTRATION_RESULT",ds,shots,advance,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("score","evaluate"))
    p.add_argument("dataset",choices=("visa","mvtec"))
    p.add_argument("--shots",type=int,nargs="+",default=[1,4])
    p.add_argument("--categories",nargs="+")
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    if a.stage=="score":
        produce(a.dataset,a.shots,a.categories)
    else:
        assert not a.categories
        evaluate(a.dataset,a.shots,a.workers)
