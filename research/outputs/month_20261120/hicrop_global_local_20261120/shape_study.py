"""Score and evaluate the fixed foreground-restoration and image-scaling ablation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.util
import os

import cv2
import numpy as np
from PIL import Image

from evaluate import PIX, RUNTIME, aggregate, csv_out, f1_hist, truth
from score import HERE, SEEDS, archived_grid_paths, check_index, core, image_key, manifest, open_global
from shape import shape_readout


def score_one(task):
    ds,cat,k = task
    cv2.setNumThreads(1)
    meta,msha = manifest(ds)
    meta = meta[cat]
    refs = [meta["seeds"][str(s)][str(k)]["references"] for s in SEEDS]
    names = meta["seeds"]["0"][str(k)]["calibration"] + meta["test"]
    root = HERE/"predictions"/ds/cat/f"k{k}"
    receipt = core.read(root/"complete.json")
    assert receipt["references"] == refs and receipt["query_ids"] == names and receipt["identity"]["manifest"] == msha
    assert core.sha(root/"scores.npz") == receipt["files"]["scores.npz"]
    with np.load(root/"scores.npz") as z:
        assert z["ids"].tolist() == names and z["fields"].tolist()[0] == "hicrop_global"
        verdict = z["scores"][:,:,0]
    dest = HERE/"shapes"/ds/cat/f"k{k}"
    dest.mkdir(parents=True,exist_ok=True)
    stamp = dict(formula=core.sha(HERE/"shape.py"),protocol=core.sha(HERE/"shape_protocol.md"),
                 prior=core.sha(root/"complete.json"),producer=core.sha(__file__))
    if (dest/"complete.json").exists():
        assert core.read(dest/"complete.json")["identity"] == stamp
        return str(dest/"complete.json")
    archived = ds == "visa" and k in (1,4)
    if archived:
        paths = archived_grid_paths(k)
        index = [check_index(p,cat,names,refs) for p in paths]
    else:
        folder = HERE/"grids"/ds/cat/f"k{k}"
        index = core.read(folder/"complete.json")
        assert index["ids"] == names and index["refs"] == refs
    global_files = [open_global(ds,cat,k,s,names,refs[s]) for s in SEEDS]
    hashers = [hashlib.sha256() for s in SEEDS]
    out = np.lib.format.open_memmap(dest/"maps.partial.npy",mode="w+",dtype="float32",shape=(len(names),3,448,448))
    scales = np.empty(verdict.shape,np.float64)
    max_error = 0.
    for i,name in enumerate(names):
        key = image_key(name)+".npz"
        if archived:
            data = []
            for p,idx in zip(paths,index,strict=True):
                f = p/cat/key
                assert core.sha(f) == idx[name]
                with np.load(f) as z:
                    assert z["image"].item() == name
                    data.append((z["crop"],tuple(z["wh"]),z["keep"]))
            early,wh,keep = data[0]
            late,wh2,keep2 = data[1]
            assert wh == wh2 and np.array_equal(keep,keep2)
        else:
            f = folder/key
            assert core.sha(f) == index["hashes"][name]
            with np.load(f) as z:
                assert z["image"].item() == name
                early,late,wh,keep = z["early"],z["late"],tuple(z["wh"]),z["keep"]
        for s in SEEDS:
            p = global_files[s][i]
            hashers[s].update(p.name.encode())
            hashers[s].update(bytes.fromhex(core.sha(p)))
            with np.load(p) as z:
                result,scale = shape_readout(early[s],late[s],wh,keep,z["anomaly_map"],float(z["score"]),verdict[i,s])
            assert np.isfinite(result).all() and result.min() >= 0 and np.isfinite(scale)
            out[i,s] = result
            scales[i,s] = scale
            if i%35 == 0:
                max_error = max(max_error,abs(core.top(result*np.float32(scale))-verdict[i,s]))
    assert [h.hexdigest() for h in hashers] == receipt["branches"] and max_error < 1e-5
    out.flush()
    del out
    os.replace(dest/"maps.partial.npy",dest/"maps.npy")
    np.save(dest/"scales.npy",scales)
    core.save(dest/"complete.json",dict(identity=stamp,top_parity=max_error,
        files={f:core.sha(dest/f) for f in ("maps.npy","scales.npy")}))
    print("SHAPE_SEALED",ds,cat,k,flush=True)
    return str(dest/"complete.json")


def evaluate_one(task):
    ds,cat,k = task
    meta = manifest(ds)[0][cat]
    names = meta["test"]
    root,labels = truth(ds)
    dest = HERE/"shapes"/ds/cat/f"k{k}"
    meta_score = core.read(dest/"complete.json")
    assert all(core.sha(dest/f) == h for f,h in meta_score["files"].items())
    maps = np.load(dest/"maps.npy",mmap_mode="r")[20:]
    scale = np.load(dest/"scales.npy")[20:].astype(np.float32)
    assert maps.shape == (len(names),3,448,448)
    evspec=importlib.util.spec_from_file_location("metrics",RUNTIME/"crop6_evaluate.py")
    ev=importlib.util.module_from_spec(evspec)
    evspec.loader.exec_module(ev)
    bounds = maps.max(axis=(2,3))
    hi = [bounds.max(axis=0)*1.00001+1e-8,(bounds*scale).max(axis=0)*1.00001+1e-8]
    hists = {(s,a):[ev.PixelHistogram(0.,float(hi[a][s]),b) for b in (65536,131072)] for s in SEEDS for a in (0,1)}
    for i,n in enumerate(names):
        label,mask,msha = labels[n]
        gt = np.zeros((448,448),bool)
        if label:
            assert core.sha(root/mask) == msha
            with Image.open(root/mask) as f:
                gt = np.asarray(f.convert("L").resize((448,448),Image.Resampling.NEAREST))>0
        _,num,_,w = ev.components(gt)
        for s in SEEDS:
            for a,mp in enumerate((maps[i,s],maps[i,s]*scale[i,s])):
                for h in hists[s,a]:
                    h.add(mp,gt,w,num)
    rows = []
    for (s,a),pair in hists.items():
        metrics = [dict(h.result(),pixel_f1_max=f1_hist(h)) for h in pair]
        rows.append(dict(dataset=ds,category=cat,k=k,seed=s,method=("restored","verdict_scaled")[a],
                         **{m:metrics[0][m] for m in PIX},bin_delta=max(abs(metrics[0][m]-metrics[1][m]) for m in PIX)))
    print("SHAPE_EVALUATED",ds,cat,k,flush=True)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset",choices=["visa","mvtec"])
    p.add_argument("--shots",type=int,nargs="+",required=True)
    p.add_argument("--workers",type=int,default=10)
    a = p.parse_args()
    suffix = a.dataset+"_"+"-".join(map(str,a.shots))
    prior = core.read(HERE/f"seal_{suffix}.json")
    spec,_ = manifest(a.dataset)
    jobs = [(a.dataset,c,k) for c in spec for k in a.shots]
    assert len(prior) == len(jobs) and all(core.sha(HERE/f) == h for f,h in prior.items())
    dest = HERE/"metrics"/("shape_"+suffix)
    dest.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        receipts = list(pool.map(score_one,jobs))
        core.save(dest/"seal.json",{str(os.path.relpath(f,HERE)):core.sha(f) for f in receipts})
        rows = [r for group in pool.map(evaluate_one,jobs) for r in group]
    csv_out(dest/"per_class_seed.csv",rows)
    draws = aggregate(rows,("dataset","k","method","seed"),PIX)
    csv_out(dest/"per_seed.csv",draws)
    summary = aggregate(draws,("dataset","k","method"),PIX)
    for r in summary:
        for m in PIX:
            vals=[s[m] for s in draws if (s["k"],s["method"]) == (r["k"],r["method"])]
            r[m+"_sd"]=float(np.std(vals,ddof=1))
    csv_out(dest/"summary.csv",summary)
    core.save(dest/"verified.json",dict(max_bin_delta=max(r["bin_delta"] for r in rows),
                                       cells=len(jobs)*3,seal=core.sha(dest/"seal.json")))
