"""Run the frozen all-shot extension with shared exact feature extraction."""
import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/"hicrop_budget_study_20261120"
sys.path.insert(0,str(BASE))
from score_budget import configure, core, dataset, encode, forward, images, legacy, render, score
from score_pca import fit as fit_pca

SHOTS=(1,2,8)
SEEDS=(0,1,2)
GEOMS=("w840","crop")
RULES=("nn","pca")
OLD_ROOT=Path.home()/"projects/related_baselines_setup_20261117"


def snap():
    args=["nvidia-smi","--id="+os.environ["CUDA_VISIBLE_DEVICES"],
          "--query-gpu=name,uuid,memory.free,utilization.gpu,temperature.gpu",
          "--format=csv,noheader,nounits"]
    return subprocess.check_output(args,text=True).strip()


def stamp(ds,manifest,source):
    return dict(dataset=ds,manifest=manifest,protocol=core.sha(HERE/"protocol.md"),
                producer=core.sha(Path(__file__)),reference_scorer=core.sha(BASE/"score_budget.py"),
                scoring_pca=core.sha(BASE/"score_pca.py"),host=core.sha(BASE/"budget_host.py"),
                original_protocol=core.sha(BASE/"protocol.md"),core=core.sha(core.__file__),
                foreground=core.sha(legacy.geometry.__file__),backbones=core.sha(legacy.BACK),
                crop_nn_seal=core.sha(source/"complete.json"),weight=core.WEIGHT_SHA)


def source_ds(ds):
    path=OLD_ROOT/("course_runtime" if ds=="visa" else "mvtec_course_20261118")/"hifusion_native_grids"
    return path


def cohorts(ds,meta,source,cat,manifest,allow4=False):
    ks=(1,2,4,8) if allow4 else SHOTS
    caps={str(k):[meta["seeds"][str(s)][str(k)]["references"] for s in SEEDS] for k in ks}
    ids=meta["test"]; cal=meta["seeds"]["0"]["4"]["calibration"]
    assert len(cal)==20 and len(ids+cal)==len(set(ids+cal))
    all_refs={x for k in ("1","2","4","8") for s in SEEDS for x in meta["seeds"][str(s)][k]["references"]}
    assert all(len(set(caps[str(k)][s]))==k and not set(caps[str(k)][s])&set(ids+cal) and
               meta["seeds"][str(s)][str(k)]["calibration"]==cal for k in ks for s in SEEDS)
    assert all(set(meta["seeds"][str(s)][str(k)]["references"]) <= set(meta["seeds"][str(s)][str(n)]["references"])
               for s in SEEDS for k,n in ((1,2),(2,4),(4,8)))
    idx=core.read(source/cat/"index.json")
    assert idx["manifest_sha256"]==manifest and set(idx["refs"])==all_refs
    old_ids=idx["query_images"]
    assert old_ids[:20]==cal and old_ids[-len(ids):]==ids and len(old_ids)==len(set(old_ids))
    if ds=="mvtec": assert old_ids==cal+ids
    return caps,ids,cal


def bank_features(net,rgb,allrefs,geom):
    d={}
    for x in allrefs:
        arr,_=images(rgb/x,geom)
        d[x]=F.normalize(encode(net,legacy.rotate(arr,arr[0].shape[0])),dim=-1).flatten(0,1)
    return d


def shared_nn(q, bank, num_ref, tokens_per_ref):
    parts=[]
    for b in q.split(256):
        parts.append((b@bank.T).view(len(b),num_ref,tokens_per_ref).amax(2))
    return torch.cat(parts)


def score_pca(q,states,n_views,side):
    # One D2H transfer for all nine K/seed residuals.
    z=torch.stack([score(q,p,"pca") for p in states])
    return z.reshape(len(states)//3,3,n_views,side,side).cpu().numpy()


def materialize(net,rgb,refs,geom,ks):
    used=sorted({x for k in ks for rr in refs[str(k)] for x in rr})
    one=bank_features(net,rgb,used,geom)
    pca=[]
    for k in ks:
        for rr in refs[str(k)]:
            pca.append(fit_pca(torch.cat([one[x] for x in rr]),"pca"))
    return used,one,pca


def nn_candidates(q,whole_all,names,refs,ks,tokens):
    maxes=shared_nn(q,whole_all,len(names),tokens)
    return torch.stack([(1-maxes[:,[names.index(r) for r in rr]].amax(1)).clamp_min(0)
                        for k in ks for rr in refs[str(k)]])


def rgb_views(rgb,name,net):
    with Image.open(rgb/name) as f:
        z=f.convert("RGB");wh=z.size
        maskimg=np.asarray(z.resize((448,448),Image.Resampling.BILINEAR))
        wide=np.asarray(z.resize((840,840),Image.Resampling.BILINEAR))
        local=[np.asarray(z.crop(b).resize((448,448),Image.Resampling.BILINEAR)) for b in core.boxes(*wh)]
    w=encode(net,[maskimg])
    keep=legacy.geometry.foreground_mask(w[0].cpu().numpy(),legacy.BACK)
    a=F.normalize(encode(net,[wide]),dim=-1).flatten(0,1)
    b=F.normalize(encode(net,local),dim=-1).flatten(0,1)
    return a,b,keep,wh


def smoke(ds, net, spec,rgb,manifest,source):
    cat=next(iter(spec)); meta=spec[cat]
    ks=(1,2,4,8)
    refs,ids,cal=cohorts(ds,meta,source,cat,manifest,True)
    checks=[]
    for name in (cal[0],ids[0]):
        q_w,q_c,keep,wh=rgb_views(rgb,name,net)
        with np.load(source/cat/(legacy.key(name)+".npz"),allow_pickle=False) as o:
            assert o["image"].item()==name and tuple(o["wh"])==wh
            np.testing.assert_array_equal(keep,o["keep"])
            cached=o["H"]
        record={"image":name,"max_abs":{}}
        for geom,q,v,n in (("w840",q_w,1,60),("crop",q_c,4,32)):
            names,banks,pca=materialize(net,rgb,refs,geom,ks)
            allb=torch.cat([banks[x] for x in names])
            z=nn_candidates(q,allb,names,refs,ks,len(banks[names[0]])).reshape(4,3,v,n,n)
            direct=torch.stack([score(q,torch.cat([banks[x] for x in rr]),"nn") for k in ks for rr in refs[str(k)]]).reshape(z.shape)
            err=float(abs(z-direct).max().cpu())
            assert err<3e-6,(ds,geom,name,err)
            record["max_abs"][geom+"_decomposed_nn"]=err
            if geom=="crop":
                err=float(np.max(abs(z.cpu().numpy().transpose(1,0,2,3,4)-cached)))
                assert err<2e-5,(ds,geom,name,err)
                record["max_abs"]["crop_nn_archive"]=err
            if name==ids[0]:
                for rule in RULES:
                    if ds=="visa" and rule=="nn":
                        continue
                    p=BASE/"scores"/ds/rule/cat/(legacy.key(name)+"_"+geom+".npz")
                    old_index=core.read(p.parent/"complete.json")
                    assert old_index["files"][name][geom]==core.sha(p)
                    with np.load(p,allow_pickle=False) as x:
                        np.testing.assert_array_equal(keep,x["keep"])
                        old=x["grid"]
                    new=z[2].cpu().numpy() if rule=="nn" else score_pca(q,pca,v,n)[2]
                    err=float(np.max(abs(new-old)))
                    assert err<2e-5,(ds,geom,rule,name,err)
                    record["max_abs"][geom+"_"+rule+"_K4_archive"]=err
            del banks,allb,pca,z,direct
        checks.append(record)
    return checks


def timed_paths(net,rgb,cal,refs,bankset,g,states,cat_idx):
    rows=[]
    for i,k in enumerate(SHOTS):
        ns=torch.cat([bankset[x] for x in refs[str(k)][0]])
        for pos,rule in enumerate(RULES if (cat_idx+i)%2==0 else RULES[::-1]):
            state=ns if rule=="nn" else states[i*3]
            vals=[]
            for im in cal[:2]+cal:
                torch.cuda.synchronize()
                t=time.perf_counter()
                a,keep,wh=forward(net,rgb/im,g,[state],rule)
                x=core.top(render(a[0],keep,wh))
                torch.cuda.synchronize()
                vals.append([im,time.perf_counter()-t,float(x)])
            rows.append(dict(k=k,seed=0,geometry=g,rule=rule,order=pos+1,
                             seconds=vals[2:],warmups=vals[:2]))
        del ns
    return rows


def produce(ds,net,args,spec,rgb,hashes,manifest,source):
    dest=HERE/"scores"/ds
    dest.mkdir(parents=True,exist_ok=True)
    identity=stamp(ds,manifest,source)
    classes=list(spec)
    seals={}
    for cat_idx,cat in enumerate(classes):
        target=dest/cat
        idx=target/"complete.json"
        if idx.exists():
            assert core.read(idx)["identity"]==identity
            seals[cat]=core.sha(idx)
            continue
        refs,ids,cal=cohorts(ds,spec[cat],source,cat,manifest)
        target.mkdir(exist_ok=True)
        for n in set(sum(sum(refs.values(),[]),[])+ids+cal):
            assert core.sha(rgb/n)==hashes[n],n
        start=time.monotonic()
        print("BEGIN",ds,cat,len(ids),snap(),flush=True)
        banks={}
        pca={}
        timing=[]
        # Both geometries receive identical inputs and old standalone forward/timing.
        geom_order=GEOMS if cat_idx%2==0 else GEOMS[::-1]
        torch.cuda.reset_peak_memory_stats()
        for geom in geom_order:
            names,bank,states=materialize(net,rgb,refs,geom,SHOTS)
            pca[geom]=states
            timing+=timed_paths(net,rgb,cal,refs,bank,geom,states,cat_idx)
            if geom=="w840":
                banks[geom]=(names,torch.cat([bank[x] for x in names]),len(bank[names[0]]))
            del bank
        names,whole_all,tokens=banks["w840"]
        files={}
        for i,name in enumerate(ids):
            qw,qc,keep,wh=rgb_views(rgb,name,net)
            oldpath=source/cat/(legacy.key(name)+".npz")
            with np.load(oldpath,allow_pickle=False) as old:
                assert old["image"].item()==name and tuple(old["wh"])==wh
                np.testing.assert_array_equal(old["keep"],keep)
            wnn=nn_candidates(qw,whole_all,names,refs,SHOTS,tokens).reshape(3,3,1,60,60).cpu().numpy()
            wp=score_pca(qw,pca["w840"],1,60)
            cp=score_pca(qc,pca["crop"],4,32)
            assert all(np.isfinite(x).all() and x.min()>=0 for x in (wnn,wp,cp))
            path=target/(legacy.key(name)+".npz")
            tmp=path.with_suffix(".tmp.npz")
            np.savez(tmp,w840_nn=wnn,w840_pca=wp,crop_pca=cp,keep=keep,wh=wh,image=name)
            tmp.replace(path)
            files[name]={"new_raw":core.sha(path),"crop_nn_original_raw":core.sha(oldpath)}
            if (i+1)%40==0:
                print("QUERY",ds,cat,i+1,len(ids),round(time.monotonic()-start,1),flush=True)
        timing_identity={"gpu":os.environ.get("CUDA_VISIBLE_DEVICES"),"gpu_name":torch.cuda.get_device_name(),
                         "torch":torch.__version__,"pid":os.getpid(),"before_after_snap":snap(),
                         "cpu_threads":torch.get_num_threads()}
        data=dict(identity=identity,refs=refs,ids=ids,calibration=cal,files=files,standalone_timing=timing,
                  timing_env=timing_identity,source_class_index=core.sha(source/cat/"index.json"),
                  peak_gpu_bytes=torch.cuda.max_memory_allocated(),wall_s=time.monotonic()-start)
        core.save(idx,data)
        seals[cat]=core.sha(idx)
        print("COMPLETE",ds,cat,round(data["wall_s"],2),flush=True)
        del pca,banks,whole_all
        torch.cuda.empty_cache()
        if args.max_new_classes is not None:
            args.max_new_classes-=1
            if args.max_new_classes<=0 and len(seals)<len(classes):
                return
    assert set(seals)==set(classes)
    core.save(dest/"seal.json",{"status":"SCORES_COMPLETE","identity":identity,"classes":seals,
                                "gpu":os.environ["CUDA_VISIBLE_DEVICES"],"new_query_views":[448,840,"four 448 tiles"],
                                "crop_cosine_source":"sealed full native grid", "shots":SHOTS,"seeds":SEEDS})


def main():
    p=argparse.ArgumentParser()
    p.add_argument("ds",choices=["visa","mvtec"])
    p.add_argument("stage",choices=["smoke","produce"])
    p.add_argument("--max-new-classes",type=int)
    args=p.parse_args()
    assert torch.cuda.device_count()==1
    spec,rgb,hashes,manifest=dataset(args.ds)
    source=source_ds(args.ds)
    assert core.read(source/"complete.json")["manifest_sha256"]==manifest
    net=configure("cuda")
    cv2.setNumThreads(1)
    with torch.inference_mode():
        if args.stage=="smoke":
            checks=smoke(args.ds,net,spec,rgb,manifest,source)
            core.save(HERE/f"smoke_{args.ds}.json",{"status":"PASS","identity":stamp(args.ds,manifest,source),
                       "checks":checks,"gpu":os.environ.get("CUDA_VISIBLE_DEVICES"),"telemetry":snap()})
            print("SMOKE_PASS",args.ds,checks,flush=True)
        else:
            gate=core.read(HERE/f"smoke_{args.ds}.json")
            assert gate["status"]=="PASS" and gate["identity"]==stamp(args.ds,manifest,source)
            produce(args.ds,net,args,spec,rgb,hashes,manifest,source)

if __name__=="__main__":
    main()
