"""Train, score and seal the paired and shuffled synthetic-residual heads."""
import argparse
import os

import cv2
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from evaluate import IMG,aggregate,csv_out,image_stats,truth
from direction import DIMS,RANK,fit,pair,rng_for
from score import CROSS,HERE,SEEDS,core,manifest
from local_branch import native

ARMS=("current","synthetic_direction","shuffled_direction")


def images(root,names,audit):
    out=[]
    for n in names:
        assert core.sha(root/n)==audit[n]
        with Image.open(root/n) as im:out.append(np.asarray(im.convert("RGB").resize((512,512),Image.Resampling.BILINEAR)))
    return out


def reference(model,source,n,mask):
    rotated=[np.ascontiguousarray(np.rot90(source,r)) for r in range(4)]
    clean=native.features(model,rotated,"v3")[0]
    examples=[]
    for j in range(12):
        rng=rng_for(n+f"/{j}")
        r=int(rng.integers(4))
        illum,defect,i=pair(rotated[r],np.rot90(mask,r),j,rng)
        examples.append((r,illum,defect,i))
    residuals=[]
    for offset in range(0,12,2):
        batch=examples[offset:offset+2]
        feats=native.features(model,[im for _,il,de,_ in batch for im in (il,de)],"v3")[0]
        for t,(r,_,_,indices) in enumerate(batch):
            a=feats[2*t,indices]
            positive=F.normalize(feats[2*t+1,indices]-a,dim=-1).cpu().numpy()
            negative=F.normalize(a-clean[r,indices],dim=-1).cpu().numpy()
            residuals.append((positive,negative))
    return clean.reshape(-1,DIMS),residuals


@torch.inference_mode()
def detect(ds,cats,shots):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
    meta,manifest_hash=manifest(ds)
    root=HERE.parent/"hiad_course_20261117/data" if ds=="visa" else CROSS/"mvtec/rgb"
    audit=core.read(HERE/"visa_rgb_allshots.json" if ds=="visa" else CROSS/"mvtec/image_hashes.json")
    rf=HERE/"support_references"/f"{ds}.npz"
    assert core.sha(rf)==core.read(rf.with_suffix(".json"))["sha"]
    with np.load(rf) as z:
        maskbank=dict(zip(z["ids"].tolist(),z["masks"],strict=True))
    model,masker,_,weight=native.load_models("v3")
    del masker
    base=HERE/"metrics"/f"prominence_{ds}"
    prior=core.read(base/"seal.json")["cells"]
    out=HERE/"directions"/ds/("-".join(map(str,shots)))
    out.mkdir(parents=True,exist_ok=True)
    for c in cats:
        m=meta[c]
        ids=m["seeds"]["0"][str(shots[0])]["calibration"]+m["test"]
        groups={(k,s):m["seeds"][str(s)][str(k)]["references"] for k in shots for s in SEEDS}
        identity=dict(protocol=core.sha(HERE/"direction_protocol.md"),method=core.sha(HERE/"direction.py"),
                      source=core.sha(__file__),manifest=manifest_hash,model=weight,reference_masks=core.sha(rf))
        rec=out/f"{c}.json"
        if rec.exists():
            old=core.read(rec)
            assert identity==old["identity"] and core.sha(out/f"{c}.npz")==old["scores"]
            continue
        refs=sorted(set(n for names in groups.values() for n in names))
        assert not set(refs).intersection(ids)
        encoded=[reference(model,img,n,maskbank[n]) for n,img in zip(refs,images(root,refs,audit),strict=True)]
        bank=torch.stack([entry[0] for entry in encoded])
        heads={}
        logs={}
        scores=np.zeros((len(ids),len(shots),3,len(ARMS)),np.float64)
        for j,k in enumerate(shots):
            path=base/f"{c}_k{k}.npz"
            assert core.sha(path)==prior[path.name]["scores"]
            with np.load(path) as z:
                assert z["ids"].tolist()==ids
                scores[:,j,:,0]=z["scores"][:,:,z["fields"].tolist().index("guided_prominence")]
            for s in SEEDS:
                refid=[refs.index(n) for n in groups[k,s]]
                both=[item for i in refid for item in encoded[i][1]]
                key=f"{ds}/{c}/{k}/{s}"
                fits=[fit(both,flag,key) for flag in (False,True)]
                heads[k,s]=(torch.tensor(refid,device="cuda"),[(torch.from_numpy(a).cuda(),b) for a,b in fits])
                logs[f"{k}/{s}"]=dict(references=groups[k,s],paired_tokens=sum(len(p) for p,_ in both),
                                       expected_normal_energy=[b for _,b in fits])
        for start in range(0,len(ids),4):
            q=native.features(model,images(root,ids[start:start+4],audit),"v3")[0]
            best=[];indices=[]
            for support in bank:
                value,idx=torch.max(torch.matmul(q,support.T),dim=2)
                best.append(value);indices.append(idx)
            similarity=torch.stack(best)
            index=torch.stack(indices)
            for j,k in enumerate(shots):
                for s in SEEDS:
                    ix,arms=heads[k,s]
                    sim,local=similarity[ix].max(0)
                    where=ix[local]
                    patch=index[ix].gather(0,local.unsqueeze(0))[0]
                    residual=F.normalize(q-bank[where,patch],dim=-1)
                    distance=(1-sim).clamp_min(0)
                    plain=distance.topk(10,dim=1).values.mean(1)
                    if start==0 and j==0 and s==0:
                        assert torch.max(torch.abs((q*bank[where,patch]).sum(-1)-sim)).item()<3e-5
                    for a,(axis,expected) in enumerate(arms,1):
                        energy=(residual@axis).square().sum(-1)
                        factor=((RANK/DIMS+energy)/(RANK/DIMS+expected)).clamp(.5,2.).sqrt()
                        val=(factor*distance).topk(10,dim=1).values.mean(1)
                        proportion=torch.where(plain>0,val/plain,torch.ones_like(val)).sqrt().cpu().numpy()
                        sl=slice(start,start+len(q))
                        scores[sl,j,s,a]=scores[sl,j,s,0]*proportion
        assert np.isfinite(scores).all() and (scores>=0).all()
        tmp=out/f"{c}.partial.npz"
        np.savez(tmp,scores=scores,ids=ids,shots=shots,fields=ARMS)
        path=out/f"{c}.npz"
        os.replace(tmp,path)
        core.save(rec,dict(identity=identity,fits=logs,scores=core.sha(path),category=c))
        print("DIRECTION_SEALED",ds,c,flush=True)


def evaluate(ds,shots):
    suffix="-".join(map(str,shots))
    root=HERE/"directions"/ds/suffix
    dest=HERE/"metrics"/f"direction_{ds}_{suffix}"
    dest.mkdir(parents=True,exist_ok=True)
    spec,_=manifest(ds)
    stamps={c:core.sha(root/f"{c}.json") for c in spec}
    core.save(dest/"seal.json",stamps)
    _,labels=truth(ds)
    rows=[]
    for c,m in spec.items():
        path=root/f"{c}.npz"
        rec=core.read(root/f"{c}.json")
        assert core.sha(path)==rec["scores"]
        with np.load(path) as z:
            assert z["ids"].tolist()[20:]==m["test"] and z["shots"].tolist()==shots and tuple(z["fields"])==ARMS
            scores=z["scores"]
        y=np.asarray([labels[n][0] for n in m["test"]],bool)
        for j,k in enumerate(shots):
            for s in SEEDS:
                assert rec["fits"][f"{k}/{s}"]["references"]==m["seeds"][str(s)][str(k)]["references"]
                for a,v in zip(ARMS,image_stats(y,scores[:,j,s]),strict=True):
                    rows.append(dict(dataset=ds,category=c,k=k,seed=s,method=a,**v))
    csv_out(dest/"per_class_seed.csv",rows)
    draws=aggregate(rows,("dataset","k","method","seed"),IMG)
    csv_out(dest/"per_seed.csv",draws)
    csv_out(dest/"summary.csv",aggregate(draws,("dataset","k","method"),IMG))
    core.save(dest/"verified.json",dict(cells=len(spec)*len(shots)*3,seal=core.sha(dest/"seal.json"),
              summary=core.sha(dest/"summary.csv"),source=core.sha(__file__)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("detect","evaluate"))
    p.add_argument("dataset",choices=("visa","mvtec"))
    p.add_argument("--shots",nargs="+",type=int,required=True)
    p.add_argument("--categories",nargs="+")
    a=p.parse_args()
    if a.action=="detect":
        detect(a.dataset,a.categories or list(manifest(a.dataset)[0]),a.shots)
    else:
        evaluate(a.dataset,a.shots)
