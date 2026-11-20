"""Balanced patch matching and a nearest-neighbor comparison on identical whole-view features."""
import argparse
import hashlib
import json
from pathlib import Path
import os
import sys
import time

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parent


def digest(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(4<<20),b""):h.update(b)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def save(p,v):
    p=Path(p)
    tmp=p.with_suffix(".partial.json")
    tmp.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    os.replace(tmp,p)


def fields(model,images):
    levels=[]
    for i in range(0,len(images),4):
        x=torch.from_numpy(np.stack(images[i:i+4]).transpose(0,3,1,2).copy()).cuda().float()/255
        x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
        patches=F.normalize(model.get_intermediate_layers(x,n=3)[0],dim=-1)
        patches=patches.transpose(1,2).reshape(len(x),-1,32,32)
        levels.append(F.normalize(F.avg_pool2d(patches,2).flatten(2).transpose(1,2),dim=-1))
    return torch.cat(levels)


def read_rgb(path):
    with Image.open(path) as f:
        return np.asarray(f.convert("RGB").resize((512,512),Image.Resampling.BILINEAR))


def rotations(image):
    return [image if angle==0 else cv2.warpAffine(image,cv2.getRotationMatrix2D((256,256),angle,1.),
            (512,512),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_DEFAULT) for angle in range(0,360,45)]


def tail(x):
    return x.topk(max(1,x.shape[-1]//20),dim=-1).values.mean(-1)


def match(cost):
    kernel=torch.exp(-cost/.05)
    trans=kernel.transpose(-2,-1).contiguous()
    v=torch.ones_like(cost[:,:1,:]).transpose(-2,-1).contiguous()
    # Unit row and column sums assign every position the same mass.
    for step in range(1,4097):
        u=torch.bmm(kernel,v).reciprocal()
        v=torch.bmm(trans,u).reciprocal()
        if step in (30,60,120,250,500,1000,2000,4096):
            row_mass=u*torch.bmm(kernel,v)
            err=(row_mass-1).abs().amax().item()
            if err<.001: break
    plan=u*kernel*v.transpose(-2,-1)
    rows,cols=plan.sum(-1),plan.sum(-2)
    residual=max(float((rows-1).abs().max()),float((cols-1).abs().max()))
    if not residual<.0011:
        raise ArithmeticError(f"Unconverged transport marginal {residual:g}")
    weighted=plan*cost
    ot=(tail(weighted.sum(-1)/rows)+tail(weighted.sum(-2)/cols))*.5
    forward=tail(cost.amin(-1))
    reverse=tail(cost.amin(-2))
    return torch.stack((ot,(forward+reverse)*.5,forward,reverse),dim=-1),residual


def smoke():
    x=torch.tensor([[0.,0.,0.,1.]],device="cuda").T
    y=torch.tensor([[0.,1.,1.,1.]],device="cuda").T
    identity,_=match(torch.cdist(x[None],x[None]))
    changed,err=match(torch.cdist(x[None],y[None]))
    perm,_=match(torch.cdist(x.flip((0,))[None],y[None]))
    assert identity[0,0]<1e-4 and changed[0,0]>.5 and changed[0,1]==0 and torch.allclose(changed,perm,atol=1e-5)
    return dict(identity=float(identity[0,0]),imbalanced=float(changed[0,0]),nn=float(changed[0,1]),marginal=err)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--hashes",type=Path,required=True)
    p.add_argument("--rgb",type=Path,required=True)
    p.add_argument("--weight",type=Path,required=True)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--categories",nargs="*")
    a=p.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    assert digest(a.weight)=="c0089e8b5c02c67223cf517cb80fe8459d4382b82b44b9edf6f5d01ab48b4998"
    checks=smoke()
    print("MULTIPLICITY_CHECK",checks,flush=True)
    mf=read(a.manifest)
    hashes=read(a.hashes)
    sys.path.insert(0,str(a.source.resolve(strict=True)))
    from dinov3.hub.backbones import dinov3_vitb16
    model=dinov3_vitb16(pretrained=False)
    model.load_state_dict(torch.load(a.weight,weights_only=True,map_location="cpu"))
    model.eval().requires_grad_(False).cuda()
    shots=(1,2,4,8)
    seeds=(0,1,2)
    stamp=dict(source=digest(__file__),method=digest(ROOT/"transport_protocol.md"),manifest=digest(a.manifest),
               hashes=digest(a.hashes),weight=digest(a.weight),multiplicity=checks)
    out=ROOT/"transport_scores"/("mvtec" if mf.get("dataset")=="MVTec AD" else "visa")
    out.mkdir(parents=True,exist_ok=True)
    for cat in a.categories or mf["classes"]:
        meta=mf["classes"][cat]
        idx=out/f"{cat}.json"
        target=out/f"{cat}.npz"
        refs={f"{k}/{s}":meta["seeds"][str(s)][str(k)]["references"] for k in shots for s in seeds}
        if idx.exists():
            prev=read(idx)
            assert prev["identity"]==stamp and prev["hash"]==digest(target)
            continue
        names=meta["seeds"]["0"]["1"]["calibration"]+meta["test"]
        ordered=sorted({r for cell in refs.values() for r in cell})
        assert len(set(names))==len(names) and not set(ordered).intersection(names)
        assert all(len(set(v))==int(k.split("/")[0]) for k,v in refs.items())
        for k in shots:
            for s in seeds:
                assert refs[f"{k}/{s}"]==refs[f"8/{s}"][:k]
                assert meta["seeds"][str(s)][str(k)]["calibration"]==names[:20]
        for im in names+ordered:
            assert digest(a.rgb/im)==hashes[im]
        banks=torch.cat([fields(model,rotations(read_rgb(a.rgb/n))) for n in ordered])
        scores=np.empty((len(names),len(shots),len(seeds),4),np.float32)
        worst=0.
        start=time.monotonic()
        for i in range(0,len(names),4):
            queries=fields(model,[read_rgb(a.rgb/n) for n in names[i:i+4]])
            for j,q in enumerate(queries):
                parts=[]
                for b in banks.split(48):
                    cost=(1-q@b.transpose(1,2)).clamp(0,2)
                    values,err=match(cost)
                    parts.append(values)
                    worst=max(worst,err)
                by_ref=torch.cat(parts).view(len(ordered),8,4).amin(1).cpu().numpy()
                for ki,k in enumerate(shots):
                    for si,s in enumerate(seeds):
                        scores[i+j,ki,si]=by_ref[[ordered.index(r) for r in refs[f"{k}/{s}"]]].min(0)
            if i%40==0:
                print("TRANSPORT",cat,i+len(queries),len(names),flush=True)
        assert np.isfinite(scores).all() and scores.min()>=0
        tmp=target.with_suffix(".partial.npz")
        np.savez(tmp,ids=names,shots=shots,seeds=seeds,scores=scores,fields=("transport","symmetric_nn","forward_nn","reverse_nn"))
        os.replace(tmp,target)
        save(idx,dict(identity=stamp,category=cat,refs=refs,hash=digest(target),max_marginal_error=worst,seconds=time.monotonic()-start))
        print("SEALED",cat,flush=True)


if __name__=="__main__": main()
