"""Sealed paired depth-control grids on the original VisA and MVTec reference draws."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
BASE=HERE.parent.parent
sys.path.insert(0,str(HERE.parent))
sys.path.insert(0,str(BASE/"hicrop_dinov3_k1_20261119"))
from produce import core,legacy,STRONG,WEIGHT,EXPECTED_WEIGHT
import wrn_backend

SHOTS=(1,4)
SEEDS=(0,1,2)
WRN_SHA="95faca4d11227dddf8633dbb5ff6c8a9003c1aa5b8945c73834b8007b10950b8"

def dataset(which):
    if which=="visa":
        assert core.sha(legacy.MF)==legacy.EXPECT
        full=legacy.BASE/"course_runtime/full_manifest.json"
        assert core.sha(full)=="044eccf099784b82fe9cdf29f4a8ca13dd59896eddffbdf0c81f9bfa58e2228c"
        rows=core.read(full)["samples"]
        return core.read(legacy.MF)["classes"],legacy.DATA,{r["image"]:r["image_audit"]["sha256"] for r in rows},legacy.EXPECT
    receipt=core.read(HERE.parent/"frozen_receipt.json")
    assert core.sha(HERE.parent/"manifest.json")==receipt["manifest_sha256"]
    assert core.sha(HERE.parent/"mvtec/image_hashes.json")==receipt["hashes_sha256"]
    return core.read(HERE.parent/"manifest.json")["classes"],HERE.parent/"mvtec/rgb",core.read(HERE.parent/"mvtec/image_hashes.json"),receipt["manifest_sha256"]

def load_models(enc):
    if enc=="wrn":
        from torchvision.models import wide_resnet50_2
        p=legacy.BASE/"weights/torch-hub/checkpoints/wide_resnet50_2-95faca4d.pth"
        assert core.sha(p)==WRN_SHA
        net=wide_resnet50_2(weights=None)
        net.load_state_dict(torch.load(p,map_location="cpu",weights_only=True))
        assert core.sha(legacy.W)==core.WEIGHT_SHA
        masker=legacy.dinov2_vits14(pretrained=False)
        masker.load_state_dict(torch.load(legacy.W,map_location="cpu",weights_only=True))
        return net.eval().cuda(),masker.eval().cuda(),448,WRN_SHA
    assert core.sha(legacy.W)==core.WEIGHT_SHA
    mask=legacy.dinov2_vits14(pretrained=False)
    mask.load_state_dict(torch.load(legacy.W,map_location="cpu",weights_only=True))
    mask.eval().cuda()
    if enc=="v2":
        return mask,mask,448,core.WEIGHT_SHA
    assert core.sha(WEIGHT)==EXPECTED_WEIGHT
    net=torch.hub.load(str(STRONG/"source/dinov3"),"dinov3_vitb16",source="local",pretrained=False)
    net.load_state_dict(torch.load(WEIGHT,map_location="cpu",weights_only=True))
    return net.eval().cuda(),mask,512,EXPECTED_WEIGHT

def wrn_features(net,x):
    x=net.layer1(net.maxpool(net.relu(net.bn1(net.conv1(x)))))
    levels=[]
    for stage in (net.layer2,net.layer3):
        taps=[]
        for i,block in enumerate(stage):
            x=block(x)
            if i in (len(stage)-3,len(stage)-1):
                taps.append(F.avg_pool2d(x,3,1,1))
        levels.append(taps)
    return [torch.cat([F.avg_pool2d(a,2),b],dim=1).flatten(2).transpose(1,2).contiguous() for a,b in zip(*levels)]

def features(net,images,enc):
    levels=[[],[]]
    for i in range(0,len(images),4):
        x=torch.from_numpy(np.stack(images[i:i+4]).transpose(0,3,1,2).copy()).cuda().float()/255
        x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
        if enc=="wrn":
            outs=[F.normalize(t,dim=-1) for t in wrn_features(net,x)]
        else:
            taps=net.get_intermediate_layers(x,n=3)
            outs=[F.normalize(t,dim=-1) for t in (taps[0],taps[-1])]
        for dest,feat in zip(levels,outs,strict=True): dest.append(feat)
    return [torch.cat(a) for a in levels]

def windows(path,side):
    with Image.open(path) as im:
        rgb=im.convert("RGB")
        return [np.array(rgb.crop(box).resize((side,side),Image.Resampling.BILINEAR)) for box in core.boxes(*rgb.size)],rgb.size

def distance(q,b,enc):
    q=q.flatten(0,1)
    n=28 if enc=="wrn" else 32
    return torch.cat([(1-(row@b.T).amax(1)).clamp_min_(0) for row in q.split(256)]).reshape(4,n,n)

@torch.inference_mode()
def run(enc,ds):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(20261023)
    spec,rgb,hashes,msha=dataset(ds)
    model,mask,side,wsha=load_models(enc)
    dest=HERE/ds/enc
    dest.mkdir(parents=True,exist_ok=True)
    identity=dict(dataset=ds,encoder=enc,manifest=msha,weight=wsha,source=core.sha(__file__),protocol=core.sha(HERE/"protocol.md"),side=side,shots=SHOTS,seeds=SEEDS)
    identity=json.loads(json.dumps(identity))
    seals={}
    for cls,meta in spec.items():
        folder=dest/cls
        folder.mkdir(exist_ok=True)
        idx=folder/"complete.json"
        refs={(s,k):meta["seeds"][str(s)][str(k)]["references"] for s in SEEDS for k in SHOTS}
        names=meta["test"]
        union=sorted(set(r for chosen in refs.values() for r in chosen))
        assert not set(union).intersection(names)
        for (s,k),chosen in refs.items():
            assert len(set(chosen))==k and not set(chosen).intersection(meta["seeds"][str(s)][str(k)]["calibration"])
        if idx.exists():
            assert core.read(idx)["identity"]==identity
            seals[cls]=core.sha(idx)
            continue
        banks={}
        for r in union:
            assert core.sha(rgb/r)==hashes[r]
            views,_=windows(rgb/r,side)
            batch=legacy.rotate(views,side)
            banks[r]=[f.flatten(0,1) for f in features(model,batch,enc)]
        file_hashes={}
        for i,name in enumerate(names):
            assert core.sha(rgb/name)==hashes[name]
            crops,size=windows(rgb/name,side)
            feats=features(model,crops,enc)
            if mask is None:
                keep=np.ones((28,28),dtype=np.uint8)
            else:
                raw=legacy.encode(mask,[legacy.resized(rgb/name,448)],raw=True)
                keep=legacy.geometry.foreground_mask(raw[0],legacy.BACK)
            ref_dist={r:torch.stack([distance(f,b,enc) for f,b in zip(feats,banks[r])]) for r in union}
            grids=torch.stack([torch.stack([torch.stack([ref_dist[r] for r in refs[s,k]]).amin(0) for k in SHOTS]) for s in SEEDS]).cpu().numpy()
            assert np.isfinite(grids).all() and grids.min()>=0
            path=folder/(legacy.key(name)+".npz")
            tmp=path.with_suffix(".tmp.npz")
            np.savez(tmp,grids=grids,wh=size,keep=keep,image=name)
            tmp.replace(path)
            file_hashes[name]=core.sha(path)
            if i==0 or (i+1)%75==0: print(cls,i+1,len(names),flush=True)
        core.save(idx,dict(identity=identity,ids=names,refs={str(s):{str(k):refs[s,k] for k in SHOTS} for s in SEEDS},hashes=file_hashes))
        seals[cls]=core.sha(idx)
        print("CLASS_COMPLETE",cls,flush=True)
    core.save(dest/"seal.json",dict(status="SCORES_SEALED",identity=identity,classes=seals))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("encoder",choices=("v2","v3","wrn"))
    parser.add_argument("dataset",choices=("visa","mvtec"))
    a=parser.parse_args()
    run(a.encoder,a.dataset)
