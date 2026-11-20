"""HiCrop inference with a fixed depth rule for DINOv2-S, DINOv3-B, or WRN50-2."""
import argparse
from pathlib import Path
import cv2
import numpy as np
import torch
import run as native
from common_retrieval import run as shared
from run import core, legacy, windows

@torch.inference_mode()
def predict(enc,arm,refs,queries,dest,full_support=False,half_background=False):
    if half_background and (full_support or enc=='wrn'):
        raise ValueError('Half-weight background requires a foreground mask and shared retrieval.')
    refs=[Path(p).resolve(strict=True) for p in refs]
    queries=[Path(p).resolve(strict=True) for p in queries]
    if len(set(refs))!=len(refs) or set(refs)&set(queries):
        raise ValueError("Use distinct reference photographs disjoint from queries")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    backend=shared if enc=="wrn_common" else native
    underlying="wrn" if enc=="wrn_common" else enc
    model,mask,side,wsha=backend.load_models(underlying)
    active={"original":(1,), "earlier":(0,), "equal_mean":(0,1)}[arm]
    banks=[]
    for ref in refs:
        imgs,_=windows(ref,side)
        taps=backend.features(model,imgs if enc=="wrn" else legacy.rotate(imgs,side),underlying)
        banks.append({a:taps[a].flatten(0,1) for a in active})
    dest.mkdir(parents=True,exist_ok=False)
    records=[]
    for i,path in enumerate(queries):
        imgs,wh=windows(path,side)
        taps=backend.features(model,imgs,underlying)
        if mask is None or full_support:
            grid=28 if underlying=="wrn" else 32
            keep=np.ones((grid,grid),dtype=np.uint8)
        else:
            raw=legacy.encode(mask,[legacy.resized(path,448)],raw=True)
            keep=legacy.geometry.foreground_mask(raw[0],legacy.BACK)
        maps=[]
        for a in active:
            dist=torch.stack([backend.distance(taps[a],bank[a],underlying) for bank in banks]).amin(0)
            grid=dist.cpu().numpy()
            heat=core.stitch(grid,wh,keep)
            if half_background:
                heat=.5*(heat+core.stitch(grid,wh,np.ones_like(keep)))
            maps.append(heat)
        heat=np.mean(maps,axis=0,dtype=np.float32)
        name=f"map_{i:04d}.npy"
        np.save(dest/name,heat,allow_pickle=False)
        records.append(dict(query=str(path),image_score=float(core.top(heat)),map=name))
    core.save(dest/"predictions.json",dict(encoder=enc,weights=wsha,arm=arm,foreground="half" if half_background else ("full" if full_support or mask is None else "pca"),references=list(map(str,refs)),predictions=records))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--encoder",choices=("v2","v3","wrn","wrn_common"),required=True)
    p.add_argument("--arm",choices=("original","earlier","equal_mean"),default="equal_mean")
    p.add_argument("--reference",type=Path,nargs="+",required=True)
    p.add_argument("--query",type=Path,nargs="+",required=True)
    p.add_argument("--output",type=Path,required=True)
    group=p.add_mutually_exclusive_group()
    group.add_argument("--half-background",action="store_true",help="Give background pixels half the foreground weight.")
    group.add_argument("--full-support",action="store_true",help="Score the full image, including background pixels.")
    a=p.parse_args();predict(a.encoder,a.arm,a.reference,a.query,a.output,a.full_support,a.half_background)
