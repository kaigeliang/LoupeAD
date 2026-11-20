"""1-shot HiFusion with a two-source-patch convex fit."""
import os
os.environ.setdefault('XFORMERS_DISABLED','1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import json
import sys
import hashlib
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F

source=Path.home()/'runs/visa12_shot_comparison_20261116/source'
runtime=Path.home()/'projects/related_baselines_setup_20261117/course_runtime'
sys.path[:0]=[str(source),str(source/'assets/third_party/dinov2')]
import geometry
import pilot_core as core
from dinov2.hub.backbones import dinov2_vits14
core.ROOT=source
manifest_path=runtime/'course_manifest.json'
assert core.sha(manifest_path)=='b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c'
manifest=json.loads(manifest_path.read_text())
torch.set_num_threads(2)
cv2.setNumThreads(1)
torch.backends.cuda.matmul.allow_tf32=False
torch.use_deterministic_algorithms(True)
torch.cuda.set_per_process_memory_fraction(.16)
weight=source/'assets/weights/dinov2_vits14_pretrain.pth'
assert core.sha(weight)==core.WEIGHT_SHA
model=dinov2_vits14(pretrained=False)
model.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True))
model.eval().requires_grad_(False).cuda()

def views_rotated(views):
    out=[]
    for angle in range(0,360,45):
        matrix=cv2.getRotationMatrix2D((224,224),angle,1.)
        out.extend(im if not angle else cv2.warpAffine(im,matrix,(448,448),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_DEFAULT) for im in views)
    return out

def descriptors(views):
    return torch.from_numpy(core.encode(model,views)).cuda().reshape(-1,384).contiguous()

def origins(wh, branch):
    # Invert the exact reference rotations and crop geometry into source-image
    # coordinates expressed in whole-image patch units.
    width,height=wh
    boxes=[(0,0,width,height)] if branch==0 else geometry.boxes(width,height)
    yy,xx=np.mgrid[:32,:32]
    xy=np.stack([xx.ravel()*14+6.5,yy.ravel()*14+6.5,np.ones(1024)],axis=1)
    coords=[]
    for angle in range(0,360,45):
        inv=cv2.invertAffineTransform(cv2.getRotationMatrix2D((224,224),angle,1.))
        pt=xy@inv.T
        # Rotation padding uses REFLECT_101, including reference edge tokens.
        pt=447-np.abs(np.mod(pt,894)-447)
        for x0,y0,x1,y1 in boxes:
            coords.append(((pt+.5)/448*[x1-x0,y1-y0]+[x0,y0])/[width,height]*32)
    return torch.as_tensor(np.concatenate(coords),device='cuda',dtype=torch.float32)

def match(query,bank,xy):
    parts=[]
    nearest=[]
    for block in query.split(128):
        sim=block@bank.T
        best,first=sim.max(1)
        a=bank[first]
        # Distinct source neighborhoods, including across rotated/overlapping views.
        sep=(xy[None,:,0]-xy[first,0,None]).square()+(xy[None,:,1]-xy[first,1,None]).square()
        sim.masked_fill_(sep<4,-torch.inf)
        second=sim.argmax(1)
        direction=bank[second]-a
        delta=block-a
        t=((delta*direction).sum(1)/direction.square().sum(1).clamp_min(1e-12)).clamp(0,1)
        resid=.5*(delta-t[:,None]*direction).square().sum(1)
        assert bool((resid <= (1-best)+2e-5).all())
        parts.append(resid.cpu().numpy())
        nearest.append((1-best).clamp_min(0).cpu().numpy())
    return tuple(np.concatenate(v).reshape(-1,32,32) for v in (parts,nearest))

for cls,g in manifest['classes'].items():
    dest=Path(cls+'.npz')
    if dest.exists():
        continue
    cal=g['seeds']['0']['1']['calibration']
    ids=cal+g['test']
    scores=np.zeros((len(ids),3))
    grids=np.empty((len(ids),3,5,32,32),np.float32)
    banks=[]
    for seed in manifest['seeds']:
        cell=g['seeds'][str(seed)]['1']
        assert cell['calibration']==cal and len(cell['references'])==1
        w,h,_,ref_wh=core.load_views(cell['references'][0])
        banks.append([descriptors(views_rotated([w])),descriptors(views_rotated(h)),origins(ref_wh,0),origins(ref_wh,1)])
    for i,im in enumerate(ids):
        key=hashlib.sha256(im.encode()).hexdigest()[:20]
        with np.load(runtime/'hifusion_native_grids'/cls/(key+'.npz')) as z:
            assert z['image'].item()==im
            keep=z['keep']
            old=[z['W'][0,0],z['H'][0,0]] if i==0 else None
        w,h,_,wh=core.load_views(im)
        whole,detail=descriptors([w]),descriptors(h)
        for si,(wb,hb,wxy,hxy) in enumerate(banks):
            wg,wd=match(whole,wb,wxy)
            hg,hd=match(detail,hb,hxy)
            if i==0 and si==0:
                assert np.max(abs(wd[0]*keep-old[0]))<2e-5 and np.max(abs(hd-old[1]))<2e-5
            grids[i,si]=np.concatenate([wg*keep,hg])
            wm=core.render_whole(grids[i,si,0])
            hm=core.stitch(hg,wh,keep)
            scores[i,si]=core.top((wm+hm)*.5)
    assert np.isfinite(scores).all()
    tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,ids=ids,scores=scores,grids=grids)
    tmp.replace(dest)
    print(cls,len(ids),flush=True)
