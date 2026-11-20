"""1-shot HiFusion with joint center-and-neighborhood nearest-neighbor retrieval."""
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
    center=torch.from_numpy(core.encode(model,views)).cuda().reshape(-1,32,32,384)
    # Pool within each view. Valid edge neighbors only. Include center.
    neighbors=F.avg_pool2d(center.permute(0,3,1,2),3,1,1,count_include_pad=False)
    neighbors=F.normalize(neighbors.permute(0,2,3,1),dim=-1)
    return torch.cat([center,neighbors],dim=-1).reshape(-1,768).contiguous()

def match(query,bank):
    parts=[]
    for block in query.split(256):
        similarity=(block@bank.T)*.5
        parts.append((1-similarity.max(1).values).clamp_min(0).cpu().numpy())
    return np.concatenate(parts).reshape(-1,32,32)

for cls,g in manifest['classes'].items():
    dest=Path(cls+'.npz')
    if dest.exists():
        continue
    cal=g['seeds']['0']['1']['calibration']
    ids=cal+g['test']
    scores=np.zeros((len(ids),3))
    banks=[]
    for seed in manifest['seeds']:
        cell=g['seeds'][str(seed)]['1']
        assert cell['calibration']==cal and len(cell['references'])==1
        w,h,_,_=core.load_views(cell['references'][0])
        banks.append([descriptors(views_rotated([w])),descriptors(views_rotated(h))])
    for i,im in enumerate(ids):
        key=hashlib.sha256(im.encode()).hexdigest()[:20]
        with np.load(runtime/'hifusion_native_grids'/cls/(key+'.npz')) as z:
            assert z['image'].item()==im
            keep=z['keep']
            old=[z['W'][0,0],z['H'][0,0]] if i==0 else None
        w,h,_,wh=core.load_views(im)
        whole,detail=descriptors([w]),descriptors(h)
        if old is not None:
            for b,q in enumerate([whole,detail]):
                center=q[:,:384].contiguous().cpu().numpy()
                rebuilt=core.match(center,banks[0][b][:,:384].contiguous())
                if b==0:
                    rebuilt=rebuilt[0]*keep
                assert np.max(abs(rebuilt-old[b]))<2e-5
        for si,(wb,hb) in enumerate(banks):
            wm=core.render_whole(match(whole,wb)[0]*keep)
            hm=core.stitch(match(detail,hb),wh,keep)
            scores[i,si]=core.top((wm+hm)*.5)
    assert np.isfinite(scores).all()
    tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,ids=ids,scores=scores)
    tmp.replace(dest)
    print(cls,len(ids),flush=True)
