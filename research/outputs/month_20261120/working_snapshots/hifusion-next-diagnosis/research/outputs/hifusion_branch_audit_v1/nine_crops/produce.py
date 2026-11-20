"""1-shot HiFusion, fixed 3 by 3 grid and approximately 25 percent overlap."""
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

from PIL import Image
from nine_geometry import boxes,stitch

def views(name):
    with Image.open(source/'assets/rgb'/name) as im:
        rgb=im.convert('RGB')
        wh=rgb.size
        return [np.asarray(rgb.crop(b).resize((448,448),Image.Resampling.BILINEAR)) for b in boxes(*wh)],wh

for cls,g in manifest['classes'].items():
    dest=Path(cls+'.npz')
    if dest.exists():
        continue
    cal=g['seeds']['0']['1']['calibration']
    ids=cal+g['test']
    scores=np.zeros((len(ids),3))
    grids=np.empty((len(ids),3,10,32,32),np.float32)
    banks=[]
    for s in manifest['seeds']:
        cell=g['seeds'][str(s)]['1']
        assert cell['calibration']==cal and len(cell['references'])==1
        images,_=views(cell['references'][0])
        banks.append(torch.from_numpy(core.encode(model,views_rotated(images)).reshape(-1,384)).cuda())
    for i,im in enumerate(ids):
        images,wh=views(im)
        features=core.encode(model,images)
        key=hashlib.sha256(im.encode()).hexdigest()[:20]
        with np.load(runtime/'hifusion_native_grids'/cls/(key+'.npz')) as z:
            assert str(z['image'])==im and tuple(z['wh'])==wh
            whole,keep=z['W'][:,0],z['keep']
        for si,bank in enumerate(banks):
            detail=core.match(features,bank)
            grids[i,si]=np.concatenate([whole[si,None],detail])
            mp=.5*(core.render_whole(whole[si])+stitch(detail,wh,keep))
            scores[i,si]=core.top(mp)
    tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,ids=ids,scores=scores,grids=grids)
    tmp.replace(dest)
    print(cls,flush=True)
