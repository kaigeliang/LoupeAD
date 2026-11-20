"""1-shot SubspaceAD on HiFusion whole-view unit-normalized patch descriptors."""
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
torch.use_deterministic_algorithms(True, warn_only=True)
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
author=Path.home()/'runs/subspacead_comparison_20261114/code'
sys.path[:0]=[str(author/'src')]
from subspacead.core.pca import PCAModel
from subspacead.post_process.scoring import calculate_anomaly_scores,post_process_map,aggregate_image_score
from subspacead.data.transforms import get_augmentation_transform

aug=get_augmentation_transform(['rotate'],448)
def square(pic):
    return np.asarray(pic.resize((448,448),Image.Resampling.BILINEAR))
def encode(pics):
    return core.encode(model,pics).reshape(-1,384)
def inputs(name):
    with Image.open(source/'assets/rgb'/name) as pic:
        return pic.convert('RGB')

for cls,g in manifest['classes'].items():
    dest=Path(cls+'.npz')
    if dest.exists():
        continue
    ids=g['seeds']['0']['1']['calibration']+g['test']
    params=[]
    for seed in manifest['seeds']:
        cell=g['seeds'][str(seed)]['1']
        assert cell['calibration']==ids[:20] and len(cell['references'])==1
        ref=inputs(cell['references'][0])
        torch.manual_seed(seed)
        def ref_batches():
            images=[square(ref)]+[square(aug(ref)) for _ in range(30)]
            for start in range(0,len(images),8):
                yield encode(images[start:start+8])
        params.append(PCAModel(ev=.99).fit(ref_batches,384,31*1024,4))
        fixed=encode(views_rotated([square(ref)]))
        params.append(PCAModel(ev=.99).fit(lambda:iter([fixed]),384,8*1024,1))
    grids=np.empty((len(ids),len(params),32,32),np.float32)
    scores=np.empty((len(ids),len(params)))
    for i,im in enumerate(ids):
        tokens=encode([square(inputs(im))])
        for j,p in enumerate(params):
            grid=calculate_anomaly_scores(tokens,p,'reconstruction',0).reshape(32,32)
            grids[i,j]=grid
            scores[i,j]=aggregate_image_score(post_process_map(grid,448),'mtop1p')
    assert np.isfinite(grids).all() and np.isfinite(scores).all()
    tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,ids=ids,scores=scores,grids=grids)
    tmp.replace(dest)
    print(cls,flush=True)
