"""Bounded reconstruction, never writes baseline paths. PROTOCOL PROJECT NEW_OUT."""
import os
os.environ['XFORMERS_DISABLED']='1'
os.environ['OMP_NUM_THREADS']='6'
import sys
import json
import hashlib
import time
from pathlib import Path

protocol_path,root,out=map(Path,sys.argv[1:])
p=json.loads(protocol_path.read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
for name,digest in p['source_sha256'].items():assert sha(root/name)==digest,name
assert sha(root/'weights/dinov2_vits14_pretrain.pth')==p['weights_sha256']
out.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,str(root))
import numpy as np
import torch
from torch.nn import functional as F
from torchvision.transforms import functional as TF
from PIL import Image,ImageDraw
from research.course.visa12_baselines.models import load_dino,top_score
torch.set_num_threads(6)
torch.manual_seed(17)
np.random.seed(17)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
started=time.monotonic()
model=load_dino()
from src.utils import rotate_image,dists2map
count=0
rgb={}
for key,digest in p['images'].items():
    path=root/'data/visa12/raw'/key
    assert sha(path)==digest
    rgb[key]=np.asarray(Image.open(path).convert('RGB').resize((448,448),Image.Resampling.BILINEAR)).copy()
pairs={(r['image'],0) for r in p['cases']}
for r in p['cases']:
    for ref,angles in r['reference_angles'].items():pairs.update((ref,a) for a in angles)
assert len(pairs)==194
features={}
with torch.inference_mode():
    for image,angle in sorted(pairs):
        assert count<p['max_forward'] and time.monotonic()-started<p['max_seconds']
        arr=rotate_image(rgb[image],angle) if angle else rgb[image]
        tensor=TF.normalize(TF.to_tensor(arr),(.485,.456,.406),(.229,.224,.225))
        features[(image,angle)]=model.extract_features(tensor).astype(np.float32)
        count+=1
        assert torch.cuda.max_memory_allocated()<p['max_torch_allocated_bytes']
keys=sorted(features)
np.savez_compressed(out/'features.npz',keys=np.array([f'{x}|{a}' for x,a in keys]),features=np.stack([features[x] for x in keys]))
rows=[];maps={};keeps={}
for idx,r in enumerate(p['cases']):
    assert time.monotonic()-started<p['max_seconds']
    image=r['image'];f=features[(image,0)]
    q=F.normalize(torch.from_numpy(f).cuda(),dim=1)
    np.random.seed(0)
    keep=model.compute_background_mask(f,(32,32),threshold=10,masking_type=True).reshape(32,32)
    distances=[]
    for ref,angles in r['reference_angles'].items():
        bank=F.normalize(torch.from_numpy(np.concatenate([features[(ref,a)] for a in angles])).cuda(),dim=1)
        dist=torch.cat([(1-(chunk@bank.T).max(1).values).clamp_min(0) for chunk in q.split(512)]).cpu().numpy()
        distances.append(dist)
        del bank
    native=np.where(keep,np.stack(distances).min(0).reshape(32,32),0).astype(np.float64)
    score=top_score(native);amap=dists2map(native,(448,448,3)).astype(np.float32)
    pred=r['prediction'];pixelcount=int(np.count_nonzero(amap>pred['map_threshold']))
    oldcount=r['thresholded_pixel_count_from_saved_fraction']
    parity=abs(score-pred['score'])<=2e-5 and (score>pred['threshold'])==bool(pred['prediction']) and pixelcount==oldcount and float(keep.mean())==pred['extra']['mask_kept_fraction']
    peak=np.unravel_index(np.argmax(amap),amap.shape)
    maps[f'm{idx}']=amap;maps[f'n{idx}']=native;keeps[image]=keep
    rows.append(dict(image=image,configuration=r['configuration'],score=score,historical_score=pred['score'],score_error=abs(score-pred['score']),pixel_count=pixelcount,historical_pixel_count=oldcount,keep_fraction=float(keep.mean()),parity=parity,map_peak_yx=list(map(int,peak)),map_peak=float(amap.max()),map_threshold=pred['map_threshold']))
np.savez_compressed(out/'maps.npz',**maps)
result=dict(status='RECONSTRUCTION_COMPLETE',rows=rows,parity_pass=all(r['parity'] for r in rows),forward_count=count,elapsed_seconds=time.monotonic()-started,peak_allocated_bytes=torch.cuda.max_memory_allocated(),device=torch.cuda.get_device_name(),script_sha256=sha(__file__),protocol_sha256=sha(protocol_path),features_sha256=sha(out/'features.npz'),maps_sha256=sha(out/'maps.npz'),historical_arrays_restored=False)
(out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
print(result,flush=True)
if result['parity_pass']:
    for image in sorted(keeps):
        panel=Image.new('RGB',(1792,480),'white');draw=ImageDraw.Draw(panel)
        panel.paste(Image.fromarray(rgb[image]),(0,32));draw.text((4,8),image,fill='black')
        ids=[i for i,r in enumerate(rows) if r['image']==image]
        for col,i in enumerate(ids,1):
            amap=maps[f'm{i}'];scaled=(amap-amap.min())/(amap.max()-amap.min()+1e-12)
            color=np.stack([scaled,np.zeros_like(scaled),1-scaled],axis=-1)*255
            overlay=(.65*rgb[image]+.35*color).astype(np.uint8)
            overlay[amap>rows[i]['map_threshold']]=[255,255,0]
            panel.paste(Image.fromarray(overlay),(col*448,32))
            draw.text((col*448+4,8),f"{rows[i]['configuration']} pixels={rows[i]['pixel_count']}",fill='black')
        panel.save(out/(image.split('/')[0]+'.png'))
