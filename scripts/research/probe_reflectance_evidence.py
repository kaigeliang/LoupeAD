"""CPU pixel-evidence diagnosis, not PIAD feature/3DGS reproduction.
Usage: SCRIPT PROTOCOL BASE_SCRIPT BASE_PROTOCOL MANIFEST PROJECT WEIGHT OUTDIR
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OMP_NUM_THREADS'] = '4'
import hashlib,json,runpy,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import cv2
from PIL import Image
from scipy.ndimage import gaussian_filter

pp,bs,bp,manifest,project,weight,out = map(Path,sys.argv[1:])
out.mkdir(exist_ok=True,parents=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
p=json.loads(pp.read_text())
assert sha(weight)==p['weight_sha256'] and sha(bs)==p['base_script_sha256']
assert sha(bp)==p['base_protocol_sha256']
sys.argv=[str(bs),str(bp),str(manifest),str(project),str(out/'base_replay.json')]
base=runpy.run_path(str(bs))
torch.set_num_threads(4)
class Decom(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        for a,b in [(3,32),(32,32),(32,32),(32,4)]:
            layers.extend([nn.Conv2d(a,b,3,1,1),nn.LeakyReLU(.2,inplace=True) if b==32 else nn.ReLU()])
        self.decom=nn.Sequential(*layers)
model=Decom().eval()
model.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True)['state_dict']['model_R'],strict=True)
start=time.monotonic();reflection={}
with torch.inference_mode():
    for name,rgb in sorted(base['cache'].items()):
        assert time.monotonic()-start<p['budget']['wall_seconds']
        tensor=torch.from_numpy(rgb.transpose(2,0,1).copy()).unsqueeze(0)
        refl=model.decom(tensor)[:,:3]
        color=refl[0,:,9,9].clone().view(1,3,1,1)
        refl[:,:,:6,:]=color;refl[:,:,-6:,:]=color;refl[:,:,:,:6]=color;refl[:,:,:,-6:]=color
        image=refl[0].permute(1,2,0).numpy()
        assert np.isfinite(image).all()
        reflection[name]=np.clip(image*255,0,255).astype(np.uint8).astype(np.float32)/255
        if len(reflection)%25==0:print('decomposed',len(reflection),flush=True)
assert len(reflection)<=125
np.savez_compressed(out/'reflectance_maps.npz',**reflection)
arms={'rgb':base['maps'],'reflectance':{},'product':{},'mean':{}}
for name in base['maps']:
    r=base['predictions'][name]
    aligned=cv2.warpAffine(reflection[r['extra']['reference']],base['warp'](r)[:2].astype(np.float32),(448,448),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REFLECT_101)
    m=gaussian_filter(np.abs(reflection[name]-aligned).mean(2),sigma=4)
    arms['reflectance'][name]=m
    arms['product'][name]=m*arms['rgb'][name]
    arms['mean'][name]=(m+arms['rgb'][name])/2
rows=[]
for old in base['rows']:
    name=old['image'];r=base['predictions'][name]
    gt=np.asarray(Image.open(project/'data/visa12/raw'/r['mask']).convert('L').resize((448,448),Image.Resampling.NEAREST))>0
    peaks={a:float(m[name][gt].max()) for a,m in arms.items()}
    normal_peaks={a:[] for a in arms}
    for normal in base['normals']:
        if normal['extra']['reference']!=r['extra']['reference']:continue
        transform=np.linalg.inv(base['warp'](normal))@base['warp'](r)
        roi=cv2.warpAffine(gt.astype(np.uint8),transform[:2],(448,448),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=0)>0
        for a,m in arms.items():normal_peaks[a].append(float(m[normal['image']][roi].max()))
    costs={a:sum(v>=peaks[a] for v in vv)/len(vv) for a,vv in normal_peaks.items()}
    assert abs(costs['rgb']-old['local_normal_cost'])<1e-12
    rows.append(dict(image=name,peaks=peaks,normal_peaks=normal_peaks,costs=costs))
changes={a:{'better':sum(r['costs'][a]<r['costs']['rgb'] for r in rows),'worse':sum(r['costs'][a]>r['costs']['rgb'] for r in rows),'same':sum(r['costs'][a]==r['costs']['rgb'] for r in rows),'mean_normal_cost':float(np.mean([r['costs'][a] for r in rows]))} for a in arms}
result=dict(status='COMPONENT_DIAGNOSIS_COMPLETE_NOT_METHOD_GO',protocol_sha256=sha(pp),script_sha256=sha(Path(__file__)),weight_sha256=sha(weight),base_replay_sha256=sha(out/'base_replay.json'),reflection_sha256=sha(out/'reflectance_maps.npz'),forwards=len(reflection),cpu_seconds=time.monotonic()-start,summary=changes,rows=rows,scope=p['scope'])
(out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))
