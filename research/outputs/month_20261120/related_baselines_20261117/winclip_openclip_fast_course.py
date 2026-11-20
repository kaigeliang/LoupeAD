"""Anomalib WinCLIP with library's native OpenCLIP transform and course IDs.

--smoke compares cached query scoring to the unmodified model forward on
normal calibration images. --run requires a passing smoke receipt. No test
labels or masks are used; outputs are written to a fresh isolated directory.
"""
import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import numpy as np
import torch
from PIL import Image
import open_clip.pretrained

home=Path.home()
parent=home/'projects/related_baselines_setup_20261117'
root=parent/'course_runtime'
rgb=home/'runs/visa12_shot_comparison_20261116/source/assets/rgb'
full=home/'runs/visa12_shot_comparison_20261116/inputs/full_manifest.json'
manifest=root/'course_manifest.json'
weights=parent/'weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt'
expected='b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c'

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
assert sha(manifest)==expected and sha(full)=='044eccf099784b82fe9cdf29f4a8ca13dd59896eddffbdf0c81f9bfa58e2228c'
assert sha(weights)=='8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba'
m=json.loads(manifest.read_text())
hashes={x['image']:x['image_audit']['sha256'] for x in json.loads(full.read_text())['samples']}
ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
if not args.smoke:
    p=root/'winclip_openclip_smoke/smoke_receipt.json'
    assert p.exists() and json.loads(p.read_text())['status']=='PASS','SMOKE_NOT_PASS'
fast_check=root/'winclip_vectorized_normal_parity.json'
assert fast_check.exists() and json.loads(fast_check.read_text())['status']=='PASS', 'FAST_PARITY_NOT_PASS'
out=root/('winclip_openclip_fast_smoke' if args.smoke else 'winclip_openclip_fast_course')
if out.exists():raise RuntimeError(f'Refusing to overwrite {out}')
assert shutil.disk_usage(root).free>25*1024**3
open_clip.pretrained.download_pretrained_from_url=lambda url,cache_dir=None:str(weights)
from anomalib.models.image.winclip.torch_model import WinClipModel,class_scores,harmonic_aggregation,visual_association_score
torch.cuda.set_per_process_memory_fraction(.12)
torch.set_num_threads(2)
torch.manual_seed(0)
torch.backends.cuda.matmul.allow_tf32=False
model=WinClipModel().eval().cuda()
original=model.encode_image
def encode_clean(*a,**kw):
    hooks=model.clip.visual.patch_dropout._forward_hooks
    before=set(hooks)
    try:return original(*a,**kw)
    finally:
        for key in set(hooks)-before:del hooks[key]
model.encode_image=encode_clean
transform=model._transform
out.mkdir()
protocol={'status':'FROZEN_BEFORE_SCORING','manifest_sha256':expected,'producer_sha256':sha(Path(__file__)),
 'method':'Anomalib 2.1 WinClipModel; prompt ensemble, visual references, default 2/3 windows',
 'checkpoint_sha256':sha(weights),'preprocessing':'model._transform supplied by open_clip create_model_and_transforms',
 'transform_repr':repr(transform),'query_cache':'one encoded query reused over K/seed banks; vectorized harmonic aggregation checked vs model forward',
 'reference_budget':'exact course reference IDs','calibration':'fixed 20 normal images; thresholds computed after scoring',
 'output':'float32 image score and float32 240x240 anomaly map','labels_used':False,'ground_truth_used':False,
 'scope':'normal only smoke' if args.smoke else 'VisA12 K1/2/4/8 seeds0/1/2'}
(out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
verified=set()
def read(im):
    p=rgb/im
    if im not in verified:
        assert sha(p)==hashes[im],f'IMAGE_HASH {im}'
        verified.add(im)
    with Image.open(p) as x:return transform(x.convert('RGB'))
def fast_matrix(mask):
    n=model.grid_size[0]*model.grid_size[1]
    return (mask[:,:,None]==torch.arange(n,device=mask.device)[None,None,:]).any(dim=0).to(torch.float32)
matrices=[fast_matrix(mask) for mask in model.masks]
def fast_harmonic(scores,a):
    zero=scores==0
    inv=torch.where(zero,torch.zeros_like(scores),scores.reciprocal())
    den=inv@a
    ans=a.sum(dim=0).unsqueeze(0)/den
    ans=torch.where((zero.to(a.dtype)@a)>0,torch.zeros_like(ans),ans)
    return ans.reshape(scores.shape[0],*model.grid_size).nan_to_num(posinf=0.0)
def fast_zero(img,window):
    values=[img.view(-1,1,1).repeat(1,*model.grid_size)]
    for e,a in zip(window,matrices,strict=True):
        sc=class_scores(e,model.text_embeddings,model.temperature,target_class=1)
        values.append(fast_harmonic(sc,a))
    return len(values)/(1/torch.stack(values)).sum(dim=0)
def cached_forward(emb,vis,patch_ref):
    image,window,patch=emb
    score=class_scores(image,model.text_embeddings,model.temperature,target_class=1)
    zero=fast_zero(score,window)
    parts=[visual_association_score(patch,patch_ref).reshape((-1,*model.grid_size))]
    for e,r,a in zip(window,vis,matrices,strict=True):
        parts.append(fast_harmonic(visual_association_score(e,r),a))
    few=torch.stack(parts).mean(dim=0)
    score=(score+few.amax(dim=(-2,-1)))/2
    heat=torch.nn.functional.interpolate(((zero+few)/2).unsqueeze(1),size=(240,240),mode='bilinear').squeeze(1)
    return score,heat

classes=['candle','capsules','cashew'] if args.smoke else ['candle','capsules','cashew','chewinggum','fryum','pipe_fryum','macaroni1','macaroni2','pcb1','pcb2','pcb3','pcb4']
records=[];checks=[];start=time.monotonic()
with torch.inference_mode():
 for cls in classes:
  assert time.monotonic()-start<72*3600 and shutil.disk_usage(root).free>20*1024**3
  v=m['classes'][cls]
  configs=[(s,k,v['seeds'][str(s)][str(k)]) for s in ([0] if args.smoke else m['seeds']) for k in ([1,4,8] if args.smoke else m['shots'])]
  banks={}
  for s,k,cell in configs:
   refs=torch.stack([read(x) for x in cell['references']]).cuda()
   model.setup(cls.replace('_',' '),refs)
   banks[s,k]=([x.clone() for x in model.visual_embeddings],model.patch_embeddings.clone())
   del refs
  cal=v['seeds']['0']['1']['calibration']
  ids=cal[:1] if args.smoke else cal+v['test']
  assert len(ids)==len(set(ids)) and all(cell['calibration']==cal for _,_,cell in configs)
  scores={key:np.empty(len(ids),np.float32) for key in banks}
  maps={key:np.empty((len(ids),240,240),np.float32) for key in banks}
  for i,im in enumerate(ids):
   q=read(im).unsqueeze(0).cuda();emb=model.encode_image(q)
   for s,k,cell in configs:
    vis,patch=banks[s,k];score,heat=cached_forward(emb,vis,patch)
    scores[s,k][i]=float(score.item());maps[s,k][i]=heat[0].cpu().numpy()
    if not args.smoke and i==0 and s==0 and k in (1,4,8):
     check_refs=torch.stack([read(x) for x in cell['references']]).cuda();model.setup(cls.replace('_',' '),check_refs);direct=model(q)
     sd=float((score-direct.pred_score).abs().max());md=float((heat-direct.anomaly_map).abs().max())
     assert sd<1e-6 and md<1e-6,('FAST_ONLINE_PARITY',cls,k,sd,md)
     checks.append({'class':cls,'k':k,'normal_image':im,'score_abs_max':sd,'map_abs_max':md})
     print('WIN_FAST_ONLINE_PARITY',cls,k,sd,md,flush=True)
    if args.smoke:
     refs=torch.stack([read(x) for x in cell['references']]).cuda();model.setup(cls.replace('_',' '),refs);direct=model(q)
     ds=float((score-direct.pred_score).abs().max());dm=float((heat-direct.anomaly_map).abs().max())
     records.append({'class':cls,'k':k,'score_abs_max':ds,'map_abs_max':dm})
     assert ds<1e-6 and dm<1e-6,(cls,k,ds,dm)
   if i%25==0:print('WIN_FAST_PROGRESS',cls,i+1,len(ids),'elapsed_s',round(time.monotonic()-start,1),flush=True)
  if not args.smoke:
   for s,k,cell in configs:
    key=f'{cls}_s{s}_k{k}';p=out/(key+'.npz')
    assert np.isfinite(scores[s,k]).all() and np.isfinite(maps[s,k]).all()
    np.savez_compressed(p,ids=np.asarray(ids),scores=scores[s,k],maps=maps[s,k])
    records.append({'class':cls,'seed':s,'k':k,'file':p.name,'sha256':sha(p),'references':cell['references']})
   print('WIN_FAST_CLASS_COMPLETE',cls,flush=True)
if args.smoke:
 assert len(records)==9
 (out/'smoke_receipt.json').write_text(json.dumps({'status':'PASS','scope':'3 normal calibration images, 3 classes, K1/4/8; native transform; cached vs model.forward','results':records},indent=2)+'\n')
 print('WIN_NATIVE_SMOKE_PASS',flush=True)
else:
 assert len(records)==144 and len(checks)==36
 (out/'online_normal_parity.json').write_text(json.dumps({'status':'PASS','scope':'12 classes, K1/4/8, seed0, first normal calibration image','results':checks},indent=2)+'\n')
 (out/'complete.json').write_text(json.dumps({'status':'SCORES_COMPLETE','manifest_sha256':expected,'cells':records,'elapsed_s':time.monotonic()-start},indent=2)+'\n')
 print('WIN_FAST_COMPLETE',flush=True)
