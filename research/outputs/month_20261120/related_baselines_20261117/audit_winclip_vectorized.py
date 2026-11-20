"""Normal-only parity and timing of vectorized WinCLIP harmonic aggregation."""
import json
import os
import time
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import numpy as np
import torch
from PIL import Image
import open_clip.pretrained

home=Path.home();parent=home/'projects/related_baselines_setup_20261117';root=parent/'course_runtime'
rgb=home/'runs/visa12_shot_comparison_20261116/source/assets/rgb'
m=json.loads((root/'course_manifest.json').read_text())
weights=parent/'weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt'
open_clip.pretrained.download_pretrained_from_url=lambda url,cache_dir=None:str(weights)
from anomalib.models.image.winclip.torch_model import WinClipModel,class_scores,harmonic_aggregation,visual_association_score
torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.cuda.set_per_process_memory_fraction(.12)
model=WinClipModel().eval().cuda();transform=model._transform;original=model.encode_image
def encode_clean(*args,**kwargs):
 hooks=model.clip.visual.patch_dropout._forward_hooks;old=set(hooks)
 try:return original(*args,**kwargs)
 finally:
  for key in set(hooks)-old:del hooks[key]
model.encode_image=encode_clean
def read(im):
 with Image.open(rgb/im) as x:return transform(x.convert('RGB'))
def matrix(mask):
 n=model.grid_size[0]*model.grid_size[1]
 return (mask[:,:,None]==torch.arange(n,device=mask.device)[None,None,:]).any(dim=0).to(torch.float32)
matrices=[matrix(mask) for mask in model.masks]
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
 return (len(values)/(1/torch.stack(values)).sum(dim=0))
def fast_run(emb):
 image,window,patch=emb
 zero_score=class_scores(image,model.text_embeddings,model.temperature,target_class=1)
 zero_map=fast_zero(zero_score,window)
 parts=[visual_association_score(patch,model.patch_embeddings).reshape((-1,*model.grid_size))]
 for e,ref,a in zip(window,model.visual_embeddings,matrices,strict=True):
  parts.append(fast_harmonic(visual_association_score(e,ref),a))
 few=torch.stack(parts).mean(dim=0)
 score=(zero_score+few.amax(dim=(-2,-1)))/2
 heat=torch.nn.functional.interpolate(((zero_map+few)/2).unsqueeze(1),size=(240,240),mode='bilinear').squeeze(1)
 return score,heat

records=[]
with torch.inference_mode():
 for cls in ('candle','capsules','cashew'):
  q=read(m['classes'][cls]['seeds']['0']['1']['calibration'][0]).unsqueeze(0).cuda()
  for k in (1,4,8):
   refs=m['classes'][cls]['seeds']['0'][str(k)]['references']
   model.setup(cls.replace('_',' '),torch.stack([read(x) for x in refs]).cuda())
   emb=model.encode_image(q)
   torch.cuda.synchronize();start=time.monotonic();direct=model(q);torch.cuda.synchronize();slow=time.monotonic()-start
   torch.cuda.synchronize();start=time.monotonic();score,heat=fast_run(emb);torch.cuda.synchronize();fast=time.monotonic()-start
   sd=float((score-direct.pred_score).abs().max());md=float((heat-direct.anomaly_map).abs().max())
   rec={'class':cls,'k':k,'score_abs_max':sd,'map_abs_max':md,'direct_including_encoding_s':slow,'vector_scoring_only_s':fast}
   print('VECTOR_PARITY',json.dumps(rec),flush=True)
   assert sd<1e-6 and md<1e-6,(cls,k,sd,md)
   records.append(rec)
out=root/'winclip_vectorized_normal_parity.json'
assert not out.exists()
out.write_text(json.dumps({'status':'PASS','scope':'3 classes, K1/4/8, one normal calibration per class; direct library forward vs cached encoding and vectorized aggregation',
 'timing_note':'different scopes and shared GPU, not end-to-end speed comparison','results':records},indent=2)+'\n')
print('VECTOR_PARITY_PASS',flush=True)
