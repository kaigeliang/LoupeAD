"""Fresh matched batch-one RHPM deployment timing; no GT, no fitting."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4');os.environ.setdefault('OMP_NUM_THREADS','4')
import sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from torchvision.transforms import functional as TF
from research.course.common import read,save,MANIFEST,RUN,key
from research.course.models import load_dino
from research.course.p3_rhpm_v1 import choose,CORE,IDENTITY
from research.course.p3_af import SEEDS,top,render
from scripts.course.run_p3_rhpm import OUT,WORK,check,gpu,banks_for,normalized,distances
from scripts.course.run_p3_af import gpu_snapshot

def main():
 check();initial=gpu();m=read(MANIFEST);wrapper=load_dino();fits=read(OUT/'normal_fits.json');rows=[]
 yy,xx=np.indices((32,32));blocks=((yy>=16)*2+(xx>=16)).ravel()
 for cls,spec in m['classes'].items():
  ids=[spec['test'][i] for i in np.linspace(0,len(spec['test'])-1,8,dtype=int)]
  for seed in SEEDS:
   banks=banks_for(spec,seed);baseline=torch.cat([r[IDENTITY] for r in banks]);start_resources=gpu_snapshot()
   for j,image in enumerate(ids[:2]+ids):
    rgb=np.load(RUN/'rgb448'/f'{key(image)}.npy')
    for arm in (['C0','C3'] if j%2==0 else ['C3','C0']):
     torch.cuda.synchronize();start=time.perf_counter()
     tensor=TF.normalize(TF.to_tensor(rgb),(.485,.456,.406),(.229,.224,.225))
     with torch.inference_mode():f=wrapper.extract_features(tensor).astype(np.float32)
     np.random.seed(0);keep=wrapper.compute_background_mask(f,(32,32),threshold=10,masking_type=True).reshape(32,32)
     q=normalized(f);torch.cuda.synchronize();encoded=time.perf_counter()
     if arm=='C0':grid=np.where(keep,(1-(q@baseline.T).max(1).values).clamp_min(0).cpu().numpy().reshape(32,32),0)
     else:
      d,_=distances(q,banks,CORE);v=np.empty(1024,np.float32)
      for block in range(4):
       pool=np.flatnonzero(keep.ravel()&(blocks!=block));chosen,_=choose(d,pool,CORE,.75);target=np.flatnonzero(blocks==block)
       v[target]=d[target[:,None],np.arange(4)[None,:],chosen[None,:]].min(1)
      grid=np.where(keep,v.reshape(32,32),0)
     g=top(grid);l=float(render(grid).max());fit=fits[cls][str(seed)][arm]
     score=max((g-fit['global_']['median'])/fit['global_']['scale'],(l-fit['local']['median'])/fit['local']['scale'])
     torch.cuda.synchronize();end=time.perf_counter()
     if j>=2:rows.append(dict(class_name=cls,seed=seed,image=image,arm=arm,total_ms=(end-start)*1000,encoder_mask_ms=(encoded-start)*1000,matching_readout_ms=(end-encoded)*1000,score=score,resource_start=start_resources))
   del banks,baseline;torch.cuda.empty_cache();print(cls,seed,flush=True)
 save(OUT/'benchmark.json',dict(status='COMPLETE',pid=os.getpid(),records=rows,start=initial,end=gpu_snapshot(),new_query_forwards=360,cache_load_excluded=True,bank_resident=True,warning='resource snapshots supplied; continuous exclusive occupancy is not guaranteed'))
 for arm in ['C0','C3']:
  values=[r['total_ms'] for r in rows if r['arm']==arm]
  print(arm,'p50',np.median(values),'p95',np.quantile(values,.95),flush=True)
if __name__=='__main__':main()
