"""Matched fresh batch-one R0/R1/R6 deployment timing, no labels or fitting."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4');os.environ.setdefault('OMP_NUM_THREADS','4')
import sys,time,resource
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import cv2,numpy as np,torch
from PIL import Image
from research.course.common import read,save,sha,MANIFEST,DATA
from research.course.models import load_dino
from research.course.p3_af import SEEDS,top,render,combine_grids
from research.course.p3_rdr_v1 import norm,zscore
from scripts.course.run_p3_rdr import OUT,WORK,check,gpu,encode,make_bank,match,gzread
from scripts.course import run_p3_af as af

def mask(wrapper,f,size):
 np.random.seed(0);return wrapper.compute_background_mask(f,(size,size),threshold=10,masking_type=True).reshape(size,size)
def main():
 check();assert read(OUT/'score_receipt.json')['status']=='SCORES_FROZEN_BEFORE_LABEL_EVALUATION'
 initial=gpu();wrapper=load_dino();m=read(MANIFEST);fits=read(OUT/'normal_fits.json');thresholds=read(OUT/'thresholds.json');oldfits=read(af.OUT/'normal_fits.json');parameters=read(af.PARAM);rows=[]
 from src.utils import dists2map
 frozen={(r['class_name'],r['seed'],r['image']):r['scores'] for r in gzread(OUT/'scores.json.gz') if r['condition']=='clean'}
 for cls,spec in m['classes'].items():
  ids=[spec['test'][i] for i in np.linspace(0,len(spec['test'])-1,8,dtype=int)]
  for seed in SEEDS:
   bh,bl=make_bank(spec,seed);tl=torch.tensor(bl,device='cuda');bv=bh-bl
   with np.load(af.WORK/'banks'/cls/f'{seed}.npz') as z:tb=torch.tensor(z['bank'],device='cuda')
   fit=fits[cls][str(seed)];oldfit=oldfits[cls][str(seed)];param=parameters[f'ad_common448_k4_s{seed}'][cls]['experts']['AD'];start_resources=af.gpu_snapshot()
   for j,image in enumerate(ids[:2]+ids):
    # Decode excluded equally; all resize, normalization, encoder, PCA, matching and map readout timed.
    with Image.open(DATA/image) as im:original=im.convert('RGB').copy()
    for arm in (['R0','R1','R6'] if j%2==0 else ['R6','R1','R0']):
     torch.cuda.synchronize();start=time.perf_counter()
     rgb=np.asarray(original.resize((448,448),Image.Resampling.BILINEAR));f=encode(wrapper,rgb);keep=mask(wrapper,f,32)
     d,_=match(torch.tensor(norm(f),device='cuda'),tb);ad=np.where(keep,d.reshape(32,32),0)
     base=dists2map(ad,(448,448,3));score=af.expert(top(ad),float(base.max()),param)[0];amap=base
     if arm!='R0':
      low=cv2.resize(rgb,(672,672),interpolation=cv2.INTER_LINEAR);lf=encode(wrapper,low);lk=mask(wrapper,lf,48);l=norm(lf)
      dl,jl=match(torch.tensor(l,device='cuda'),tl)
      if arm=='R1':
       grid=combine_grids(ad,np.where(lk,dl.reshape(48,48),0),oldfit['AD'],oldfit['A672'],48);score=top(grid);amap=render(grid)
      else:
       h=norm(encode(wrapper,np.asarray(original.resize((672,672),Image.Resampling.BILINEAR))))
       e=np.linalg.norm((h-l)-bv[jl],axis=1).reshape(48,48)-np.array(fit['source']['R6']['centers'])[(jl//(len(bl)//4)).reshape(48,48)]
       detail=zscore(e,fit['branches']['R6']);score=float(max(zscore(score,fit['base']),zscore(top(e[lk]),fit['branches']['R6']))) if fit['branches']['R6']['available'] else float(zscore(score,fit['base']))
       detail=np.where(lk,detail,min(0,float(detail[lk].min())));amap=np.maximum(zscore(base,fit['map_base']),render(detail)) if fit['branches']['R6']['available'] else zscore(base,fit['map_base'])
     torch.cuda.synchronize();end=time.perf_counter();err=abs(score-frozen[cls,seed,image][arm]);assert np.isfinite(amap).all();assert err<2e-3,(cls,seed,image,arm,err);assert (score>thresholds[cls][str(seed)][arm])==(frozen[cls,seed,image][arm]>thresholds[cls][str(seed)][arm]),'FRESH_DECISION_MISMATCH'
     if j>=2:rows.append(dict(class_name=cls,seed=seed,image=image,arm=arm,total_ms=(end-start)*1000,score=score,frozen_score_abs_error=err,resource_start=start_resources))
   del tb,tl,bh,bl,bv;torch.cuda.empty_cache();print(cls,seed,flush=True)
 summary={a:{'p50_ms':float(np.median([r['total_ms'] for r in rows if r['arm']==a])),'p95_ms':float(np.quantile([r['total_ms'] for r in rows if r['arm']==a],.95))} for a in ['R0','R1','R6']}
 ratio=summary['R6']['p95_ms']/summary['R1']['p95_ms']
 save(OUT/'benchmark.json',dict(status='COMPLETE',source_sha256=sha(Path(__file__)),pid=os.getpid(),records=rows,summary=summary,R6_over_R1_p95=ratio,cost_gate=ratio<=2,start=initial,end=af.gpu_snapshot(),new_query_forwards=1080,peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(),peak_cpu_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,decode_and_bank_setup_excluded=True,preprocess_encoder_PCA_matching_image_and_map_included=True,bank_resident=True,warning='resource snapshots supplied; continuous exclusive occupancy is not guaranteed'))
 print(summary,flush=True)
if __name__=='__main__':main()
