"""Exact pixel metrics of sealed LOO maps, all normal pixels and 4-connected regions."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='2'
import json,sys,tempfile,shutil
from pathlib import Path
import numpy as np, cv2
from scipy.ndimage import gaussian_filter,label
from scripts.reference_influence.run import ROOT,read,sha,dump,core
from scripts.context_mixture.evaluate import load_gt

def exact(v,y,w):
 n=len(v); pos=int(np.count_nonzero(y)); neg=n-pos; assert pos and neg
 order=np.argsort(v,kind='stable')[::-1]; tp0=fp0=0; mass0=0.; auc=ap=pro_area=0.; x0=z0=0.; start=0
 while start<n:
  end=min(start+1_000_000,n)
  if end<n and v[order[end-1]]==v[order[end]]:
   target=v[order[end]]; lo=end; hi=n
   while lo<hi:
    mid=(lo+hi)//2
    if v[order[mid]]==target: lo=mid+1
    else: hi=mid
   if lo-start>2_000_000:
    first=start; last=end
    while first<last:
     mid=(first+last)//2
     if v[order[mid]]>target: first=mid+1
     else: last=mid
    if first>start: end=first
    else:
     ct=0; mass=0.
     for st in range(start,lo,1_000_000):
      ids=order[st:min(st+1_000_000,lo)]; ct+=int(np.count_nonzero(y[ids])); mass+=float(np.sum(w[ids],dtype=np.float64))
     tp=tp0+ct; fp=fp0+(lo-start)-ct; x=fp/neg; z=mass0+mass
     ap+=(ct/pos)*(tp/lo); auc+=((fp-fp0)/neg)*((tp0+tp)/(2*pos))
     if x0<.3:
      right=min(x,.3); frac=(right-x0)/(x-x0) if x>x0 else 1.; zr=z0+frac*(z-z0); pro_area+=(right-x0)*(z0+zr)/2
     tp0=tp;fp0=fp;mass0=z;x0=x;z0=z;start=lo
     continue
   else: end=lo
  ix=order[start:end]; scores=v[ix]; yy=y[ix]; ww=w[ix]; ends=np.r_[np.flatnonzero(scores[:-1]!=scores[1:]),len(scores)-1]
  tp=np.cumsum(yy,dtype=np.int64)[ends]+tp0; seen=np.arange(start+1,end+1,dtype=np.int64)[ends]; fp=seen-tp
  dt=np.diff(np.r_[tp0,tp]); df=np.diff(np.r_[fp0,fp]); ap+=float(np.sum(dt/pos*(tp/seen))); auc+=float(np.sum(df/neg*(np.r_[tp0,tp[:-1]]+tp)/(2*pos)))
  mass=np.cumsum(ww,dtype=np.float64)[ends]+mass0; xs=fp/neg; prevx=np.r_[x0,xs[:-1]]; prevz=np.r_[z0,mass[:-1]]
  valid=prevx<.30; right=np.minimum(xs,.30); denom=xs-prevx; frac=np.divide(right-prevx,denom,out=np.ones_like(right),where=denom>0); zright=prevz+frac*(mass-prevz)
  pro_area+=float(np.sum(np.where(valid,(right-prevx)*(prevz+zright)/2,0)))
  tp0=int(tp[-1]);fp0=int(fp[-1]); mass0=float(mass[-1]);x0=float(xs[-1]);z0=mass0;start=end
 del order
 return {'pixel_ap':ap,'pixel_auroc':auc,'aupro30':pro_area/.3,'positive_pixels':pos,'negative_pixels':neg}

def main(path):
 p=Path(path); seal=read(p/'seal.json'); assert seal['status']=='PREDICTIONS_SEALED'
 for n,h in seal['files'].items(): assert sha(p/n)==h
 for n,path in [('inventory',ROOT/'research/outputs/deep_position_control_v1/cache_inventory.json'),('contract',ROOT/'research/outputs/context_mixture_pilot_v1/contract.json'),('official_core',ROOT/'scripts/crop_fusion/core.py'),('runner',ROOT/'scripts/reference_influence/run.py')]: assert sha(path)==seal['bindings'][n]
 rows=read(p/'predictions.json'); assert len(rows)==459
 for r in rows: assert sha(p/r['map'])==r['map_sha256']
 contract=read(ROOT/'research/outputs/context_mixture_pilot_v1/contract.json'); results=[]; cv2.setNumThreads(1)
 with tempfile.TemporaryDirectory(prefix='pixel_work_',dir=p) as td:
  for sc in contract['scope']:
   ds=sc['dataset'];cl=sc['class_name']; rr=[r for r in rows if r['dataset']==ds and r['class_name']==cl and r['role']=='test']; sizes=[int(np.prod(sc['expected_assets'][r['image']]['size_wh'])) for r in rr]; off=np.r_[0,np.cumsum(sizes)]; n=int(off[-1]);
   y=np.memmap(Path(td)/'labels',dtype='bool',mode='w+',shape=(n,)); w=np.memmap(Path(td)/'weights',dtype='float32',mode='w+',shape=(n,)); v=np.memmap(Path(td)/'values',dtype='float64',mode='w+',shape=(n,)); regions=0
   for j,r in enumerate(rr):
    asset=sc['expected_assets'][r['image']]; gt=load_gt(ds,asset); comp,count=label(gt,structure=np.array([[0,1,0],[1,1,1],[0,1,0]],np.int8));regions+=count; sl=slice(off[j],off[j+1]); y[sl]=gt.ravel(); weights=np.zeros(gt.shape,np.float32)
    if count:
     areas=np.bincount(comp.ravel()); weights[gt]=1/areas[comp[gt]]
    w[sl]=weights.ravel()
   assert regions>0
   for start in range(0,n,1_000_000): w[start:start+1_000_000]/=regions
   for arm in range(5):
    for j,r in enumerate(rr):
     asset=sc['expected_assets'][r['image']]; hw=asset['size_wh'][::-1]
     with np.load(p/r['map'],allow_pickle=False) as z: grid=z['full'] if arm==0 else z['loo'][arm-1]
     v[off[j]:off[j+1]]=gaussian_filter(core.whole_map(grid,hw),4).ravel()
    result={'dataset':ds,'class_name':cl,'arm':arm,'regions':int(regions),**exact(v,y,w)};results.append(result); print('PIXEL',ds,cl,arm,result,flush=True)
   del y,w,v
   for name in ('labels','weights','values'): (Path(td)/name).unlink()
 dump(p/'pixel_evaluation.json',{'status':'PIXEL_EVALUATION_COMPLETE','results':results,'method':'exact score tie grouped AP/AUROC and 4-connected equal-region AUPRO@0.30; float32 region weights','prediction_seal_sha256':sha(p/'seal.json')})
 dump(p/'pixel_evaluation_seal.json',{'pixel_evaluation.json':sha(p/'pixel_evaluation.json'),'prediction_seal_sha256':sha(p/'seal.json'),'evaluator_sha256':sha(__file__),'gt_loader_sha256':sha(ROOT/'scripts/context_mixture/evaluate.py')})
if __name__=='__main__':main(sys.argv[1])
