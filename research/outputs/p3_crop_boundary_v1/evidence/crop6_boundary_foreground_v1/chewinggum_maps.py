import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import json,csv,hashlib,time
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
def roc_auc_score(y,s):
 y=np.asarray(y,dtype=bool);n=int(y.sum());m=len(y)-n;return float((rankdata(s)[y].sum()-n*(n+1)/2)/(n*m))
R=Path('/mnt/data/kaigeliang/p3_native_crop6_v1_20261023');O=Path('/mnt/data/kaigeliang/p3_boundary_foreground_cpu_20261023');O.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def fit(v):
 q=np.quantile(v,[.25,.5,.75]);assert q[2]-q[0]>1e-8;return [float(q[1]),float(q[2]-q[0])]
def score(x,p):return np.maximum((x[:,0]-p[0][0])/p[0][1],(x[:,1]-p[1][0])/p[1][1])
def scalars(m):
 v=m.ravel().astype(float);k=len(v)//100;return [float(np.partition(v,len(v)-k)[-k:].mean()),float(v.max())]
plan=dict(status='FROZEN_BEFORE_NEW_METRICS',candidate='chewinggum normal-foreground boundary whole takeover',seeds=[17,29,43],conditions=['clean','dim_070','bright_130','shift_12_m8'],gate='RGB Otsu foreground boundary; g=clip((distance_to_foreground_boundary-14)/14,0,1); reject localization=>whole-only; no zero maps',formula='new=(1-.5*g)*W/IQR_W + .5*g*H/IQR_H; outside28px unchanged HF; never zero boundary; no anomaly-label fitting',fit='existing50normalfit for new top/max median/IQR; original50normalthreshold rank49strictgreater; pixelmax rank49 for diagnostic mask',edge_diagnostics='GT intersects estimated foreground boundary28 defines boundary-image; mask is query-RGB localization only. No GT used to fit gate. Geometry-rejected images use whole-only.',source_sha256=sha(Path(__file__)))
(O/'chewinggum_plan.json').write_text(json.dumps(plan,indent=2));start=time.time();yy,xx=np.mgrid[:448,:448];d=np.minimum.reduce([yy,xx,447-yy,447-xx]);g=np.clip((d-14)/14,0,1).astype(np.float32);band=d<28
assert np.all(g[d<=14]==0) and np.all(g[d>=28]==1)
# Algebra test: whole retained everywhere, boundaries never forcibly zeroed.
w=np.ones((448,448),np.float32);h=np.zeros_like(w);test=(1-.5*g)*w+.5*g*h;assert test.min()>=.5 and np.all(test[d<=14]==1)

from PIL import Image
from scipy.ndimage import gaussian_filter,label,binary_fill_holes,distance_transform_edt
import importlib.util
sp=importlib.util.spec_from_file_location('geometry',R/'geometry.py');geom=importlib.util.module_from_spec(sp);sp.loader.exec_module(geom)
def locate(a):
 rgb=np.array(Image.fromarray(a).resize((448,448),Image.Resampling.BILINEAR));gray=gaussian_filter(rgb@np.array([.299,.587,.114]),2);hist=np.bincount(np.clip(gray.astype(int),0,255).ravel(),minlength=256).astype(float);prob=hist/hist.sum();omega=np.cumsum(prob);mu=np.cumsum(prob*np.arange(256));var=(mu[-1]*omega-mu)**2/(omega*(1-omega)+1e-15);threshold=int(np.argmax(var));lab,n=label(gray>threshold,structure=np.ones((3,3)));sizes=np.bincount(lab.ravel());sizes[0]=0;mask=binary_fill_holes(lab==sizes.argmax());yy,xx=np.nonzero(mask)
 if not len(xx):raise ValueError('Empty component')
 center=np.array([xx.mean(),yy.mean()]);area=mask.mean();contrast=np.median(gray[mask])-np.median(gray[~mask]);touch=bool(xx.min()<2 or yy.min()<2 or xx.max()>=446 or yy.max()>=446)
 return dict(center=center,area=area,contrast=contrast,touch=touch,mask=mask,rgb=rgb,box=[int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())],otsu=threshold)

BOUNDS=[0.1478435905612245, 0.24862284757653058]
MINCONTRAST=146.45767520145188

gates={};gate_log={}
def gate(row):
 key=(row['image'],row['condition'])
 if key not in gates:
  rgb=np.asarray(Image.open(R/'assets/rgb'/row['image']).convert('RGB'));rgb=geom.stress_rgb(rgb,row['condition']);z=locate(rgb)
  reject=z['touch'] or not BOUNDS[0]<=z['area']<=BOUNDS[1] or z['contrast']<MINCONTRAST
  distance=np.maximum(distance_transform_edt(z['mask']),distance_transform_edt(~z['mask']))
  gates[key]=np.zeros((448,448),dtype=np.float32) if reject else np.clip((distance-14)/14,0,1).astype('float32')
  gate_log[str(key)]={'reject':bool(reject),'area':float(z['area']),'contrast':float(z['contrast'])}
 return gates[key]

rec=read(R/'score_receipt.json');seal=read(R/'evaluationinput_seal.json');assert sha(R/'evaluation/masks.npz')==seal['artifacts']['evaluation/masks.npz'];gtidx=read(R/'evaluation/index.json');gtlookup={(r['image'],r['condition']):i for i,r in enumerate(gtidx)};masks=np.load(R/'evaluation/masks.npz')['masks'];rows=[];paramsout={};source={};metric=[]
for seed in plan['seeds']:
 root=R/f'groups/chewinggum_s{seed}';receipt=read(root/'score_receipt.json');assert sha(root/'score_receipt.json')==rec['groups'][f'chewinggum_s{seed}']['sha256'];rawsha=sha(root/'rawmaps.npy');assert rawsha==receipt['artifacts']['rawmaps.npy'];source[str(root/'rawmaps.npy')]=rawsha
 idx=read(root/'index.json');old=read(root/'scores.json');p=read(root/'parameters.json');raw=np.load(root/'rawmaps.npy',mmap_mode='r');sv={'HiFusion':[],'BoundaryWhole':[],'W_same_readout':[]}
 def maps(i):
  g=gate(idx[i]);w,h,l=raw[i];wn=w/p['scales']['W']['iqr'];hn=h/p['scales']['H']['iqr'];return {'HiFusion':(.5*wn+.5*hn).astype(np.float32),'BoundaryWhole':((1-.5*g)*wn+.5*g*hn).astype(np.float32),'W_same_readout':w}
 for i in range(len(idx)):
  for arm,m in maps(i).items():sv[arm].append(scalars(m))
 fi=[i for i,r in enumerate(idx) if r['group']=='normal_fit'];ti=[i for i,r in enumerate(idx) if r['group']=='normal_threshold'];all_scores={};thresholds={};pixel_tau={}
 for arm in sv:
  sv[arm]=np.array(sv[arm]);fits=[fit(sv[arm][fi,j]) for j in [0,1]];s=score(sv[arm],fits);tau=float(np.sort(s[ti])[48]);pt=float(np.sort(sv[arm][ti,1])[48]);all_scores[arm]=s;thresholds[arm]=tau;pixel_tau[arm]=pt;paramsout[f'{seed}/{arm}']=dict(fit=fits,threshold=tau,pixel_threshold=pt)
  if arm!='BoundaryWhole':assert max(abs(s-np.array([r['scores'][arm] for r in old])))<1e-5
 for i,r in enumerate(idx):
  if r['group']!='test':continue
  j=gtlookup[r['image'],r['condition']];gt=masks[j].astype(bool);edge=gt&(gate(r)<1);label=int(gtidx[j]['label'])
  for arm,m in maps(i).items():
   pred=m>pixel_tau[arm];s=float(all_scores[arm][i]);rows.append(dict(seed=seed,image=r['image'],condition=r['condition'],arm=arm,label=label,score=s,threshold=thresholds[arm],positive=s>thresholds[arm],edge_image=bool(edge.any()),edge_GT_pixels=int(edge.sum()),edge_TP_pixels=int((pred&edge).sum()),edge_any_hit=bool((pred&edge).any()),all_GT_pixels=int(gt.sum()),all_TP_pixels=int((pred&gt).sum())))
 for co in plan['conditions']:
  for arm in sv:
   rr=[r for r in rows if r['seed']==seed and r['condition']==co and r['arm']==arm];pos=[r for r in rr if r['label']];neg=[r for r in rr if not r['label']];ed=[r for r in pos if r['edge_image']];total=sum(r['edge_GT_pixels'] for r in ed)
   metric.append(dict(seed=seed,condition=co,arm=arm,recall=np.mean([r['positive'] for r in pos]),fpr=np.mean([r['positive'] for r in neg]),auroc=roc_auc_score([r['label'] for r in rr],[r['score'] for r in rr]),edge_images=len(ed),edge_image_recall=np.mean([r['positive'] for r in ed]) if ed else None,edge_pixel_recall=sum(r['edge_TP_pixels'] for r in ed)/total if total else None,edge_any_hit=np.mean([r['edge_any_hit'] for r in ed]) if ed else None))
for name,data in [('chewinggum_predictions.csv',rows),('chewinggum_metrics.csv',metric)]:
 with (O/name).open('w',newline='') as f:
  z=csv.DictWriter(f,fieldnames=list(data[0]));z.writeheader();z.writerows(data)
(O/'chewinggum_parameters.json').write_text(json.dumps(paramsout,indent=2));(O/'chewinggum_receipt.json').write_text(json.dumps(dict(status='COMPLETE_CPU_ONLY',seconds=time.time()-start,source_maps=source,source_sha256=sha(Path(__file__)),plan_sha256=sha(O/'chewinggum_plan.json'),GPU=False,outputs={p.name:sha(p) for p in O.glob('chewinggum_*') if p.suffix in ['.csv','.json'] and p.name!='chewinggum_receipt.json'}),indent=2));print('chewinggum CPU complete',time.time()-start)

(O/'chewinggum_gate_log.json').write_text(json.dumps(gate_log,indent=2))
