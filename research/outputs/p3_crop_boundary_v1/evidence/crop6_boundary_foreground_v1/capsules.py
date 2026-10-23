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
plan=dict(status='FROZEN_BEFORE_NEW_METRICS',candidate='capsules boundary whole takeover',seeds=[17,29,43],conditions=['clean','dim_070','bright_130','shift_12_m8'],gate='g=clip((distance_to_canvas_edge-14)/14,0,1); all4edges symmetric',formula='new=(1-.5*g)*W/IQR_W + .5*g*H/IQR_H; outside28px unchanged HF; never zero boundary; no anomaly-label fitting',fit='existing50normalfit for new top/max median/IQR; original50normalthreshold rank49strictgreater; pixelmax rank49 for diagnostic mask',edge_diagnostics='GT intersects outer28px defines edge image; pixel recall within GT&outer28px and anyhit of those pixels; also missed anomaly transitions. Not newly independent confirmation.',source_sha256=sha(Path(__file__)))
(O/'capsules_plan.json').write_text(json.dumps(plan,indent=2));start=time.time();yy,xx=np.mgrid[:448,:448];d=np.minimum.reduce([yy,xx,447-yy,447-xx]);g=np.clip((d-14)/14,0,1).astype(np.float32);band=d<28
assert np.all(g[d<=14]==0) and np.all(g[d>=28]==1)
# Algebra test: whole retained everywhere, boundaries never forcibly zeroed.
w=np.ones((448,448),np.float32);h=np.zeros_like(w);test=(1-.5*g)*w+.5*g*h;assert test.min()>=.5 and np.all(test[d<=14]==1)
rec=read(R/'score_receipt.json');seal=read(R/'evaluationinput_seal.json');assert sha(R/'evaluation/masks.npz')==seal['artifacts']['evaluation/masks.npz'];gtidx=read(R/'evaluation/index.json');gtlookup={(r['image'],r['condition']):i for i,r in enumerate(gtidx)};masks=np.load(R/'evaluation/masks.npz')['masks'];rows=[];paramsout={};source={};metric=[]
for seed in plan['seeds']:
 root=R/f'groups/capsules_s{seed}';receipt=read(root/'score_receipt.json');assert sha(root/'score_receipt.json')==rec['groups'][f'capsules_s{seed}']['sha256'];rawsha=sha(root/'rawmaps.npy');assert rawsha==receipt['artifacts']['rawmaps.npy'];source[str(root/'rawmaps.npy')]=rawsha
 idx=read(root/'index.json');old=read(root/'scores.json');p=read(root/'parameters.json');raw=np.load(root/'rawmaps.npy',mmap_mode='r');sv={'HiFusion':[],'BoundaryWhole':[],'W_same_readout':[]}
 def maps(i):
  w,h,l=raw[i];wn=w/p['scales']['W']['iqr'];hn=h/p['scales']['H']['iqr'];return {'HiFusion':(.5*wn+.5*hn).astype(np.float32),'BoundaryWhole':((1-.5*g)*wn+.5*g*hn).astype(np.float32),'W_same_readout':w}
 for i in range(len(idx)):
  for arm,m in maps(i).items():sv[arm].append(scalars(m))
 fi=[i for i,r in enumerate(idx) if r['group']=='normal_fit'];ti=[i for i,r in enumerate(idx) if r['group']=='normal_threshold'];all_scores={};thresholds={};pixel_tau={}
 for arm in sv:
  sv[arm]=np.array(sv[arm]);fits=[fit(sv[arm][fi,j]) for j in [0,1]];s=score(sv[arm],fits);tau=float(np.sort(s[ti])[48]);pt=float(np.sort(sv[arm][ti,1])[48]);all_scores[arm]=s;thresholds[arm]=tau;pixel_tau[arm]=pt;paramsout[f'{seed}/{arm}']=dict(fit=fits,threshold=tau,pixel_threshold=pt)
  if arm!='BoundaryWhole':assert max(abs(s-np.array([r['scores'][arm] for r in old])))<1e-5
 for i,r in enumerate(idx):
  if r['group']!='test':continue
  j=gtlookup[r['image'],r['condition']];gt=masks[j].astype(bool);edge=gt&band;label=int(gtidx[j]['label'])
  for arm,m in maps(i).items():
   pred=m>pixel_tau[arm];s=float(all_scores[arm][i]);rows.append(dict(seed=seed,image=r['image'],condition=r['condition'],arm=arm,label=label,score=s,threshold=thresholds[arm],positive=s>thresholds[arm],edge_image=bool(edge.any()),edge_GT_pixels=int(edge.sum()),edge_TP_pixels=int((pred&edge).sum()),edge_any_hit=bool((pred&edge).any()),all_GT_pixels=int(gt.sum()),all_TP_pixels=int((pred&gt).sum())))
 for co in plan['conditions']:
  for arm in sv:
   rr=[r for r in rows if r['seed']==seed and r['condition']==co and r['arm']==arm];pos=[r for r in rr if r['label']];neg=[r for r in rr if not r['label']];ed=[r for r in pos if r['edge_image']];total=sum(r['edge_GT_pixels'] for r in ed)
   metric.append(dict(seed=seed,condition=co,arm=arm,recall=np.mean([r['positive'] for r in pos]),fpr=np.mean([r['positive'] for r in neg]),auroc=roc_auc_score([r['label'] for r in rr],[r['score'] for r in rr]),edge_images=len(ed),edge_image_recall=np.mean([r['positive'] for r in ed]) if ed else None,edge_pixel_recall=sum(r['edge_TP_pixels'] for r in ed)/total if total else None,edge_any_hit=np.mean([r['edge_any_hit'] for r in ed]) if ed else None))
for name,data in [('capsules_predictions.csv',rows),('capsules_metrics.csv',metric)]:
 with (O/name).open('w',newline='') as f:
  z=csv.DictWriter(f,fieldnames=list(data[0]));z.writeheader();z.writerows(data)
(O/'capsules_parameters.json').write_text(json.dumps(paramsout,indent=2));(O/'capsules_receipt.json').write_text(json.dumps(dict(status='COMPLETE_CPU_ONLY',seconds=time.time()-start,source_maps=source,source_sha256=sha(Path(__file__)),plan_sha256=sha(O/'capsules_plan.json'),GPU=False,outputs={p.name:sha(p) for p in O.glob('capsules_*') if p.suffix in ['.csv','.json'] and p.name!='capsules_receipt.json'}),indent=2));print('capsules CPU complete',time.time()-start)
