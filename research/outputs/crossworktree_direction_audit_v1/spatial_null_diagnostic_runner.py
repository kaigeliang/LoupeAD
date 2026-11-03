import json,hashlib
from pathlib import Path
import numpy as np,cv2
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score
root=Path('/data/disk1/home/kgliang033/runs/reference_full_cohort_v1_20261030/reconstructed');bp=root/'case_bundle.json';b=json.loads(bp.read_text());allrows=[];results=[];hashed={}; diagnostics=[]
for seed in [17,43]:
 cases=[c for c in b['cases'] if c['class_name']=='candle' and c['seed']==seed];normal=sorted([c['image'] for c in cases if not c['label']],key=lambda k:hashlib.sha256(k.encode()).hexdigest());assert len(normal)==100
 fit=set(normal[:50]);cal=set(normal[50:75]);maps={}
 for c in cases:
  p=root/c['npz'];h=hashlib.sha256(p.read_bytes()).hexdigest();assert h==c['npz_sha256'];hashed[c['key']]=h
  with np.load(p) as z:x=np.where(z['keep'].astype(bool).reshape(1,1024),z['distances_by_ref'].astype(float),0);u=x[:4].min(axis=0)
  maps[c['image']]=gaussian_filter(cv2.resize(u.reshape(32,32),(448,448),interpolation=cv2.INTER_LINEAR),4).astype(np.float32)
 stack=np.stack([maps[k] for k in sorted(fit)]).astype(float);mu=stack.mean(axis=0);sd=np.maximum(stack.std(axis=0,ddof=1),1e-6);smu=np.roll(mu,(224,224),(0,1));ssd=np.roll(sd,(224,224),(0,1));rows=[]
 for c in cases:
  k=c['image'];m=maps[k];row=dict(image=k,seed=seed,label=c['label'],role='fit' if k in fit else 'cal' if k in cal else 'eval',raw_max=float(m.max()),raw_top1=float(np.sort(m.ravel())[-2007:].mean()),spatial_z_max=float(((m-mu)/sd).max()),shifted_z_max=float(((m-smu)/ssd).max()));rows.append(row)
 winner=max([r for r in rows if r['role']=='cal'],key=lambda r:r['spatial_z_max']);m=maps[winner['image']];z=(m-mu)/sd;loc=np.unravel_index(z.argmax(),z.shape);diagnostics.append(dict(seed=seed,image=winner['image'],coordinate=[int(x) for x in loc],fit_sd=float(sd[loc]),fit_mean=float(mu[loc]),cal_map=float(m[loc]),z=float(z[loc])))
 for arm in ['raw_max','raw_top1','spatial_z_max','shifted_z_max']:
  th=max(r[arm] for r in rows if r['role']=='cal');ev=[r for r in rows if r['role']=='eval'];results.append(dict(seed=seed,arm=arm,threshold=th,auroc=float(roc_auc_score([r['label'] for r in ev],[r[arm] for r in ev])),fp=sum(r[arm]>th for r in ev if not r['label']),tp=sum(r[arm]>th for r in ev if r['label']),normal_n=sum(not r['label'] for r in ev),anomaly_n=sum(bool(r['label']) for r in ev)))
 allrows+=rows
out=dict(diagnostics=diagnostics,results=results,rows=allrows,arrays_hashed=len(hashed),bundle_sha256=hashlib.sha256(bp.read_bytes()).hexdigest());Path('/tmp/cv_spatial_null_result.json').write_text(json.dumps(out,indent=2));print(diagnostics)
