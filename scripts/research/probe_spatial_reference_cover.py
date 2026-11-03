"""CPU-only frozen-reference spatial coverage diagnostic; no model or calibration."""
import argparse,csv,hashlib,json,time
from pathlib import Path
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def score(d):return float(np.sort(d.ravel())[-10:].mean())
def amap(d):return gaussian_filter(cv2.resize(d,(448,448),interpolation=cv2.INTER_LINEAR),sigma=4).astype(np.float32)
def run(a):
 t=time.monotonic();p=json.loads(a.protocol.read_text());b=json.loads(a.bundle.read_text());assert sha(a.bundle)==p['bundle_sha256'] and b['status']=='PASS'
 a.out.mkdir(parents=True,exist_ok=False);rows=[];parity=0.;hashes=[]
 for c in b['cases']:
  path=a.bundle.parent/c['npz'];assert sha(path)==c['npz_sha256'];hashes.append(dict(path=str(path),sha256=c['npz_sha256']))
  with np.load(path,allow_pickle=False) as z:
   ds=z['distances_by_ref'].astype(np.float64);keep=z['keep'].reshape(32,32);gt=z['gt448'].astype(bool)
  assert ds.shape==(8,1024) and np.isfinite(ds).all()
  for k in p['k']:
   per=np.where(keep[None],ds[:k].reshape(k,32,32),0.);u=per.min(0);us=score(u);ss=np.array([score(x) for x in per]);r=int(ss.argmin());cs=float(ss[r]);assert cs>=us-1e-12
   err=abs(us-c[f'score{k}_historical']);parity=max(parity,err);assert err<=2e-5
   um=amap(u);maps=np.stack([amap(x) for x in per]);cm=maps[r];tau=c[f'threshold{k}'];eta=c[f'map_threshold{k}']
   # Independent top10 calculation via partition also verifies exact aggregation.
   assert abs(us-float(np.partition(u.ravel(),-10)[-10:].sum()/10))<1e-12
   row={n:c[n] for n in ['key','image','class_name','seed','label']};row.update(k=k,union_score=us,coherent_score=cs,gap=cs-us,coherent_reference=r,union_alarm=us>tau,coherent_alarm=cs>tau,image_joint=(us<=tau and bool(np.all(ss>tau))),union_map_peak=float(um.max()),coherent_map_peak=float(cm.max()),union_positive_pixels=int((um>eta).sum()),coherent_positive_pixels=int((cm>eta).sum()),all_single_map_positive=bool(np.all(maps.reshape(k,-1).max(1)>eta)),normal_map_joint=bool(um.max()<=eta and np.all(maps.reshape(k,-1).max(1)>eta)))
   if gt.any():
    peaks=maps[:,gt].max(1);up=float(um[gt].max());cp=float(cm[gt].max());row.update(gt_union_peak=up,gt_coherent_peak=cp,gt_union_hit=up>eta,gt_coherent_hit=cp>eta,gt_joint=bool(up<=eta and np.all(peaks>eta)),restored_alarm_with_gt_hit=bool(us<=tau and cs>tau and cp>eta))
   else:row.update(gt_union_peak=None,gt_coherent_peak=None,gt_union_hit=None,gt_coherent_hit=None,gt_joint=None,restored_alarm_with_gt_hit=None)
   rows.append(row)
 with (a.out/'image_metrics.csv').open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 groups=[]
 for cls,seed,k in sorted({(r['class_name'],r['seed'],r['k']) for r in rows}):
  sub=[r for r in rows if (r['class_name'],r['seed'],r['k'])==(cls,seed,k)];y=[r['label'] for r in sub];g=dict(class_name=cls,seed=seed,k=k,gap_auc=roc_auc_score(y,[r['gap'] for r in sub]),union_auc=roc_auc_score(y,[r['union_score'] for r in sub]),coherent_auc=roc_auc_score(y,[r['coherent_score'] for r in sub]))
  for label,name in [(0,'normal'),(1,'anomaly')]:
   rr=[r for r in sub if r['label']==label];g[name]=dict(n=len(rr),union_alarms=sum(r['union_alarm'] for r in rr),coherent_alarms=sum(r['coherent_alarm'] for r in rr),image_joint=sum(r['image_joint'] for r in rr),map_joint=sum(r['normal_map_joint'] for r in rr),gap_mean=float(np.mean([r['gap'] for r in rr])),gap_median=float(np.median([r['gap'] for r in rr])))
   if label:g[name].update(gt_joint=sum(r['gt_joint'] for r in rr),union_gt_hits=sum(r['gt_union_hit'] for r in rr),coherent_gt_hits=sum(r['gt_coherent_hit'] for r in rr),restored_alarm_with_gt_hit=sum(r['restored_alarm_with_gt_hit'] for r in rr))
  groups.append(g)
 result=dict(status='PASS',protocol_sha256=sha(a.protocol),source_sha256=sha(__file__),bundle_sha256=sha(a.bundle),case_records=len(b['cases']),unique_images=len({c['image'] for c in b['cases']}),rows=len(rows),groups=groups,original_score_maxabs=parity,new_forwards=0,training=0,threshold_fits=0,elapsed_seconds=time.monotonic()-t,arrays_verified=hashes,csv_sha256=sha(a.out/'image_metrics.csv'),limits=p['limits'])
 (a.out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result[k] for k in ['status','rows','original_score_maxabs','elapsed_seconds']}))
if __name__=='__main__':
 q=argparse.ArgumentParser();q.add_argument('--bundle',type=Path,required=True);q.add_argument('--protocol',type=Path,required=True);q.add_argument('--out',type=Path,required=True);run(q.parse_args())
