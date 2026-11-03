"""Independent saved-array replay of spatial coverage, CPU only."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np,cv2
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main(a):
 b=json.loads(a.bundle.read_text());s=json.loads((a.results/'summary.json').read_text());rows=list(csv.DictReader((a.results/'image_metrics.csv').open()));assert sha(a.bundle)==s['bundle_sha256'];assert sha(a.results/'image_metrics.csv')==s['csv_sha256']
 indexed={(r['key'],int(r['k'])):r for r in rows};assert len(indexed)==len(rows)==1420
 count=0;maxerr=0.
 def check(row,key,value):
  nonlocal count,maxerr
  observed=row[key]
  if value is None:assert observed==''
  elif isinstance(value,(bool,np.bool_)):assert observed==str(bool(value)),(key,observed,value)
  else:
   err=abs(float(observed)-float(value));maxerr=max(maxerr,err);assert err<=1e-12,(key,err)
  count+=1
 for c in b['cases']:
  path=a.bundle.parent/c['npz'];assert sha(path)==c['npz_sha256']
  with np.load(path,allow_pickle=False) as z:distance=z['distances_by_ref'].astype(float);mask=z['keep'].astype(bool).ravel();gt=z['gt448'].astype(bool)
  for k in (4,8):
   r=indexed[c['key'],k];d=distance[:k]*mask;u=np.min(d,axis=0)
   per=np.partition(d,1014,axis=1)[:,1014:].sum(axis=1)/10;us=np.partition(u,1014)[1014:].sum()/10;best=min(range(k),key=lambda i:(per[i],i));cs=per[best]
   mm=np.stack([gaussian_filter(cv2.resize(x.reshape(32,32),(448,448)),4).astype(np.float32) for x in d]);um=gaussian_filter(cv2.resize(u.reshape(32,32),(448,448)),4).astype(np.float32);cm=mm[best];tau=c[f'threshold{k}'];eta=c[f'map_threshold{k}']
   values=dict(union_score=us,coherent_score=cs,gap=cs-us,coherent_reference=best,union_alarm=us>tau,coherent_alarm=cs>tau,image_joint=us<=tau and min(per)>tau,union_map_peak=um.max(),coherent_map_peak=cm.max(),union_positive_pixels=(um>eta).sum(),coherent_positive_pixels=(cm>eta).sum(),all_single_map_positive=min(x.max() for x in mm)>eta,normal_map_joint=um.max()<=eta and min(x.max() for x in mm)>eta)
   if gt.any():values.update(gt_union_peak=um[gt].max(),gt_coherent_peak=cm[gt].max(),gt_union_hit=um[gt].max()>eta,gt_coherent_hit=cm[gt].max()>eta,gt_joint=um[gt].max()<=eta and min(x[gt].max() for x in mm)>eta,restored_alarm_with_gt_hit=us<=tau and cs>tau and cm[gt].max()>eta)
   else:values.update({n:None for n in ('gt_union_peak','gt_coherent_peak','gt_union_hit','gt_coherent_hit','gt_joint','restored_alarm_with_gt_hit')})
   for key,value in values.items():check(r,key,value)
 for g in s['groups']:
  rr=[r for r in rows if (r['class_name'],int(r['seed']),int(r['k']))==(g['class_name'],g['seed'],g['k'])]
  for key,field in [('gap_auc','gap'),('union_auc','union_score'),('coherent_auc','coherent_score')]:assert abs(g[key]-roc_auc_score([int(r['label']) for r in rr],[float(r[field]) for r in rr]))<=1e-12
 result=dict(status='PASS',source_sha256=sha(__file__),summary_sha256=sha(a.results/'summary.json'),csv_sha256=s['csv_sha256'],arrays_hashed=710,rows_checked=1420,scalar_checks=count,maxabs=maxerr,group_auc_checks=24,new_forwards=0,independence='Same-agent separate implementation; partition-based scores and explicit independent map replay, shared numerical libraries; not human validation.')
 with a.output.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
 print(json.dumps(result))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--bundle',type=Path,required=True);p.add_argument('--results',type=Path,required=True);p.add_argument('--output',type=Path,required=True);main(p.parse_args())
