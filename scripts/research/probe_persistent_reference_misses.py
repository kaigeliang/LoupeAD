"""CPU saved-distance diagnosis, never fits thresholds or claims feature absence.
CLI: --bundle FULL_COHORT_BUNDLE --protocol JSON --out NEW_DIRECTORY.
"""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def score(x): return float(np.partition(x.ravel(),-10)[-10:].mean())
def amap(x): return gaussian_filter(cv2.resize(x.reshape(32,32),(448,448)),4).astype(np.float32)
def main(a):
 p=json.loads(a.protocol.read_text());b=json.loads(a.bundle.read_text());assert sha(a.bundle)==p['bundle_sha256'];assert sha(__file__)==p['source_sha256'];a.out.mkdir(parents=True,exist_ok=False)
 rows=[];images=[]
 for c in b['cases']:
  f=a.bundle.parent/c['npz'];assert sha(f)==c['npz_sha256']
  with np.load(f,allow_pickle=False) as z:raw=z['distances_by_ref'].astype(float);keep=z['keep'].astype(bool).ravel();gt=z['gt448'].astype(bool)
  assert raw.shape==(8,1024) and np.isfinite(raw).all();d=raw*keep;ss=np.array([score(x) for x in d]);maps=[amap(x) for x in d];support=cv2.resize(gt.astype(float),(32,32),interpolation=cv2.INTER_AREA).ravel()>0
  for k in (4,8):
   tau=c[f'threshold{k}'];eta=c[f'map_threshold{k}'];u=d[:k].min(0);um=amap(u);us=score(u);assert abs(us-c[f'score{k}_historical'])<2e-5
   base={n:c[n] for n in ('key','image','class_name','seed','label')};base.update(k=k,tau=tau,eta=eta,all_single_image_miss=bool(ss[:k].max()<=tau),union_score=us,union_alarm=us>tau,all_single_gt_miss=bool(max(m[gt].max() for m in maps[:k])<=eta) if gt.any() else None)
   images.append(base)
   for ref,x,m in [(r,d[r],maps[r]) for r in range(k)]+[(-1,u,um)]:
    r=dict(base,reference=ref,score=score(x),map_peak=float(m.max()),positive_pixels=int((m>eta).sum()))
    r.update(gt_peak=float(m[gt].max()) if gt.any() else None,gt_mean=float(m[gt].mean()) if gt.any() else None,gt_peak_background_percentile=float((m[~gt]<m[gt].max()).mean()) if gt.any() else None,gt_support_tokens=int(support.sum()),gt_support_kept=int((support&keep).sum()))
    if gt.any():
     rx=raw[ref] if ref>=0 else raw[:k].min(0);r.update(raw_gt_token_peak=float(rx[support].max()),kept_gt_token_peak=float(x[support].max()))
    else:r.update(raw_gt_token_peak=None,kept_gt_token_peak=None)
    rows.append(r)
 # Normal empirical rank/cost is descriptive test-cohort comparison, not calibration.
 for r in rows:
  nn=[n for n in rows if n['label']==0 and (n['class_name'],n['seed'],n['k'],n['reference'])==(r['class_name'],r['seed'],r['k'],r['reference']) and n['key']!=r['key']]
  r['normal_comparators']=len(nn);r['normal_image_cost_at_score']=sum(n['score']>=r['score'] for n in nn)/len(nn)
  r['normal_map_cost_at_peak']=sum(n['map_peak']>=r['map_peak'] for n in nn)/len(nn)
  r['normal_map_cost_at_gt_peak']=sum(n['map_peak']>=r['gt_peak'] for n in nn)/len(nn) if r['gt_peak'] is not None else None
 groups=[]
 for cls,seed,k in sorted({(i['class_name'],i['seed'],i['k']) for i in images}):
  ii=[i for i in images if (i['class_name'],i['seed'],i['k'])==(cls,seed,k)];rr=[r for r in rows if (r['class_name'],r['seed'],r['k'])==(cls,seed,k)]
  g=dict(class_name=cls,seed=seed,k=k)
  for label,name in [(0,'normal'),(1,'anomaly')]:
   subset=[i for i in ii if i['label']==label];miss=[i for i in subset if i['all_single_image_miss']];out=dict(n=len(subset),all_single_image_miss=len(miss),union_alarms=sum(i['union_alarm'] for i in subset))
   if label:
    out['all_single_gt_miss']=sum(i['all_single_gt_miss'] for i in subset)
    out['image_and_local_persistent_miss']=sum(i['all_single_gt_miss'] for i in miss)
    cases=[]
    for i in miss:
     q=[r for r in rr if r['key']==i['key'] and r['reference']>=0];ur=next(r for r in rr if r['key']==i['key'] and r['reference']==-1)
     cases.append(dict(key=i['key'],image=i['image'],any_gt_hit=not i['all_single_gt_miss'],best_image_normal_cost=min(r['normal_image_cost_at_score'] for r in q),union_image_normal_cost=ur['normal_image_cost_at_score'],best_gt_normal_map_cost=min(r['normal_map_cost_at_gt_peak'] for r in q),best_gt_background_percentile=max(r['gt_peak_background_percentile'] for r in q),gt_support_tokens=q[0]['gt_support_tokens'],gt_support_kept=q[0]['gt_support_kept']))
    out['cases']=cases
    out['image_rank_separated_at_5pct']=sum(c['best_image_normal_cost']<=.05 for c in cases)
    out['local_rank_separated_at_5pct']=sum(c['best_gt_normal_map_cost']<=.05 for c in cases)
    out['both_rank_separated_at_5pct']=sum(c['best_image_normal_cost']<=.05 and c['best_gt_normal_map_cost']<=.05 for c in cases)
   g[name]=out
  groups.append(g)
 with (a.out/'per_reference.csv').open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 result=dict(status='PASS',bundle_sha256=sha(a.bundle),protocol_sha256=sha(a.protocol),source_sha256=sha(__file__),csv_sha256=sha(a.out/'per_reference.csv'),arrays_hashed=len(b['cases']),rows=len(rows),groups=groups,new_forwards=0,threshold_fits=0,limits=p['limits'])
 (a.out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(status='PASS',rows=len(rows))))
if __name__=='__main__':
 q=argparse.ArgumentParser();q.add_argument('--bundle',type=Path,required=True);q.add_argument('--protocol',type=Path,required=True);q.add_argument('--out',type=Path,required=True);main(q.parse_args())
