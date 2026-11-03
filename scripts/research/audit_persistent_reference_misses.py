"""Separate CPU replay and table audit for persistent-miss diagnostics."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np,cv2
from scipy.ndimage import gaussian_filter

def h(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main(a):
 s=json.loads((a.results/'summary.json').read_text());b=json.loads(a.bundle.read_text());assert h(a.bundle)==s['bundle_sha256'];assert h(a.results/'per_reference.csv')==s['csv_sha256'];rows=list(csv.DictReader((a.results/'per_reference.csv').open()));ix={(r['key'],int(r['k']),int(r['reference'])):r for r in rows};assert len(ix)==len(rows)==9940
 checks=0;maxerr=0.
 def check(r,n,v):
  nonlocal checks,maxerr
  if v is None:assert r[n]==''
  elif isinstance(v,(bool,np.bool_)):assert r[n]==str(bool(v)),(n,r[n],v)
  else:
   err=abs(float(r[n])-v);maxerr=max(maxerr,err);assert err<=1e-12,(n,err)
  checks+=1
 for c in b['cases']:
  f=a.bundle.parent/c['npz'];assert h(f)==c['npz_sha256']
  with np.load(f,allow_pickle=False) as z:d=z['distances_by_ref'].astype(float);keep=z['keep'].astype(bool).reshape(1,1024);gt=z['gt448'].astype(bool)
  x=np.where(keep,d,0);scores=np.sort(x,axis=1)[:,-10:].sum(axis=1)/10;maps=[gaussian_filter(cv2.resize(v.reshape(32,32),(448,448),interpolation=cv2.INTER_LINEAR),sigma=4).astype(np.float32) for v in x]
  for k in (4,8):
   u=np.min(x[:k],axis=0);um=gaussian_filter(cv2.resize(u.reshape(32,32),(448,448)),4).astype(np.float32)
   for ref,v,m in [(j,x[j],maps[j]) for j in range(k)]+[(-1,u,um)]:
    r=ix[c['key'],k,ref]
    for name in ('image','class_name'):assert r[name]==str(c[name])
    assert int(r['label'])==c['label'] and int(r['seed'])==c['seed']
    vals=dict(score=np.sort(v)[-10:].sum()/10,map_peak=float(m.max()),positive_pixels=int((m>c[f'map_threshold{k}']).sum()),all_single_image_miss=bool(np.all(scores[:k]<=c[f'threshold{k}'])),all_single_gt_miss=bool(all(float(vv[gt].max())<=c[f'map_threshold{k}'] for vv in maps[:k])) if gt.any() else None,gt_peak=float(m[gt].max()) if gt.any() else None,gt_mean=float(m[gt].mean()) if gt.any() else None,gt_peak_background_percentile=float(np.count_nonzero(m[~gt]<m[gt].max())/np.count_nonzero(~gt)) if gt.any() else None)
    for n,value in vals.items():check(r,n,value)
 pools={}
 for r in rows:
  key=(r['class_name'],r['seed'],r['k'],r['reference']);pools.setdefault(key,[]).append(r)
 for pool in pools.values():
  nn=[r for r in pool if r['label']=='0']
  for r in pool:
   normals=[n for n in nn if n['key']!=r['key']];check(r,'normal_comparators',len(normals))
   for field,src,target in [('normal_image_cost_at_score','score','score'),('normal_map_cost_at_peak','map_peak','map_peak'),('normal_map_cost_at_gt_peak','map_peak','gt_peak')]:
    value=sum(float(n[src])>=float(r[target]) for n in normals)/len(normals) if r[target]!='' else None;check(r,field,value)
 for g in s['groups']:
  pool=[r for r in rows if r['class_name']==g['class_name'] and int(r['seed'])==g['seed'] and int(r['k'])==g['k'] and r['reference']=='-1']
  for label,name in [('0','normal'),('1','anomaly')]:
   rr=[r for r in pool if r['label']==label];assert len(rr)==g[name]['n'];assert sum(r['all_single_image_miss']=='True' for r in rr)==g[name]['all_single_image_miss']
  cases=g['anomaly']['cases'];assert {c['key'] for c in cases}=={r['key'] for r in pool if r['label']=='1' and r['all_single_image_miss']=='True'}
  for c in cases:
   rr=[r for r in rows if r['key']==c['key'] and int(r['k'])==g['k'] and int(r['reference'])>=0]
   for field,src in [('best_image_normal_cost','normal_image_cost_at_score'),('best_gt_normal_map_cost','normal_map_cost_at_gt_peak')]:assert c[field]==min(float(r[src]) for r in rr)
 result=dict(status='PASS',source_sha256=h(__file__),summary_sha256=h(a.results/'summary.json'),csv_sha256=s['csv_sha256'],arrays_hashed=710,rows_checked=len(rows),scalar_checks=checks,maxabs=maxerr,new_forwards=0,scope='Same-agent separate implementation: raw image scores/maps/GT summaries and all empirical normal costs; group membership and case costs. Native GT-support scalars not independently replayed. Not human validation.')
 with a.output.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
 print(json.dumps(result))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--bundle',type=Path,required=True);p.add_argument('--results',type=Path,required=True);p.add_argument('--output',type=Path,required=True);main(p.parse_args())
