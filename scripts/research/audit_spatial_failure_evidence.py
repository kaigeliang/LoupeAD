"""GT diagnostic of frozen template maps across categories. PROTOCOL MANIFEST PROJECT OUT.
No fitting or detector change; repeated normal regions are not independent images.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import json,sys,time,hashlib
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
pp,mp,root,out=map(Path,sys.argv[1:]);sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();read=lambda f:json.loads(f.read_text());p=read(pp);assert sha(mp)==p['manifest_sha256'];m={r['image']:r for r in read(mp)['samples']};cv2.setNumThreads(4);start=time.monotonic();cache={};maps={};pred={};parity={};rows=[]
def rgb(name):
 if name not in cache:
  f=root/'data/visa12/raw'/name;assert sha(f)==m[name]['image_audit']['sha256'];cache[name]=np.asarray(Image.open(f).convert('RGB').resize((448,448),Image.Resampling.BILINEAR)).astype(np.float32)/255
 return cache[name]
def warp(r):
 assert r['extra']['ecc_failure'] is None
 return np.vstack([np.asarray(r['extra']['warp'],np.float64),[0,0,1]])
for cat,h in p['detail_sha256'].items():
 f=root/'runs/course_p1p2_visa12_v1/metrics/template_common448'/(cat+'.json');assert sha(f)==h
 for r in read(f)['predictions']:
  if r['label'] and r['image'] not in p['anomalies']:continue
  assert time.monotonic()-start<120
  name=r['image'];pred[name]=r;q=rgb(name);ref=rgb(r['extra']['reference']);aligned=cv2.warpAffine(ref,warp(r)[:2].astype(np.float32),(448,448),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REFLECT_101)
  a=gaussian_filter(np.abs(q-aligned).mean(2),sigma=4);n=int(a.size*.01);score=float(np.partition(a.ravel(),a.size-n)[-n:].mean());parity[name]=abs(score-r['score']);assert parity[name]<1e-6;maps[name]=a
for name in p['anomalies']:
 assert time.monotonic()-start<120
 r=pred[name];f=root/'data/visa12/raw'/r['mask'];assert sha(f)==m[name]['mask_audit']['sha256'];gt=np.asarray(Image.open(f).convert('L').resize((448,448),Image.Resampling.NEAREST))>0
 a=maps[name];peak=float(a[gt].max());shifted=float(a[np.roll(gt,(224,224),(0,1))].max());pairs=[]
 for n in pred.values():
  if n['label'] or n['extra']['reference']!=r['extra']['reference']:continue
  trans=np.linalg.inv(warp(n))@warp(r);roi=cv2.warpAffine(gt.astype('uint8'),trans[:2],(448,448),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>0;ratio=float(roi.sum()/gt.sum());b=maps[n['image']]
  pairs.append(dict(image=n['image'],area_ratio=ratio,peak=float(b[roi].max()) if roi.any() else None,shifted_peak=float(b[np.roll(roi,(224,224),(0,1))].max()) if roi.any() else None,global_max=float(b.max()),whole_score=n['score']))
 complete=len(pairs)>=10 and all(v['area_ratio']>=.95 for v in pairs)
 row=dict(image=name,category=m[name]['class_name'],reference=r['extra']['reference'],gt_pixels=int(gt.sum()),peak=peak,shifted_peak=shifted,global_max=float(a.max()),whole_score=r['score'],complete=complete,matched_normals=pairs)
 if complete:row['costs']={key:sum(v[nk]>=row[rk] for v in pairs)/len(pairs) for key,nk,rk in [('local','peak','peak'),('shifted','shifted_peak','shifted_peak'),('global_max','global_max','global_max'),('whole_score','whole_score','whole_score')]}
 rows.append(row)
valid=[r for r in rows if r['complete']];summary={k:sum(r['costs'][k]<=.1 for r in valid) for k in ['local','shifted','global_max','whole_score']};hard=[r for r in valid if r['image'] in p['hard_cases']];hard_pass=sum(r['costs']['local']<=.1 for r in hard)
result=dict(status='BENT_TEMPLATE_SPATIAL_DIAGNOSIS_NOT_METHOD_GO',protocol_sha256=sha(pp),script_sha256=sha(Path(__file__)),rows=rows,summary=summary,complete=len(valid),hard_complete=len(hard),hard_local_cost_le10pct=hard_pass,gate_pass=len(valid)==48 and summary['local']>24 and hard_pass>=4 and summary['local']-summary['shifted']>=10,parity_errors=parity,rgb_sources=len(cache),maps=len(maps),elapsed_seconds=time.monotonic()-start,limits=p['limits'])
out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ['rows','limits','parity_errors']},indent=2));print('max parity',max(parity.values()))
