import json,hashlib
from pathlib import Path
import numpy as np,cv2
from scipy.ndimage import gaussian_filter
root=Path('/data/disk1/home/kgliang033/runs/reference_full_cohort_v1_20261030/reconstructed');bundle=root/'case_bundle.json';b=json.loads(bundle.read_text());images={'candle/Data/Images/Anomaly/'+x+'.JPG' for x in ['000','031','037','039','062']};targets=[c for c in b['cases'] if c['image'] in images];rows=[];hashes={}
def maps(c):
 p=root/c['npz'];h=hashlib.sha256(p.read_bytes()).hexdigest();assert h==c['npz_sha256'];hashes[c['key']]=h
 with np.load(p) as z:x=np.where(z['keep'].reshape(1,1024).astype(bool),z['distances_by_ref'].astype(float),0);gt=z['gt448'].astype(bool)
 return np.stack([gaussian_filter(cv2.resize(v.reshape(32,32),(448,448),interpolation=cv2.INTER_LINEAR),4).astype(np.float32) for v in x]),gt
for seed in sorted({c['seed'] for c in targets}):
 ts=[c for c in targets if c['seed']==seed];ns=[c for c in b['cases'] if c['seed']==seed and c['class_name']=='candle' and not c['label']];tm=[maps(c) for c in ts];counts=[np.zeros(8,int) for c in ts];whole=[np.zeros(8,int) for c in ts]
 for c in ns:
  nm,_=maps(c)
  for i,t in enumerate(ts):
   assert c['references']==t['references'];a,gt=tm[i];peak=a[:,gt].max(axis=1);counts[i]+=nm[:,gt].max(axis=1)>=peak;whole[i]+=nm.reshape(8,-1).max(axis=1)>=peak
 for i,c in enumerate(ts):
  rows.append(dict(image=c['image'],seed=seed,normal_n=len(ns),gt_pixels=int(tm[i][1].sum()),matched_cost=(counts[i]/len(ns)).tolist(),whole_cost=(whole[i]/len(ns)).tolist()))
Path('/tmp/cv_matched_area_result.json').write_text(json.dumps(dict(bundle_sha256=hashlib.sha256(bundle.read_bytes()).hexdigest(),arrays_hashed=len(hashes),rows=rows),indent=2));print(rows)
