import json,csv
import numpy as np
from pathlib import Path
p=Path(__file__).resolve().parent;wrn=json.loads((p/'results.json').read_text());assert wrn['status']=='COMPLETE_SELF_CHECK_REQUIRED';rows=[]
for k in (1,2,4,8):
 d=json.loads((p.parent/'hifusion_query_reference_factorial_20261118'/f'k{k}_results.json').read_text());w=wrn['shots'][str(k)];drows=d['records'];names=sorted(w['class_effects']);assert wrn['manifest_sha256']==d['manifest_sha256']
 for method in ('DINOv2','WideResNet'):
  if method=='WideResNet':arms={a:w['summary'][a]['pixel_ap']['mean'] for a in ('q00','q01','q10','q11')};fx=w['paired_effects'];effects={a:(fx[a]['mean'],fx[a]['class_bootstrap_95']) for a in ('q0_reference','q1_reference','interaction')}
  else:
   pairs={'q00':'q0r0','q01':'q0r1','q10':'q1r0','q11':'q1r1'};arms={a:d['summary'][b]['pixel_ap']['mean'] for a,b in pairs.items()};fx=d['paired_pixel_ap_effects'];rng=np.random.default_rng(20261118);idx=rng.integers(0,12,(10000,12));effects={}
   for a,left,right in [('q0_reference','q0r1','q0r0'),('q1_reference','q1r1','q1r0')]:
    arr=np.array([d['per_class_pixel_ap'][c]['arm_means'][left]-d['per_class_pixel_ap'][c]['arm_means'][right] for c in names]);effects[a]=(float(arr.mean()),np.quantile(arr[idx].mean(1),[.025,.975]).tolist())
   effects['interaction']=(fx['interaction']['mean'],fx['interaction']['class_bootstrap_percentile_95'])
  row={'k':k,'method':method,**arms}
  for name,(mean,ci) in effects.items():row[name]=mean;row[name+'_lower']=ci[0];row[name+'_upper']=ci[1]
  rows.append(row)
with (p/'comparison.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
