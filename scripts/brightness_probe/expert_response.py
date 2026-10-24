"""Normal-only descriptive expert decomposition; no candidate fitting."""
import sys,statistics
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.ea_calibration.common import *
b=ROOT/'research/outputs/course_p3_brightness_probe_v1';ss=read(b/'scores01/scores.json');pp=read(CM/'parameters/primary.json');old={(r['configuration'],r['image']):r for r in gz(CM/'scores/primary.json.gz')};rows=[]
for cls in sorted({r['class_name'] for r in ss}):
 for seed in SEEDS:
  cid=f'ad_common448_k4_s{seed}';p=pp[cid][cls]
  for cond in ('dim_070','bright_130'):
   rr=[r for r in ss if r['class_name']==cls and r['seed']==seed and r['condition']==cond];vals={e:[(r['scores'][e+'_P']-old[cid,r['image']]['scores'][e+'_P'])/p['experts'][e]['alignment']['scale']/2 for r in rr] for e in ('AC','AD')}
   for i,r in enumerate(rr):assert abs(vals['AC'][i]+vals['AD'][i]-(r['scores']['E_mean']-old[cid,r['image']]['scores']['E_mean']))<1e-10
   rows.append(dict(class_name=cls,seed=seed,condition=cond,AC_mean_contribution=statistics.mean(vals['AC']),AD_mean_contribution=statistics.mean(vals['AD'])))
if (b/'expert_response.csv').exists():
 import csv
 prior=list(csv.DictReader((b/'expert_response.csv').open()))
 assert len(prior)==len(rows)
 for before,after in zip(prior,rows):
  for k,v in after.items():assert (abs(float(before[k])-v)<1e-12 if isinstance(v,float) else before[k]==str(v))
 print('1800 expert decomposition checks and existing table PASS')
else:table(b/'expert_response.csv',rows)
