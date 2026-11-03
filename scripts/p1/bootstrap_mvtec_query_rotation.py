"""Paired, stratified image bootstrap for sealed MVTec screen decisions."""
import argparse,json
from pathlib import Path
import numpy as np
from common import ROOT,save_json,sha256
p=argparse.ArgumentParser();p.add_argument('run',type=Path);args=p.parse_args();run=args.run.resolve()
rows=json.loads((run/'scores.json').read_text());selection=json.loads((ROOT/'research/outputs/mvtec_query_rotation_screen_v1/selection.json').read_text());labels={x['image']:bool(x['label']) for x in selection['samples']};classes=list(selection['classes']);seeds=(17,29,43);arms=('single','score_mean','aligned_mean');pred={}
for cls in classes:
 for seed in seeds:
  for arm in arms:
   g=[x for x in rows if x['class_name']==cls and x['seed']==seed and x['arm']==arm];cal=[x['score'] for x in g if x['role']=='calibration'];dev=[x for x in g if x['role']=='development_query']
   if len(cal)!=20 or len(dev)!=24:raise ValueError('GROUP_MISMATCH')
   for x in dev:pred[(cls,seed,arm,x['image'])]=x['score']>max(cal)
rng=np.random.default_rng(261027);N=10000;draws={(cls,y):rng.integers(0,12,size=(N,12)) for cls in classes for y in (False,True)};out={}
for arm in arms[1:]:
 out[arm]={}
 for y,label in ((False,'delta_fp_per_48'),(True,'delta_tp_per_48')):
  values=np.zeros(N);point=0
  for cls in classes:
   ids=sorted(x['image'] for x in selection['samples'] if x['class']==cls and x['role']=='development_query' and bool(x['label'])==y)
   if len(ids)!=12:raise ValueError('STRATUM_SIZE')
   d=np.array([sum(int(pred[(cls,s,arm,i)])-int(pred[(cls,s,'single',i)]) for s in seeds)/3 for i in ids]);point+=float(d.sum());values+=d[draws[(cls,y)]].sum(axis=1)
  out[arm][label]={'point':point,'percentile_95':np.quantile(values,[.025,.975]).tolist()}
result={'status':'POSTHOC_CONDITIONAL_BOOTSTRAP','seed':261027,'replicates':N,'intervals':out,'scores_sha256':sha256(run/'scores.json'),'script_sha256':sha256(__file__),
 'scope':'Resample images within class/label; keep all three reference seeds on each image and share draws across arms. Conditions on fixed thresholds, selected and historically exposed sample; does not include adaptive selection, calibration or acquisition-group uncertainty and is not independent confirmation or significance test.'}
save_json(run/'analysis/conditional_bootstrap.json',result);print(json.dumps(result,indent=2))
