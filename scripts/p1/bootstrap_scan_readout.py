"""Post-hoc paired stratified image bootstrap of frozen scan readout decisions."""
import argparse,json
from pathlib import Path
import numpy as np
from common import ROOT,OUT,save_json,sha256
p=argparse.ArgumentParser();p.add_argument('run',type=Path);args=p.parse_args();run=args.run.resolve()
scores=json.loads((run/'analysis/scores.json').read_text());selection=json.loads((OUT/'selection_manifest.json').read_text());labels={x['image']:x['label']=='anomaly' for x in selection['samples'] if x['role']=='development_query'}
classes=['pcb1','macaroni1','capsules','cashew'];seeds=[17,29,43];arms=['top1','max','scan','permuted_scan','rotation_score_mean'];pred={}
for c in classes:
 for seed in seeds:
  for arm in arms:
   rows=[r for r in scores if r['class']==c and r['seed']==seed and r['arm']==arm];cal=[r['score'] for r in rows if r['role']=='calibration'];dev=[r for r in rows if r['role']=='development_query']
   if len(cal)!=32 or len(dev)!=24:raise ValueError('GROUP_SIZE_MISMATCH')
   tau=max(cal)
   for r in dev:pred[(c,seed,arm,r['image'])]=bool(r['score']>tau)
rng=np.random.default_rng(2601028);rep=10000;draws={(c,y):rng.integers(0,12,size=(rep,12)) for c in classes for y in (False,True)}
intervals={}
for arm in arms[1:]:
 result={}
 for y,name in ((False,'delta_fp_per_48'),(True,'delta_tp_per_48')):
  values=np.zeros(rep);point=0.
  for c in classes:
   images=sorted({r['image'] for r in scores if r['class']==c and r['role']=='development_query' and labels[r['image']]==y})
   if len(images)!=12:raise ValueError('STRATUM_SIZE_MISMATCH')
   diff=np.array([sum(int(pred[(c,s,arm,i)])-int(pred[(c,s,'top1',i)]) for s in seeds)/3 for i in images])
   point+=float(diff.sum());values+=diff[draws[(c,y)]].sum(axis=1)
  result[name]={'point':point,'percentile_95':np.quantile(values,[.025,.975]).tolist()}
 intervals[arm]=result
out={'status':'POSTHOC_CONDITIONAL_BOOTSTRAP','replicates':rep,'seed':2601028,'intervals':intervals,
     'score_sha256':sha256(run/'analysis/scores.json'),'selection_sha256':sha256(OUT/'selection_manifest.json'),'auditor_sha256':sha256(__file__),
     'scope':'Class/label-stratified resampling of images keeps all three reference seeds together and shares draws across arms; fixed fitted scale statistics, thresholds, cases and adaptive selection. Not independent confirmation, a p-value, or uncertainty from fit/calibration/collection or search.'}
save_json(run/'analysis/conditional_bootstrap.json',out);print(json.dumps(out,indent=2))
