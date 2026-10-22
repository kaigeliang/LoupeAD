"""Independent image-only replay after score sealing, prior to full pixel completion."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from research.course.common import read,save,sha,MANIFEST
from research.course.p3_af import SEEDS,CONDITIONS
from research.course.p3_rhpm_v1 import ARMS
from research.course.p3_readout import weighted_metrics
from scripts.course.run_p3_rhpm import OUT,gzread

def main():
 receipt=read(OUT/'score_receipt.json');assert receipt['status']=='SCORES_FROZEN_BEFORE_LABEL_EVALUATION'
 assert sha(OUT/'scores.json.gz')==receipt['scores_sha256']
 rows=gzread(OUT/'scores.json.gz');tau=read(OUT/'thresholds.json');m=read(MANIFEST);labels={s['image']:s['label'] for s in m['samples'] if s['role']=='test'};result=[]
 for cls in m['classes']:
  for seed in SEEDS:
   for c in CONDITIONS:
    rr=[r for r in rows if r['class_name']==cls and r['seed']==seed and r['condition']==c and r['role']=='test'];y=np.array([labels[r['image']] for r in rr],bool)
    for a in ARMS:
     v=np.array([r['scores'][a] for r in rr]);t=tau[cls][str(seed)][a];metric=weighted_metrics(y,v,t,np.ones((1,len(y))))[0];p=v>t
     result.append(dict(class_name=cls,seed=seed,condition=c,arm=a,**dict(zip(['image_auroc','image_ap','fpr','recall'],map(float,metric))),FP=int((p&~y).sum()),FN=int((~p&y).sum())))
 summary={}
 for c in CONDITIONS:
  summary[c]={}
  for a in ARMS:
   rr=[r for r in result if r['condition']==c and r['arm']==a];summary[c][a]={k:float(np.mean([r[k] for r in rr])) for k in ['image_auroc','image_ap','fpr','recall']};summary[c][a].update(FP=sum(r['FP'] for r in rr),FN=sum(r['FN'] for r in rr))
 save(OUT/'image_replay.json',dict(status='IMAGE_ONLY_NOT_FULL_ACCEPTANCE',rows=result,summary=summary))
 if (OUT/'evaluation_receipt.json').exists():
  import csv
  with (OUT/'per_class.csv').open() as f: official=list(csv.DictReader(f))
  index={(r['class_name'],int(r['seed']),r['condition'],r['arm']):r for r in official}
  assert len(index)==len(result)==648
  largest=0.
  for r in result:
   other=index[r['class_name'],r['seed'],r['condition'],r['arm']]
   for k in ['image_auroc','image_ap','fpr','recall','FP','FN']:
    largest=max(largest,abs(float(r[k])-float(other[k])))
  assert largest<1e-12,largest
  save(OUT/'image_replay_verification.json',dict(status='PASS',rows=648,metrics_per_row=6,max_abs=largest,source_sha256=sha(Path(__file__)),official_sha256=sha(OUT/'per_class.csv')))
 print(__import__('json').dumps(summary,indent=2))
if __name__=='__main__':main()
