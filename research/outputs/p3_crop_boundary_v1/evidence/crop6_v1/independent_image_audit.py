"""Independent image audit using sklearn, only after the complete root score seal.
Does not import frozen evaluator/scorer or decode masks; does not use a GPU.
"""
from pathlib import Path
import csv,gzip,hashlib,json,sys,time
import numpy as np
import sklearn
from sklearn.metrics import roc_auc_score,average_precision_score
ROOT=Path(__file__).resolve().parent
INPUT_SHA='9b57b16d5e89b562e914517c2941dced55ca84adaf2a7248d93e7f51fbd80fb6'
ARMS=('AD_P','W_same_readout','HiCrop','LoCrop','HiFusion','LoFusion')
CONDITIONS=('clean','dim_070','bright_130','shift_12_m8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
p=ROOT/'independent_image_audit_inputs.json.gz';assert sha(p)==INPUT_SHA
with gzip.open(p,'rt') as f:data=json.load(f)
assert data['status']=='SEALED_INPUTS_VERIFIED_FOR_INDEPENDENT_IMAGE_AUDIT'
assert len(data['groups'])==72
rows=[]
for group in data['groups']:
 y=np.asarray(group['labels'],dtype=bool);assert y.any() and (~y).any()
 assert set(group['scores'])==set(ARMS)
 for arm in ARMS:
  s=np.asarray(group['scores'][arm],dtype=np.float64);tau=group['thresholds'][arm];pred=s>tau
  tp,fp=int(pred[y].sum()),int(pred[~y].sum())
  rows.append(dict(class_name=group['class_name'],seed=group['seed'],condition=group['condition'],arm=arm,
                   recall=tp/int(y.sum()),fpr=fp/int((~y).sum()),auroc=float(roc_auc_score(y,s)),ap=float(average_precision_score(y,s)),
                   TP=tp,FN=int(y.sum())-tp,FP=fp,TN=int((~y).sum())-fp,threshold=tau))
assert len(rows)==432
out=ROOT/'independent_image_metrics.csv';assert not out.exists()
with out.open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
metrics=('recall','fpr','auroc','ap')
def macro(selected):return {a:{k:float(np.mean([r[k] for r in selected if r['arm']==a])) for k in metrics} for a in ARMS}
summary=dict(status='INDEPENDENT_IMAGE_METRICS_COMPUTED_AWAITING_FROZEN_EVALUATOR_COMPARISON',
             source_sha256=sha(Path(__file__)),input_sha256=sha(p),root_receipt_sha256=data['root_receipt_sha256'],
             sklearn_version=sklearn.__version__,numpy_version=np.__version__,python=sys.version,metric_rows=len(rows),
             root_artifacts_verified=data['root_artifacts_verified'],group_receipts_verified=data['group_receipts_verified'],
             score_index_parameter_files_verified=data['score_index_parameter_files_verified'],resume_plans=data['resume_plans'],
             raw_maps_rehashed_by_this_audit=False,all4_macro=macro(rows),
             macro_by_condition={c:macro([r for r in rows if r['condition']==c]) for c in CONDITIONS},
             independent_metrics_sha256=sha(out),created_unix=time.time(),new_GPU=False,masks_decoded=False)
save(ROOT/'independent_image_precomparison.json',summary)
print(json.dumps({k:summary[k] for k in ('status','metric_rows','root_artifacts_verified','new_GPU','masks_decoded')},indent=2))
