"""Independent arithmetic, transitions and top-k convexity check on sealed scores."""
import argparse,collections,json
from pathlib import Path
import numpy as np
from common import ROOT,save_json,sha256
from audit_depth_screen import auc_binary,ap_binary

p=argparse.ArgumentParser();p.add_argument('run',type=Path);args=p.parse_args();run=args.run.resolve()
selection=json.loads((ROOT/'research/outputs/mvtec_query_rotation_screen_v1/selection.json').read_text());labels={x['image']:bool(x['label']) for x in selection['samples']}
rows=json.loads((run/'scores.json').read_text());metrics=json.loads((run/'analysis/metrics.json').read_text());summary=json.loads((run/'analysis/summary.json').read_text())
if len(rows)!=1584 or len(metrics)!=36:raise ValueError('COUNT_MISMATCH')
def key(r):return r['class_name'],r['seed'],r['role'],r['image']
a={key(r):r['score'] for r in rows if r['arm']=='aligned_mean'};b={key(r):r['score'] for r in rows if r['arm']=='score_mean'}
if len(a)!=528 or a.keys()!=b.keys() or any(a[k]>b[k]+1e-6 for k in a):raise ValueError('TOPK_CONVEXITY_FAIL')
errs=[];decisions={}
for m in metrics:
 g=[r for r in rows if r['class_name']==m['class'] and r['seed']==m['seed'] and r['arm']==m['arm']]
 cal=sorted(r['score'] for r in g if r['role']=='calibration');dev=[r for r in g if r['role']=='development_query']
 if len(cal)!=20 or len(dev)!=24:raise ValueError('GROUP_MISMATCH')
 y=np.array([labels[r['image']] for r in dev]);s=np.array([r['score'] for r in dev]);pred=s>cal[-1]
 errs.extend([abs(auc_binary(y,s)-m['auroc']),abs(ap_binary(y,s)-m['ap']),abs(cal[-1]-m['threshold']),abs(int(pred[~y].sum())-m['fp']),abs(int((~pred[y]).sum())-m['fn'])])
 decisions[(m['class'],m['seed'],m['arm'])]={r['image']:bool(v) for r,v in zip(dev,pred)}
for cls in selection['classes']:
 group=[x for x in metrics if x['class']==cls];avg=lambda arm,k:sum(x[k] for x in group if x['arm']==arm)/3
 for k,v in summary['class_deltas'][cls].items():errs.append(abs(avg('score_mean',k)-avg('single',k)-v))
 counts=collections.Counter()
 for seed in (17,29,43):
  old=decisions[(cls,seed,'single')];new=decisions[(cls,seed,'score_mean')]
  for i in old:
   y=labels[i];counts.update({'rescued_fn':int(y and not old[i] and new[i]),'lost_tp':int(y and old[i] and not new[i]),
     'new_fp':int(not y and not old[i] and new[i]),'removed_fp':int(not y and old[i] and not new[i])})
 for k,v in summary['paired_transitions_per_class'][cls].items():errs.append(abs(counts[k]/3-v))
for arm in ('single','score_mean','aligned_mean'):
 for field in ('fp','fn'):errs.append(abs(sum(x[field] for x in metrics if x['arm']==arm)/3-summary['mean_'+field+'_per_48'][arm]))
 errs.append(abs(np.mean([x['auroc'] for x in metrics if x['arm']==arm])-summary['macro_auroc'][arm]))
f=summary['mean_fp_per_48'];n=summary['mean_fn_per_48'];u=summary['macro_auroc'];d=summary['class_deltas']
good=(n['score_mean']<=n['single']-4/3 and f['score_mean']<=f['single']+1 and u['score_mean']>=u['single'] and max(x['fn'] for x in d.values())<=3 and sum(x['fn']<0 for x in d.values())>=2)
if summary['status']!=('SCREEN_QUALIFIED_FOR_FURTHER_STUDY' if good else 'SCREEN_CRITERIA_NOT_MET') or max(errs)>1e-12:raise ValueError('ARITHMETIC_OR_GATE_MISMATCH')
result={'status':'PASS','metric_groups':len(metrics),'topk_convexity_groups':len(a),'max_abs_error':max(errs),'auditor_sha256':sha256(__file__),
        'arithmetic_functions_sha256':sha256(Path(__file__).with_name('audit_depth_screen.py')),
        'scope':'Independent arithmetic on saved scores; no independent re-encoding, mask or localization assessment, no confirmation eligibility.'}
save_json(run/'analysis/independent_audit.json',result);print(json.dumps(result,indent=2))
