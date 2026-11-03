"""Independent post-seal arithmetic audit; no feature/model reconstruction."""
import argparse,collections,hashlib,json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from common import ROOT,OUT,sha256,save_json
ARMS=('global_1nn','neighbor_mean','anchor_relation','shuffled_relation','relation_only')
p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();run=a.run;selection=json.loads((OUT/'selection_manifest.json').read_text());labels={x['image']:x['label']=='anomaly' for x in selection['samples']};rows=json.loads((run/'scores.json').read_text());old=json.loads((ROOT/'research/outputs/query_rotation_screen_v1/attempt01/scores.json').read_text());rows += [{**r,'arm':'tta_four'} for r in old if r['arm']=='score_mean'];metrics=json.loads((run/'analysis/metrics.json').read_text());patch=json.loads((run/'analysis/patch_metrics.json').read_text());summary=json.loads((run/'analysis/summary.json').read_text());groups=collections.defaultdict(list)
for x in rows:groups[x['class_name'],x['seed'],x['arm']].append(x)
error=0.
for v in metrics:
 rs=groups[v['class'],v['seed'],v['arm']];cal=[x['score'] for x in rs if x['role']=='calibration'];dev=[x for x in rs if x['role']=='development_query'];assert len(cal)==32 and len(dev)==24;t=max(cal);y=np.array([int(labels[x['image']]) for x in dev]);s=np.array([x['score'] for x in dev]);assert v['fp']==int(((y==0)&(s>t)).sum()) and v['fn']==int(((y==1)&(s<=t)).sum());error=max(error,abs(v['threshold']-t),abs(v['auroc']-float(roc_auc_score(y,s))))
maperr=0.;patcherr=0.
for rec in patch:
 token=hashlib.sha256(rec['image'].encode()).hexdigest()[:16];gt=np.load(run/f'gt_{token}.npz')['occupancy'].ravel()>0;maps=np.load(run/rec['class']/f"seed{rec['seed']}"/'k4'/f'{token}.npz');maperr=max(maperr,float(np.max(np.abs(maps['anchor_relation']-(maps['global_1nn']+.25*maps['relation_only'])))))
 for arm in ARMS:patcherr=max(patcherr,abs(rec[arm]-float(average_precision_score(gt,maps[arm]))))
assert len(metrics)==72 and len(patch)==144 and len(rows)==4032 and error<1e-10 and patcherr<1e-10 and maperr<2e-6
M={arm:{'fp':sum(x['fp'] for x in metrics if x['arm']==arm)/3,'fn':sum(x['fn'] for x in metrics if x['arm']==arm)/3,'auc':float(np.mean([x['auroc'] for x in metrics if x['arm']==arm]))} for arm in ARMS+('tta_four',)}
A={arm:float(np.mean([x[arm] for x in patch])) for arm in ARMS};c=M['anchor_relation'];g=M['global_1nn'];sh=M['shuffled_relation'];nb=M['neighbor_mean'];tt=M['tta_four'];classes={x['class'] for x in metrics};improve=sum(sum(v['fn'] for v in metrics if v['class']==cl and v['arm']=='anchor_relation')<sum(v['fn'] for v in metrics if v['class']==cl and v['arm']=='global_1nn') for cl in classes)
gates={'fn_gain_vs_global':c['fn']<=g['fn']-1,'fp_vs_global':c['fp']<=g['fp']+1,'fn_gain_vs_shuffle':c['fn']<=sh['fn']-1,'fp_vs_shuffle':c['fp']<=sh['fp']+.5,'fn_vs_neighbor':c['fn']<=nb['fn']+1,'fp_vs_neighbor':c['fp']<=nb['fp']+1,'fn_vs_tta':c['fn']<=tt['fn']+1,'fp_vs_tta':c['fp']<=tt['fp']+1,'auroc_vs_global':c['auc']>=g['auc'],'grid_ap_vs_global':A['anchor_relation']>=A['global_1nn'],'grid_ap_vs_shuffle':A['anchor_relation']>=A['shuffled_relation'],'two_classes_fn_improve':improve>=2}
assert gates==summary['gates'] and summary['status']==('SCREEN_QUALIFIED_FOR_FURTHER_STUDY' if all(gates.values()) else 'SCREEN_CRITERIA_NOT_MET')
save_json(run/'analysis/independent_audit.json',{'status':'PASS_ARITHMETIC_AND_SAVED_MAP_RELATION','score_rows':len(rows),'metric_groups':len(metrics),'gate_checks':len(gates),'anomaly_map_groups':len(patch),'max_metric_error':error,'max_grid_ap_error':patcherr,'max_saved_map_formula_error':maperr,'summary_sha256':sha256(run/'analysis/summary.json'),'limitations':'Recomputed metrics and saved map algebra only; did not independently reconstruct nearest anchors, query/reference edge features, shuffled maps, PCA masks, ground truth occupancy or encoder outputs.'});print('AUDIT_PASS',len(metrics),'metrics',len(patch),'maps','max_map_error',maperr)
