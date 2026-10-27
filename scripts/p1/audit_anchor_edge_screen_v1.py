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
save_json(run/'analysis/independent_audit.json',{'status':'PASS_ARITHMETIC_AND_SAVED_MAP_RELATION','score_rows':len(rows),'metric_groups':len(metrics),'anomaly_map_groups':len(patch),'max_metric_error':error,'max_grid_ap_error':patcherr,'max_saved_map_formula_error':maperr,'summary_sha256':sha256(run/'analysis/summary.json'),'limitations':'Recomputed metrics and saved map algebra only; did not independently reconstruct nearest anchors, query/reference edge features, shuffled maps, PCA masks, ground truth occupancy or encoder outputs.'});print('AUDIT_PASS',len(metrics),'metrics',len(patch),'maps','max_map_error',maperr)
