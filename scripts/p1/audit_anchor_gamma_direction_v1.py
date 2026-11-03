"""Independent saved-map arithmetic, metrics and preregistered gates."""
import argparse,collections,hashlib,json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from common import OUT,sha256,save_json
A=('identity_1nn','anchor_direction','shifted_direction','global_direction','scatter_pca');ALL=A+('full8_1nn','tta_four')
p=argparse.ArgumentParser();p.add_argument('run',type=Path);run=p.parse_args().run;labels={r['image']:r['label']=='anomaly' for r in json.loads((OUT/'selection_manifest.json').read_text())['samples']};rows=json.loads((run/'scores.json').read_text());metrics=json.loads((run/'analysis/metrics.json').read_text());patch=json.loads((run/'analysis/patch_metrics.json').read_text());summary=json.loads((run/'analysis/summary.json').read_text());groups=collections.defaultdict(list)
for r in rows:groups[r['class_name'],r['seed'],r['arm']].append(r)
error=0.
for v in metrics:
 rs=groups[v['class'],v['seed'],v['arm']];cal=[x['score'] for x in rs if x['role']=='calibration'];dev=[x for x in rs if x['role']=='development_query'];assert len(cal)==32 and len(dev)==24;t=max(cal);y=np.array([int(labels[x['image']]) for x in dev]);s=np.array([x['score'] for x in dev]);assert v['fp']==int(((y==0)&(s>t)).sum()) and v['fn']==int(((y==1)&(s<=t)).sum());error=max(error,abs(v['threshold']-t),abs(v['auroc']-float(roc_auc_score(y,s))))
maperr=0.;aperr=0.
for rec in patch:
 token=hashlib.sha256(rec['image'].encode()).hexdigest()[:16];gt=np.load(run/f'gt_{token}.npz')['occupancy'].ravel()>0;m=np.load(run/rec['class']/f"seed{rec['seed']}"/'k4'/f'{token}.npz');d=m['forward_raw'];keep=m['keep_mask'];expected={'identity_1nn':d}
 for arm,name in [('anchor_direction','local_projection'),('shifted_direction','shifted_projection'),('global_direction','global_projection'),('scatter_pca','scatter_projection')]:expected[arm]=np.maximum(d-.25*m[name]**2,0.)
 for arm in A:
  maperr=max(maperr,float(np.max(np.abs(np.where(keep,expected[arm],0)-m[arm]))));aperr=max(aperr,abs(rec[arm]-float(average_precision_score(gt,m[arm]))))
assert len(metrics)==84 and len(patch)==144 and len(rows)==4704 and error<1e-10 and aperr<1e-10 and maperr<2e-6
M={a:{'fp':sum(x['fp'] for x in metrics if x['arm']==a)/3,'fn':sum(x['fn'] for x in metrics if x['arm']==a)/3,'auc':float(np.mean([x['auroc'] for x in metrics if x['arm']==a]))} for a in ALL};Q={a:float(np.mean([x[a] for x in patch])) for a in A};c=M['anchor_direction'];b=M['identity_1nn'];s=M['shifted_direction'];g=M['global_direction'];pc=M['scatter_pca'];f=M['full8_1nn'];t=M['tta_four'];classes={x['class'] for x in metrics};n=sum(sum(x['fn'] for x in metrics if x['class']==cl and x['arm']=='anchor_direction')<sum(x['fn'] for x in metrics if x['class']==cl and x['arm']=='identity_1nn') for cl in classes)
gates={'fn_vs_identity':c['fn']<=b['fn']-1,'fp_vs_identity':c['fp']<=b['fp']+1,'fn_vs_shifted':c['fn']<=s['fn']-1,'fp_vs_shifted':c['fp']<=s['fp']+.5,'fn_vs_global':c['fn']<=g['fn']+1,'fp_vs_global':c['fp']<=g['fp']+1,'fn_vs_scatter':c['fn']<=pc['fn']+1,'fp_vs_scatter':c['fp']<=pc['fp']+1,'grid_ap_vs_scatter':Q['anchor_direction']>=Q['scatter_pca'],'fn_vs_full8':c['fn']<=f['fn']+1,'fp_vs_full8':c['fp']<=f['fp']+1,'fn_vs_tta':c['fn']<=t['fn']+1,'fp_vs_tta':c['fp']<=t['fp']+1,'auroc_vs_identity':c['auc']>=b['auc'],'grid_ap_vs_identity':Q['anchor_direction']>=Q['identity_1nn'],'grid_ap_vs_shifted':Q['anchor_direction']>=Q['shifted_direction'],'two_classes_fn_improve':n>=2}
assert gates==summary['gates'] and summary['status']==('SCREEN_QUALIFIED_FOR_FURTHER_STUDY' if all(gates.values()) else 'SCREEN_CRITERIA_NOT_MET')
save_json(run/'analysis/independent_audit.json',{'status':'PASS','score_rows':len(rows),'metric_groups':len(metrics),'anomaly_map_groups':len(patch),'gate_checks':len(gates),'max_metric_error':error,'max_grid_ap_error':aperr,'max_saved_map_formula_error':maperr,'summary_sha256':sha256(run/'analysis/summary.json'),'limitations':'Recomputed saved map algebra and metrics; did not independently reconstruct gamma directions, eigenvectors, PCA foreground, retrieval, GT occupancy or encoder outputs.'});print('AUDIT_PASS',len(metrics),'metrics',len(patch),'maps',len(gates),'gates')
