"""Independent score arithmetic, baseline mask and GT occupancy parity audit."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from common import ROOT,OUT,save_json,sha256
from audit_depth_screen import ap_binary,auc_binary

p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--previous-run',type=Path,required=True);args=p.parse_args();run=args.run.resolve();previous=args.previous_run.resolve()
selection=json.loads((OUT/'selection_manifest.json').read_text());labels={x['image']:x['label']=='anomaly' for x in selection['samples']}
rows=json.loads((run/'scores.json').read_text());metrics=json.loads((run/'analysis/metrics.json').read_text());patches=json.loads((run/'analysis/patch_metrics.json').read_text());summary=json.loads((run/'analysis/summary.json').read_text())
if len(rows)!=2016 or len(metrics)!=36 or len(patches)!=144:raise ValueError('COUNT_MISMATCH')
errors=[];mask_disagreements=0;gt_disagreements=0
for m in metrics:
 g=[x for x in rows if x['class_name']==m['class'] and x['seed']==m['seed'] and x['arm']==m['arm']]
 cal=sorted(x['score'] for x in g if x['role']=='calibration');dev=[x for x in g if x['role']=='development_query']
 if len(cal)!=32 or len(dev)!=24:raise ValueError('GROUP_MISMATCH')
 y=np.array([labels[x['image']] for x in dev]);s=np.array([x['score'] for x in dev]);pred=s>cal[-1]
 errors.extend([abs(auc_binary(y,s)-m['auroc']),abs(ap_binary(y,s)-m['ap']),abs(float(pred[~y].mean())-m['fpr']),abs(float((~pred[y]).mean())-m['fnr']),abs(cal[-1]-m['threshold'])])
for item in patches:
 token=hashlib.sha256(item['image'].encode()).hexdigest()[:16];cls=item['class'];seed=item['seed']
 gt=np.load(run/f'gt_{token}.npz')['occupancy'].ravel()>0;old_gt=np.load(previous/f'gt_{token}.npz')['occupancy'].ravel()>0
 if len(gt)!=len(old_gt):raise ValueError('GT_SHAPE_MISMATCH')
 gt_disagreements+=int(np.sum(gt!=old_gt))
 new=np.load(run/cls/f'seed{seed}'/'k4'/f'{token}.npz');old=np.load(previous/cls/f'seed{seed}'/'k4'/f'{token}.npz')
 old_base=old['global_1nn'];shared=new['shared_mask'].ravel().astype(bool)
 if len(old_base)!=len(shared):raise ValueError('MASK_SHAPE_MISMATCH')
 # 0 is the original output for masked cells; exact zero on an unmasked 1NN cell is conservatively a mismatch.
 mask_disagreements+=int(np.sum((old_base!=0)!=shared))
 errors.append(abs(ap_binary(gt,old_base)-item['global_1nn_ap']))
 for arm in ('register_shared_mask','register_native_mask'):errors.append(abs(ap_binary(gt,new[arm])-item[arm+'_ap']))
if mask_disagreements or gt_disagreements:raise ValueError(f'BASELINE_MASK_OR_GT_MISMATCH:{mask_disagreements}:{gt_disagreements}')
for cls,actual in summary['class_deltas'].items():
 m=[x for x in metrics if x['class']==cls];v=[x for x in patches if x['class']==cls]
 avg=lambda arm,k:sum(x[k] for x in m if x['arm']==arm)/3
 computed={'auroc_shared_minus_base':avg('register_shared_mask','auroc')-avg('global_1nn','auroc'),
 'ap_shared_minus_base':avg('register_shared_mask','ap')-avg('global_1nn','ap'),
 'fpr_shared_minus_base':avg('register_shared_mask','fpr')-avg('global_1nn','fpr'),
 'fnr_shared_minus_base':avg('register_shared_mask','fnr')-avg('global_1nn','fnr'),
 'grid_ap_shared_minus_base':sum(x['register_shared_mask_ap']-x['global_1nn_ap'] for x in v)/36,
 'auroc_native_minus_shared':avg('register_native_mask','auroc')-avg('register_shared_mask','auroc'),
 'grid_ap_native_minus_shared':sum(x['register_native_mask_ap']-x['register_shared_mask_ap'] for x in v)/36}
 errors.extend(abs(value-actual[k]) for k,value in computed.items())
v=list(summary['class_deltas'].values());dfp=sum(x['fpr_shared_minus_base']*12 for x in v);dfn=sum(x['fnr_shared_minus_base']*12 for x in v)
errors += [abs(dfp-summary['mean_delta_fp_per_48']),abs(dfn-summary['mean_delta_fn_per_48'])]
qualifies=(sum(x['auroc_shared_minus_base']>=.02 for x in v)>=3 and min(x['auroc_shared_minus_base'] for x in v)>=-.02 and sum(x['grid_ap_shared_minus_base'] for x in v)/4>=.01 and min(x['grid_ap_shared_minus_base'] for x in v)>=-.02 and dfn<=-3 and dfp<=1 and max(x['fpr_shared_minus_base']*12 for x in v)<=1)
if summary['status']!=('SCREEN_QUALIFIED_FOR_FURTHER_STUDY' if qualifies else 'SCREEN_CRITERIA_NOT_MET') or max(errors)>1e-12:raise ValueError('GATE_OR_ARITHMETIC_MISMATCH')
result={'status':'PASS','metric_groups':len(metrics),'anomaly_grid_groups':len(patches),'baseline_shared_mask_cell_disagreements':mask_disagreements,
        'old_new_gt_occupancy_disagreements':gt_disagreements,'max_abs_error':max(errors),'auditor_sha256':sha256(__file__),
        'arithmetic_functions_sha256':sha256(Path(__file__).with_name('audit_depth_screen.py')),
        'scope':'Saved-score and saved-grid arithmetic plus exact shared-mask/GT comparison against previous run. No independent feature re-encoding or full GT pixel-metric validation.'}
save_json(run/'analysis/independent_audit.json',result);print(json.dumps(result,indent=2))
