"""Independent arithmetic and seal audit over saved noise-head outputs."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from common import ROOT,OUT,save_json,sha256
from audit_depth_screen import ap_binary,auc_binary
p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--previous-run',type=Path,required=True);a=p.parse_args();run=a.run.resolve();old=a.previous_run.resolve()
rows=json.loads((run/'scores.json').read_text());maps=json.loads((run/'map_manifest.json').read_text());metrics=json.loads((run/'analysis/metrics.json').read_text());grids=json.loads((run/'analysis/grid_metrics.json').read_text());summary=json.loads((run/'analysis/summary.json').read_text());training=json.loads((run/'training.json').read_text());labels={x['image']:x['label']=='anomaly' for x in json.loads((OUT/'selection_manifest.json').read_text())['samples']}
if (len(rows),len(maps),len(metrics),len(grids),len(training))!=(4032,1152,72,576,48):raise ValueError('COUNT_MISMATCH')
score={(x['class_name'],x['seed'],x['arm'],x['image']):x['score'] for x in rows};grid={(x['class'],x['seed'],x['arm'],x['image']):x for x in grids}
if len(score)!=len(rows) or len(grid)!=len(grids):raise ValueError('DUPLICATE_KEYS')
errors=[]
for x in maps:
 f=run/x['path']
 if sha256(f)!=x['sha256']:raise ValueError('MAP_HASH_MISMATCH')
 m=np.load(f); v=m['score'].ravel().astype(np.float64); n=max(1,int(len(v)*.01));errors.append(abs(np.sort(v)[-n:].mean()-score[(x['class'],x['seed'],x['arm'],x['image'])]))
 if labels[x['image']]:
  t=hashlib.sha256(x['image'].encode()).hexdigest()[:16];gt=np.load(old/f'gt_{t}.npz')['occupancy'].ravel()>0
  errors.append(abs(ap_binary(gt,v)-grid[(x['class'],x['seed'],x['arm'],x['image'])]['grid_ap']))
for x in training:
 if sha256(run/x['model_path'])!=x['model_sha256'] or x['updates']!=400:raise ValueError('MODEL_HASH_OR_UPDATE_MISMATCH')
for m in metrics:
 g=[r for r in rows if r['class_name']==m['class'] and r['seed']==m['seed'] and r['arm']==m['arm']];cal=sorted(r['score'] for r in g if r['role']=='calibration');dev=[r for r in g if r['role']=='development_query']
 if len(cal)!=32 or len(dev)!=24:raise ValueError('GROUP_MISMATCH')
 y=np.array([labels[r['image']] for r in dev]);v=np.array([r['score'] for r in dev]);pred=v>cal[-1]
 errors.extend([abs(auc_binary(y,v)-m['auroc']),abs(ap_binary(y,v)-m['ap']),abs(cal[-1]-m['threshold']),abs(int(pred[~y].sum())-m['fp']),abs(int((~pred[y]).sum())-m['fn'])])
arms=('baseline','rotation_control','linear','random_hidden','mlp','adaptor_mlp')
fp={a:sum(m['fp'] for m in metrics if m['arm']==a)/3 for a in arms};fn={a:sum(m['fn'] for m in metrics if m['arm']==a)/3 for a in arms};auc={a:float(np.mean([m['auroc'] for m in metrics if m['arm']==a])) for a in arms}
for arm in arms:
 errors.extend([abs(fp[arm]-summary['mean_fp_per_48'][arm]),abs(fn[arm]-summary['mean_fn_per_48'][arm]),abs(auc[arm]-summary['macro_auroc'][arm])])
classes=sorted({m['class'] for m in metrics});deltas=[]
for cls in classes:
 mm=[m for m in metrics if m['class']==cls]; g=[x for x in grids if x['class']==cls and x['arm']=='mlp'];avg=lambda arm,k:float(np.mean([m[k] for m in mm if m['arm']==arm]));d={'auroc_mlp_minus_base':avg('mlp','auroc')-avg('baseline','auroc'),'fp_mlp_minus_base':avg('mlp','fp')-avg('baseline','fp'),'fn_mlp_minus_base':avg('mlp','fn')-avg('baseline','fn'),'grid_ap_mlp_minus_base':float(np.mean([x['grid_ap']-x['baseline_grid_ap'] for x in g]))};deltas.append(d)
 for k in d:errors.append(abs(d[k]-summary['class_deltas'][cls][k]))
good=fn['mlp']<=fn['baseline']-1 and fp['mlp']<=fp['baseline']+1 and auc['mlp']>=auc['baseline']-.02 and np.mean([x['grid_ap_mlp_minus_base'] for x in deltas])>=-.02 and max(x['fn_mlp_minus_base'] for x in deltas)<=3 and all(fn['mlp']<=fn[a]+1 and fp['mlp']<=fp[a]+1 for a in ('linear','random_hidden'))
if summary['status']!=('SCREEN_QUALIFIED_FOR_FURTHER_STUDY' if good else 'SCREEN_CRITERIA_NOT_MET') or max(errors)>1e-6:raise ValueError('ARITHMETIC_OR_GATE_MISMATCH')
out={'status':'PASS','saved_maps':len(maps),'models':len(training),'metric_groups':len(metrics),'grid_ap_groups':len(grids),'max_abs_error':max(errors),'auditor_sha256':sha256(__file__),'arithmetic_functions_sha256':sha256(Path(__file__).with_name('audit_depth_screen.py')),'scope':'Saved-score and grid arithmetic; does not independently re-encode or retrain, or reconstruct ground truth or precomputed baseline grid AP.'}
save_json(run/'analysis/independent_audit.json',out);print(json.dumps(out,indent=2))
