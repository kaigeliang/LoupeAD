"""Independent arithmetic and seal audit over saved noise-head outputs."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from common import ROOT,OUT,save_json,sha256
from audit_depth_screen import ap_binary,auc_binary
p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--previous-run',type=Path,required=True);a=p.parse_args();run=a.run.resolve();old=a.previous_run.resolve()
rows=json.loads((run/'scores.json').read_text());maps=json.loads((run/'map_manifest.json').read_text());metrics=json.loads((run/'analysis/metrics.json').read_text());grids=json.loads((run/'analysis/grid_metrics.json').read_text());summary=json.loads((run/'analysis/summary.json').read_text());training=json.loads((run/'training.json').read_text());labels={x['image']:x['label']=='anomaly' for x in json.loads((OUT/'selection_manifest.json').read_text())['samples']}
if (len(rows),len(maps),len(metrics),len(grids),len(training))!=(3360,864,60,432,36):raise ValueError('COUNT_MISMATCH')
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
arms=('baseline','rotation_control','linear','shuffled_mlp','paste_mlp')
fp={a:sum(m['fp'] for m in metrics if m['arm']==a)/3 for a in arms};fn={a:sum(m['fn'] for m in metrics if m['arm']==a)/3 for a in arms};auc={a:float(np.mean([m['auroc'] for m in metrics if m['arm']==a])) for a in arms}
for arm in arms:
 errors.extend([abs(fp[arm]-summary['mean_fp_per_48'][arm]),abs(fn[arm]-summary['mean_fn_per_48'][arm]),abs(auc[arm]-summary['macro_auroc'][arm])])
classes=sorted({m['class'] for m in metrics});deltas=[]
for cls in classes:
 mm=[m for m in metrics if m['class']==cls]; g=[x for x in grids if x['class']==cls and x['arm']=='paste_mlp'];avg=lambda arm,k:float(np.mean([m[k] for m in mm if m['arm']==arm]));d={'auroc_mlp_minus_base':avg('paste_mlp','auroc')-avg('baseline','auroc'),'fp_mlp_minus_base':avg('paste_mlp','fp')-avg('baseline','fp'),'fn_mlp_minus_base':avg('paste_mlp','fn')-avg('baseline','fn'),'grid_ap_mlp_minus_base':float(np.mean([x['grid_ap']-x['baseline_grid_ap'] for x in g]))};deltas.append(d)
 for k in d:errors.append(abs(d[k]-summary['class_deltas'][cls][k]))
good=fn['paste_mlp']<=fn['rotation_control']+1 and fp['paste_mlp']<=fp['rotation_control']+1 and fn['paste_mlp']<=fn['baseline']-1 and fp['paste_mlp']<=fp['baseline']+1 and auc['paste_mlp']>=auc['baseline']-.02 and np.mean([x['grid_ap_mlp_minus_base'] for x in deltas])>=-.02 and max(x['fn_mlp_minus_base'] for x in deltas)<=3 and all(fn['paste_mlp']<=fn[a]+1 and fp['paste_mlp']<=fp[a]+1 for a in ('linear','shuffled_mlp'))
if summary['status']!=('SCREEN_QUALIFIED_FOR_FURTHER_STUDY' if good else 'SCREEN_CRITERIA_NOT_MET') or max(errors)>1e-6:raise ValueError('ARITHMETIC_OR_GATE_MISMATCH')
# Independently replay pixels from recorded coordinates, without rerunning the encoder.
import cv2
from PIL import Image
from torchvision import transforms
resize=transforms.Resize(448,interpolation=transforms.InterpolationMode.BICUBIC,antialias=True)
interventions=json.loads((run/'interventions.json').read_text());changed=[]
if len(interventions)!=128:raise ValueError('INTERVENTION_COUNT')
for rec in interventions:
 bgr=cv2.imread(str(ROOT/'data/visa_p1/raw'/rec['image']));rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);before=np.asarray(resize(Image.fromarray(rgb)));after=before.copy();dy,dx=rec['dest_yx'];sy,sx=rec['source_yx'];h,w=rec['grid_hw']
 if max(abs(dy-sy),abs(dx-sx))<5 or min(dy,dx,sy,sx)<1 or dy>=h-1 or sy>=h-1 or dx>=w-1 or sx>=w-1:raise ValueError('PASTE_GEOMETRY')
 after[(dy-1)*14:(dy+2)*14,(dx-1)*14:(dx+2)*14]=before[(sy-1)*14:(sy+2)*14,(sx-1)*14:(sx+2)*14]
 diff=np.any(after!=before,axis=2);z=diff.copy();z[(dy-1)*14:(dy+2)*14,(dx-1)*14:(dx+2)*14]=False
 if z.any() or int(diff.sum())!=rec['pixels_changed'] or hashlib.sha256(before.tobytes()).hexdigest()!=rec['before_sha256'] or hashlib.sha256(after.tobytes()).hexdigest()!=rec['after_sha256']:raise ValueError('PASTE_PIXELS')
 if any(i//w not in range(dy-1,dy+2) or i%w not in range(dx-1,dx+2) for i in rec['target_indices']):raise ValueError('TARGET_OUTSIDE')
 changed.append(int(diff.sum()))
out={'pixel_interventions_reconstructed':len(interventions),'zero_change_interventions':sum(x==0 for x in changed),'min_changed_pixels':min(changed),'max_changed_pixels':max(changed),'status':'PASS' ,'saved_maps':len(maps),'models':len(training),'metric_groups':len(metrics),'grid_ap_groups':len(grids),'max_abs_error':max(errors),'auditor_sha256':sha256(__file__),'arithmetic_functions_sha256':sha256(Path(__file__).with_name('audit_depth_screen.py')),'scope':'Pixel edits independently reconstructed from recorded coordinates, and saved-score/grid arithmetic checked. Does not independently reconstruct PCA foreground masks, re-encode or retrain, or reconstruct ground truth or precomputed baseline grid AP.'}
save_json(run/'analysis/independent_audit.json',out);print(json.dumps(out,indent=2))
