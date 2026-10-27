"""Replay sealed candidate scores and grid metrics independent of evaluator."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from common import ROOT,OUT,sha256,save_json
from audit_depth_screen import auc_binary,ap_binary
p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--previous-run',type=Path,required=True);a=p.parse_args();run=a.run.resolve();old=a.previous_run.resolve();rows=json.loads((run/'scores.json').read_text());maps=json.loads((run/'map_manifest.json').read_text());metrics=json.loads((run/'metrics.json').read_text());grid=json.loads((run/'grid_metrics.json').read_text());summary=json.loads((run/'summary.json').read_text());labels={r['image']:r['label']=='anomaly' for r in json.loads((OUT/'selection_manifest.json').read_text())['samples']};scores={(r['class'],r['seed'],r['image'],r['arm']):r['score'] for r in rows};gm={(r['class'],r['seed'],r['image'],r['arm']):r['grid_ap'] for r in grid};errors=[]
if len(scores)!=4704 or len(maps)!=672 or len(metrics)!=84 or len(gm)!=864:raise ValueError('COUNT_OR_DUPLICATE')
for x in maps:
 path=run/x['path']
 if sha256(path)!=x['sha256']:raise ValueError('MAP_SHA_MISMATCH')
 z=np.load(path);keep=z['keep'].ravel();d6=z['d6'];d12=z['d12'];opts={'L6':d6,'L12':d12,'independent_mean':(d6+d12)/2,'paired_joint':z['joint'],'candidate':d12+.5*np.maximum(z['anchor6']-d6,0),'permuted':d12+.5*np.maximum(z['wrong6']-d6,0)}
 if np.any(z['joint']+2e-5<(d6+d12)/2) or np.any(z['anchor6']+2e-5<d6) or np.any(z['wrong6']+2e-5<d6):raise ValueError('GEOMETRY_INVARIANT_FAIL')
 if x['role']=='development_query' and labels[x['image']]:
  token=hashlib.sha256(x['image'].encode()).hexdigest()[:16];gt=np.load(old/f'gt_{token}.npz')['occupancy'].ravel()>0
 else:gt=None
 for arm,v in opts.items():
  w=np.where(keep,v,0).astype(np.float64);n=max(1,int(len(w)*.01));errors.append(abs(np.sort(w)[-n:].mean()-scores[(x['class'],x['seed'],x['image'],arm)]))
  if gt is not None:errors.append(abs(ap_binary(gt,w)-gm[(x['class'],x['seed'],x['image'],arm)]))
for m in metrics:
 g=[r for r in rows if r['class']==m['class'] and r['seed']==m['seed'] and r['arm']==m['arm']];cal=[r['score'] for r in g if r['role']=='calibration'];dev=[r for r in g if r['role']=='development_query'];y=np.array([labels[r['image']] for r in dev]);v=np.array([r['score'] for r in dev]);t=max(cal);pred=v>t;errors.extend([abs(t-m['threshold']),abs(auc_binary(y,v)-m['auroc']),abs(ap_binary(y,v)-m['ap']),abs(int(pred[~y].sum())-m['fp']),abs(int((~pred[y]).sum())-m['fn'])])
arms=('L6','L12','independent_mean','paired_joint','candidate','permuted','rotation');fp={a:sum(m['fp'] for m in metrics if m['arm']==a)/3 for a in arms};fn={a:sum(m['fn'] for m in metrics if m['arm']==a)/3 for a in arms};auc={a:sum(m['auroc'] for m in metrics if m['arm']==a)/12 for a in arms}
for arm in arms:errors.extend([abs(fp[arm]-summary['mean_fp_per_48'][arm]),abs(fn[arm]-summary['mean_fn_per_48'][arm]),abs(auc[arm]-summary['macro_auroc'][arm])])
gap=sum(g['grid_ap'] for g in grid if g['arm']=='candidate')/144-sum(g['grid_ap'] for g in grid if g['arm']=='L12')/144;errors.append(abs(gap-summary['candidate_grid_ap_delta']));delta=[]
for c in ('pcb1','macaroni1','capsules','cashew'):
 g=[m for m in metrics if m['class']==c];delta.append(sum(m['fn'] for m in g if m['arm']=='candidate')/3-sum(m['fn'] for m in g if m['arm']=='L12')/3)
good=fn['candidate']<=fn['L12']-1 and fp['candidate']<=fp['L12']+2 and auc['candidate']>=auc['L12']-.02 and gap>=-.02 and max(delta)<=3 and fp['candidate']<=fp['permuted']+1 and (fn['candidate']<=fn['permuted']-1 or auc['candidate']>=auc['permuted']+.01)
if max(errors)>1e-6 or summary['status']!=('SCREEN_CONTINUE_ONLY' if good else 'SCREEN_CRITERIA_NOT_MET'):raise ValueError('GATE_OR_ARITHMETIC_FAIL')
out={'status':'PASS','map_files':len(maps),'grid_ap_groups':len(grid),'metric_groups':len(metrics),'max_abs_error':max(errors),'auditor_sha256':sha256(__file__),'scope':'Saved distance arithmetic and GT grid evaluation, not independently re-encoded or full correspondence reconstruction; sampled deep anchor index agreement is in parity record.'};save_json(run/'independent_audit.json',out);print(json.dumps(out,indent=2))
