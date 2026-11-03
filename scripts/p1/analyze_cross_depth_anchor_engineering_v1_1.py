"""Post-seal fixed image and patch-grid evaluation for cross-layer matching."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from common import ROOT,OUT,sha256,save_json
p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--previous-run',type=Path,required=True);a=p.parse_args();run=a.run.resolve();old=a.previous_run.resolve();pp=ROOT/'research/outputs/cross_depth_anchor_engineering_v1_1/protocol.json';plan=json.loads(pp.read_text());seal=json.loads((run/'seal.json').read_text());done=json.loads((run/'completion.json').read_text())
if sha256(__file__)!=plan['analyzer_sha256'] or seal['protocol_sha256']!=sha256(pp) or seal['scores_sha256']!=sha256(run/'scores.json') or seal['map_manifest_sha256']!=sha256(run/'map_manifest.json') or seal['gt_decoded_before_seal'] or done['forwards']!=604:raise ValueError('SEAL_MISMATCH')
rows=json.loads((run/'scores.json').read_text());maps=json.loads((run/'map_manifest.json').read_text());labels={r['image']:r['label']=='anomaly' for r in json.loads((OUT/'selection_manifest.json').read_text())['samples']};metrics=[];grid=[]
for cls in ('pcb1','macaroni1','capsules','cashew'):
 for seed in (17,29,43):
  for arm in ('L6','L12','independent_mean','paired_joint','candidate','permuted','rotation'):
   g=[x for x in rows if x['class']==cls and x['seed']==seed and x['arm']==arm];cal=[x['score'] for x in g if x['role']=='calibration'];dev=[x for x in g if x['role']=='development_query']
   if len(cal)!=32 or len(dev)!=24:raise ValueError('COUNT_MISMATCH')
   t=max(cal);y=np.array([labels[x['image']] for x in dev]);v=np.array([x['score'] for x in dev]);pred=v>t;metrics.append({'class':cls,'seed':seed,'arm':arm,'threshold':t,'auroc':float(roc_auc_score(y,v)),'ap':float(average_precision_score(y,v)),'fp':int(pred[~y].sum()),'fn':int((~pred[y]).sum())})
for x in maps:
 path=run/x['path']
 if sha256(path)!=x['sha256']:raise ValueError('MAP_HASH_MISMATCH')
 if x['role']!='development_query' or not labels[x['image']]:continue
 z=np.load(path);token=hashlib.sha256(x['image'].encode()).hexdigest()[:16];gt=np.load(old/f'gt_{token}.npz')['occupancy'].ravel()>0;keep=z['keep'];prev=np.load(old/x['class']/f"seed{x['seed']}"/'k4'/f'{token}.npz')['global_1nn'].ravel()
 if len(gt)!=len(keep) or not gt.any() or gt.all() or not np.array_equal(prev!=0,keep):raise ValueError('GRID_OR_MASK_MISMATCH')
 d6=z['d6'];d12=z['d12'];options={'L6':d6,'L12':d12,'independent_mean':(d6+d12)/2,'paired_joint':z['joint'],'candidate':d12+.5*np.maximum(z['anchor6']-d6,0),'permuted':d12+.5*np.maximum(z['wrong6']-d6,0)}
 for arm,v in options.items():grid.append({'class':x['class'],'seed':x['seed'],'image':x['image'],'arm':arm,'grid_ap':float(average_precision_score(gt,np.where(keep,v,0)))})
if len(metrics)!=84 or len(grid)!=864:raise ValueError('RESULT_COUNT')
arms=('L6','L12','independent_mean','paired_joint','candidate','permuted','rotation');total=lambda a,k:sum(m[k] for m in metrics if m['arm']==a)/3
fp={a:total(a,'fp') for a in arms};fn={a:total(a,'fn') for a in arms};auc={a:float(np.mean([m['auroc'] for m in metrics if m['arm']==a])) for a in arms};gap=float(np.mean([x['grid_ap'] for x in grid if x['arm']=='candidate'])-np.mean([x['grid_ap'] for x in grid if x['arm']=='L12']));d={}
for cls in ('pcb1','macaroni1','capsules','cashew'):
 g=[m for m in metrics if m['class']==cls];avg=lambda a,k:float(np.mean([m[k] for m in g if m['arm']==a]));d[cls]={'fn_delta':avg('candidate','fn')-avg('L12','fn'),'fp_delta':avg('candidate','fp')-avg('L12','fp'),'auroc_delta':avg('candidate','auroc')-avg('L12','auroc')}
good=fn['candidate']<=fn['L12']-1 and fp['candidate']<=fp['L12']+2 and auc['candidate']>=auc['L12']-.02 and gap>=-.02 and max(v['fn_delta'] for v in d.values())<=3 and fp['candidate']<=fp['permuted']+1 and (fn['candidate']<=fn['permuted']-1 or auc['candidate']>=auc['permuted']+.01)
out={'status':'SCREEN_CONTINUE_ONLY' if good else 'SCREEN_CRITERIA_NOT_MET','mean_fp_per_48':fp,'mean_fn_per_48':fn,'macro_auroc':auc,'candidate_grid_ap_delta':gap,'per_class':d,'scope':'Known development images; patch-grid AP is not pixel AP/AUPRO. No independent confirmation. Layers and coefficient fixed before outputs; no causal semantic correspondence claim.'};save_json(run/'metrics.json',metrics);save_json(run/'grid_metrics.json',grid);save_json(run/'summary.json',out);print(json.dumps(out,indent=2))
