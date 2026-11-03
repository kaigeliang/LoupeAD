"""Evaluate only after candidate score seal; no adjustment of formula or gate."""
import argparse,json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from common import ROOT,OUT,sha256,save_json
p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();run=a.run.resolve();planpath=ROOT/'research/outputs/conditional_score_residual_v1/protocol.json';plan=json.loads(planpath.read_text());seal=json.loads((run/'seal.json').read_text())
if sha256(__file__)!=plan['analyzer_sha256'] or seal['protocol_sha256']!=sha256(planpath) or seal['scores_sha256']!=sha256(run/'scores.json') or seal['normal_fit_sha256']!=sha256(run/'normal_fit.json') or seal['development_labels_read']:raise ValueError('SEAL_MISMATCH')
labels={x['image']:x['label']=='anomaly' for x in json.loads((OUT/'selection_manifest.json').read_text())['samples']};rows=json.loads((run/'scores.json').read_text());metrics=[]
for cls in ('pcb1','macaroni1','capsules','cashew'):
 for seed in (17,29,43):
  for arm in ('baseline','head','rotation','max','mean','residual','conditional','shuffled'):
   g=[r for r in rows if r['class']==cls and r['seed']==seed and r['arm']==arm];cal=[r['score'] for r in g if r['role']=='calibration'];dev=[r for r in g if r['role']=='development_query']
   if len(cal)!=16 or len(dev)!=24:raise ValueError('COUNT_MISMATCH')
   threshold=max(cal);y=np.array([labels[r['image']] for r in dev]);v=np.array([r['score'] for r in dev]);pred=v>threshold
   metrics.append({'class':cls,'seed':seed,'arm':arm,'threshold':threshold,'auroc':float(roc_auc_score(y,v)),'fp':int(pred[~y].sum()),'fn':int((~pred[y]).sum())})
arms=('baseline','head','rotation','max','mean','residual','conditional','shuffled');total=lambda a,k:sum(m[k] for m in metrics if m['arm']==a)/3
fp={a:total(a,'fp') for a in arms};fn={a:total(a,'fn') for a in arms};auc={a:float(np.mean([m['auroc'] for m in metrics if m['arm']==a])) for a in arms};d={}
for cls in ('pcb1','macaroni1','capsules','cashew'):
 group=[m for m in metrics if m['class']==cls];avg=lambda a,k:float(np.mean([m[k] for m in group if m['arm']==a]));d[cls]={'fp_delta':avg('conditional','fp')-avg('baseline','fp'),'fn_delta':avg('conditional','fn')-avg('baseline','fn'),'auroc_delta':avg('conditional','auroc')-avg('baseline','auroc')}
good=(fn['conditional']<=fn['baseline']-1 and fp['conditional']<=fp['baseline']+2 and auc['conditional']>=auc['baseline']-.02 and max(x['fn_delta'] for x in d.values())<=3 and all(fn['conditional']<=fn[a]+1 and fp['conditional']<=fp[a]+1 for a in ('max','shuffled')) and (fn['conditional']<=fn['shuffled']-.5 or fp['conditional']<=fp['shuffled']-.5))
out={'status':'SCREEN_CONTINUE_ONLY' if good else 'SCREEN_CRITERIA_NOT_MET','mean_fp_per_48':fp,'mean_fn_per_48':fn,'macro_auroc':auc,'class_deltas':d,'scope':'Exposed development, same queries/seeds. Post-hoc motivation; fixed formula and gate. Image score only, no independent confirmation or novelty claim. Head requires extra 32 fit normals and training; controls share saved head costs. Threshold based on 16 normal images does not guarantee FPR.'}
save_json(run/'metrics.json',metrics);save_json(run/'summary.json',out);print(json.dumps(out,indent=2))
