"""Fixed image-level evaluation after reverse-coverage score seal."""
import argparse,json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from common import ROOT,OUT,sha256,save_json
p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();run=a.run.resolve();planpath=ROOT/'research/outputs/reference_coverage_screen_v1/protocol.json';plan=json.loads(planpath.read_text());seal=json.loads((run/'seal.json').read_text())
if sha256(__file__)!=plan['analyzer_sha256'] or seal['protocol_sha256']!=sha256(planpath) or seal['scores_sha256']!=sha256(run/'scores.json') or seal['reference_selection_sha256']!=sha256(run/'reference_selection.json') or seal['map_manifest_sha256']!=sha256(run/'map_manifest.json') or seal['development_gt_decoded']:raise ValueError('SEAL_MISMATCH')
rows=json.loads((run/'scores.json').read_text());labels={x['image']:x['label']=='anomaly' for x in json.loads((OUT/'selection_manifest.json').read_text())['samples']};metrics=[]
for cls in ('pcb1','macaroni1','capsules','cashew'):
 for seed in (17,29,43):
  for arm in ('baseline','rotation','reverse_full','reverse_random','reverse_supported'):
   g=[r for r in rows if r['class']==cls and r['seed']==seed and r['arm']==arm];cal=[r['score'] for r in g if r['role']=='calibration'];dev=[r for r in g if r['role']=='development_query']
   if len(cal)!=32 or len(dev)!=24:raise ValueError('COUNT_MISMATCH')
   t=max(cal);y=np.array([labels[r['image']] for r in dev]);v=np.array([r['score'] for r in dev]);pred=v>t
   metrics.append({'class':cls,'seed':seed,'arm':arm,'threshold':t,'auroc':float(roc_auc_score(y,v)),'ap':float(average_precision_score(y,v)),'fp':int(pred[~y].sum()),'fn':int((~pred[y]).sum())})
arms=('baseline','rotation','reverse_full','reverse_random','reverse_supported');total=lambda a,k:sum(m[k] for m in metrics if m['arm']==a)/3
fp={a:total(a,'fp') for a in arms};fn={a:total(a,'fn') for a in arms};auc={a:float(np.mean([m['auroc'] for m in metrics if m['arm']==a])) for a in arms};d={}
for cls in ('pcb1','macaroni1','capsules','cashew'):
 group=[m for m in metrics if m['class']==cls];avg=lambda a,k:float(np.mean([m[k] for m in group if m['arm']==a]));d[cls]={'fp_delta':avg('reverse_supported','fp')-avg('baseline','fp'),'fn_delta':avg('reverse_supported','fn')-avg('baseline','fn'),'auroc_delta':avg('reverse_supported','auroc')-avg('baseline','auroc')}
good=fn['reverse_supported']<=fn['baseline']-1 and fp['reverse_supported']<=fp['baseline']+2 and auc['reverse_supported']>=auc['baseline']-.02 and max(x['fn_delta'] for x in d.values())<=3 and fn['reverse_supported']<=fn['reverse_random']-.5 and fp['reverse_supported']<=fp['reverse_random']+1
out={'status':'SCREEN_CONTINUE_ONLY' if good else 'SCREEN_CRITERIA_NOT_MET','mean_fp_per_48':fp,'mean_fn_per_48':fn,'macro_auroc':auc,'class_deltas':d,'scope':'Image level only, previously exposed development; repeated queries over seeds. No pixel localization, blind confirmation, novel-method claim or general sampling guarantee.'};save_json(run/'metrics.json',metrics);save_json(run/'summary.json',out);print(json.dumps(out,indent=2))
