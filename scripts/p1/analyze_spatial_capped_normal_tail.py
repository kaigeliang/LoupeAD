"""Fixed post-seal class-equal image and unchanged-map joint hit evaluation."""
import argparse,json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from common import ROOT,sha256,save_json
p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();run=a.run.resolve();pp=ROOT/'research/outputs/spatial_capped_normal_tail_v1/protocol.json';plan=json.loads(pp.read_text());seal=json.loads((run/'seal.json').read_text());old=Path(plan['old_root'])
if sha256(__file__)!=plan['analyzer_sha256'] or seal['protocol_sha256']!=sha256(pp) or seal['scores_sha256']!=sha256(run/'scores.json') or seal['fit_manifest_sha256']!=sha256(run/'fit_manifest.json') or seal['development_labels_used_in_scoring'] or seal['gt_mask_files_read']:raise ValueError('SEAL_MISMATCH')
for f,h in plan['old_sha256'].items():
 if sha256(old/f)!=h:raise ValueError('OLD_ARTIFACT_MISMATCH')
sel=json.loads((ROOT/plan['selection_path']).read_text());labels={r['image']:bool(r['label']) for r in sel['samples']};components=json.loads((old/'analysis/components.json').read_text());rows=json.loads((run/'scores.json').read_text());arms=('baseline','rotation','spatial_capped','spatial_uncapped','shuffled_capped','global_capped');metrics=[];decisions={}
for cls,spec in sel['classes'].items():
 for seed in (17,29,43):
  for arm in arms:
   g=[r for r in rows if r['class']==cls and r['seed']==seed and r['arm']==arm];cal=[r['score'] for r in g if r['role']=='calibration'];dev=[r for r in g if r['role']=='development_query']
   if len(cal)!=10 or len(dev)!=len(spec['queries']):raise ValueError('GROUP_MISMATCH')
   y=np.array([labels[r['image']] for r in dev]);v=np.array([r['score'] for r in dev]);t=max(cal);pred=v>t;metrics.append({'class':cls,'seed':seed,'arm':arm,'threshold':t,'auroc':float(roc_auc_score(y,v)),'ap':float(average_precision_score(y,v)),'fp':int(pred[~y].sum()),'fn':int((~pred[y]).sum()),'normal_count':int((~y).sum()),'anomaly_count':int(y.sum())});decisions[(cls,seed,arm)]={r['image']:bool(v) for r,v in zip(dev,pred)}
per={}
for cls in sel['classes']:
 m=[r for r in metrics if r['class']==cls];avg=lambda a,k:float(np.mean([r[k] for r in m if r['arm']==a]));N=next(r['normal_count'] for r in m);A=next(r['anomaly_count'] for r in m);x={'baseline_fpr':avg('baseline','fp')/N,'baseline_recall':1-avg('baseline','fn')/A,'baseline_auroc':avg('baseline','auroc')}
 for arm in arms:
  x[arm+'_fpr']=avg(arm,'fp')/N;x[arm+'_recall']=1-avg(arm,'fn')/A;x[arm+'_auroc']=avg(arm,'auroc')
 c=[r for r in components if r['class']==cls];den=sum(r['small_components'] for r in c);x['small_components_repeated_seeds']=den
 for arm in arms:x[arm+'_small_joint']=sum(r['small_components_pixel_hit']*int(decisions[(cls,r['seed'],arm)][r['image']]) for r in c)/den if den else None
 per[cls]=x
macro=lambda key:float(np.mean([x[key] for x in per.values()]));small=[x for x in per.values() if x['small_components_repeated_seeds']];small_delta=lambda a,b:float(np.mean([x[a+'_small_joint']-x[b+'_small_joint'] for x in small]))
delta={'fpr':macro('spatial_capped_fpr')-macro('baseline_fpr'),'recall':macro('spatial_capped_recall')-macro('baseline_recall'),'auroc':macro('spatial_capped_auroc')-macro('baseline_auroc'),'small_joint':small_delta('spatial_capped','baseline'),'vs_shuffled_fpr':macro('spatial_capped_fpr')-macro('shuffled_capped_fpr'),'vs_shuffled_recall':macro('spatial_capped_recall')-macro('shuffled_capped_recall'),'cap_vs_uncapped_small_joint':small_delta('spatial_capped','spatial_uncapped')}
seed_fpr=[]
for seed in (17,29,43):
 diff=[]
 for cls in sel['classes']:
  g={r['arm']:r for r in metrics if r['class']==cls and r['seed']==seed};diff.append((g['spatial_capped']['fp']-g['baseline']['fp'])/g['baseline']['normal_count'])
 seed_fpr.append(float(np.mean(diff)))
good=(len(small)>=10 and delta['fpr']<=-.005 and delta['recall']>=-.01 and delta['auroc']>=-.005 and delta['small_joint']>=-.02 and min(x['spatial_capped_recall']-x['baseline_recall'] for x in per.values())>=-.10 and delta['vs_shuffled_fpr']<=-.002 and delta['vs_shuffled_recall']>=-.01 and sum(v<0 for v in seed_fpr)>=2)
out={'status':('INCONCLUSIVE_SMALL_COMPONENT_COVERAGE' if len(small)<10 else ('SCREEN_CONTINUE_ONLY' if good else 'SCREEN_CRITERIA_NOT_MET')),'macro_deltas':delta,'seed_fpr_deltas':seed_fpr,'small_classes':len(small),'per_class':per,'scope':'Historically exposed MVTec development; score head uses 10 normal fit and 10 distinct normal image-threshold samples. Joint component hit uses original single-view localization map and prior fixed pixel thresholds; no standalone localization or pixel AP/AUPRO claim. Three seeds reuse queries.'};save_json(run/'metrics.json',metrics);save_json(run/'summary.json',out);print(json.dumps({k:v for k,v in out.items() if k!='per_class'},indent=2))
