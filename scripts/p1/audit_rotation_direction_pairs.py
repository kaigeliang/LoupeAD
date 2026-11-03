"""Post-hoc same-cost pair controls from sealed individual rotation scores."""
import collections, itertools, json
import numpy as np
from sklearn.metrics import roc_auc_score
from common import ROOT, save_json, sha256

base=ROOT/'research/outputs/mvtec_rotation_expanded_v1'
run=base/'attempt01/source/runs/expanded01'
selection_file=base/'selection.json'; score_file=run/'scores.json'; seal_file=run/'scoring_seal.json'; metric_file=run/'analysis/metrics.json'; component_file=run/'analysis/components.json'
sel=json.loads(selection_file.read_text()); seal=json.loads(seal_file.read_text())
if seal['scores_sha256']!=sha256(score_file): raise ValueError('SEALED_SCORE_HASH_MISMATCH')
rows=json.loads(score_file.read_text()); metrics=json.loads(metric_file.read_text()); components=json.loads(component_file.read_text())
labels={x['image']:int(x['label']) for x in sel['samples']}; roles={x['image']:x['role'] for x in sel['samples']}
views=('single','view90','view180','view270')
scores={(r['class_name'],r['seed'],r['image'],r['arm']):r['score'] for r in rows}
if len(scores)!=len(rows):raise ValueError('DUPLICATE_SCORE_KEY')
class_results={}; decisions={}; max_control_error=0.; seeds=(17,29,43)
for cls,spec in sel['classes'].items():
 class_results[cls]={}
 for i,j in itertools.combinations(range(4),2):
  pair=f'{i*90}+{j*90}'; class_results[cls][pair]={}
  for seed in seeds:
   def pairscore(image):return (scores[(cls,seed,image,views[i])]+scores[(cls,seed,image,views[j])])/2
   threshold=max(pairscore(im) for im in spec['calibration'])
   if pair=='0+180':
    for im in spec['calibration']+spec['queries']:
     max_control_error=max(max_control_error,abs(pairscore(im)-scores[(cls,seed,im,'two_mean')]))
   ims=spec['queries']; y=np.array([labels[im] for im in ims]); val=np.array([pairscore(im) for im in ims]); pred=val>threshold
   decisions[(cls,seed,pair)]={im:bool(v) for im,v in zip(ims,pred)}
   class_results[cls][pair][str(seed)]={'auroc':float(roc_auc_score(y,val)),'fp':int(pred[y==0].sum()),'fn':int((~pred[y==1]).sum()),'normal_count':int((y==0).sum()),'anomaly_count':int(y.sum()),'threshold':float(threshold)}
if max_control_error>1e-12:raise ValueError('REGISTERED_PAIR_MISMATCH')
pairs=[f'{i*90}+{j*90}' for i,j in itertools.combinations(range(4),2)]
summary={}
for pair in pairs:
 v=[class_results[c][pair][str(s)] for c in sel['classes'] for s in seeds]
 small=[]
 for cls in sel['classes']:
  cr=[x for x in components if x['class']==cls]; den=sum(x['small_components'] for x in cr)
  if den:
   small.append(sum(x['small_components_pixel_hit']*int(decisions[(cls,x['seed'],pair)][x['image']]) for x in cr)/den)
 summary[pair]={'macro_recall':float(np.mean([1-x['fn']/x['anomaly_count'] for x in v])),'macro_fpr':float(np.mean([x['fp']/x['normal_count'] for x in v])),'macro_auroc':float(np.mean([x['auroc'] for x in v])),'mean_fp':sum(x['fp'] for x in v)/3,'mean_fn':sum(x['fn'] for x in v)/3,'macro_small_joint_recall':float(np.mean(small)),'small_classes':len(small),'necessary_query_encoder_views':2 if pair.startswith('0+') else 3}
# Match previously sealed, independently checked registered two-view metrics and alerts.
for m in metrics:
 if m['arm']!='two_mean':continue
 x=class_results[m['class']]['0+180'][str(m['seed'])]
 if any(abs(x[k]-m[k])>1e-12 for k in ('auroc','fp','fn','threshold')):raise ValueError('BASE_METRIC_MISMATCH')
for x in components:
 if decisions[(x['class'],x['seed'],'0+180')][x['image']] != x['alerts']['two_mean']:raise ValueError('BASE_ALERT_MISMATCH')
out={'status':'COMPLETE_POSTHOC','inputs_sha256':{str(p.relative_to(ROOT)):sha256(p) for p in (selection_file,score_file,seal_file,metric_file,component_file)},'script_sha256':sha256(__file__),'formula':'equal mean of two individual view scores; per-pair threshold is max of 20 normal calibration scores','max_registered_pair_score_error':max_control_error,'metric_and_component_control':'45 metric groups and 3630 component alerts match registered two_mean','summary':summary,'per_class_seed':class_results,'scope':'Five extra directions constructed after prior outcomes from sealed, historically exposed MVTec development scores; multiple post-hoc comparisons and same images/seeds. Diagnostic only, no candidate selection, no confirmation, no new forward or altered original gate. Pairs without 0 degrees require a third encoder view to construct the original PCA mask and map; runtime is not measured.'}
save_json(ROOT/'research/outputs/mvtec_direction_pair_audit_v1/result.json',out)
print(json.dumps(summary,indent=2))
