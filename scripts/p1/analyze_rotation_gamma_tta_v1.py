"""Frozen four-arm image-level analysis and paired query decision comparisons."""
import argparse,collections,json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from common import ROOT,OUT,sha256,save_json
from analyze_diagnostic import normal_threshold
P=ROOT/'research/outputs/rotation_gamma_tta_v1/protocol.json';ARMS=('original','rotation','brightness','combined');G=(.9,1.,1.1)
def main():
 p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();run=a.run.resolve();protocol=json.loads(P.read_text());oldpath=ROOT/'research/outputs/query_rotation_screen_v1/attempt01/scores.json'
 if sha256(__file__)!=protocol['analyzer_sha256'] or sha256(oldpath)!=protocol['prior_rotation_scores_sha256']:raise ValueError('ANALYZER_OR_PRIOR_HASH')
 done=json.loads((run/'completion.json').read_text());seal=json.loads((run/'scoring_seal.json').read_text());cfg=json.loads((run/'run_config.json').read_text());scores=json.loads((run/'scores.json').read_text());views=json.loads((run/'view_scores.json').read_text());parity=json.loads((run/'parity.json').read_text())['distance_checks']
 if done['forward_images']!=3064 or len(scores)!=2688 or len(views)!=8064 or len(parity)!=144 or any(x['max_abs']>2e-5 for x in parity) or seal['scores_sha256']!=sha256(run/'scores.json') or seal['view_scores_sha256']!=sha256(run/'view_scores.json') or cfg['protocol_sha256']!=sha256(P):raise ValueError('INCOMPLETE_OR_UNSEALED')
 key=lambda r:(r['image'],r['class_name'],r['role'],r['seed']);group=collections.defaultdict(dict)
 for r in views:
  k=key(r);v=(r['rotation_k'],r['gamma'])
  if v in group[k]:raise ValueError('DUPLICATE_VIEW')
  group[k][v]=r['score']
 errors=[]
 for r in scores:
  v=group[key(r)]
  if len(v)!=12:raise ValueError('MISSING_VIEW')
  expected={'original':v[0,1.],'rotation':sum(v[k,1.] for k in range(4))/4,'brightness':sum(v[0,g] for g in G)/3,'combined':sum(v[k,g] for k in range(4) for g in G)/12}[r['arm']];errors.append(abs(r['score']-expected))
 if max(errors)>1e-12:raise ValueError('VIEW_FUSION_MISMATCH')
 old=json.loads(oldpath.read_text());old_maps={arm:{key(r):r['score'] for r in old if r['arm']==oldarm} for arm,oldarm in (('original','global_1nn'),('rotation','score_mean'))};replay={}
 for arm in ('original','rotation'):
  current={key(r):r['score'] for r in scores if r['arm']==arm};prev=old_maps[arm]
  if len(prev)!=672 or prev.keys()!=current.keys():raise ValueError('PRIOR_SCORE_IDENTITY')
  replay[arm]=max(abs(prev[k]-current[k]) for k in current)
  if replay[arm]>2e-5:raise ValueError('PRIOR_SCORE_PARITY')
 labels={x['image']:int(x['label']=='anomaly') for x in json.loads((OUT/'selection_manifest.json').read_text())['samples']};groups=collections.defaultdict(list)
 for r in scores:groups[r['class_name'],r['seed'],r['arm']].append(r)
 metrics=[];decisions={}
 for (cls,seed,arm),rows in sorted(groups.items()):
  cal=[x['score'] for x in rows if x['role']=='calibration'];dev=[x for x in rows if x['role']=='development_query']
  if len(cal)!=32 or len(dev)!=24:raise ValueError('GROUP_SIZE')
  y=np.asarray([labels[x['image']] for x in dev]);s=np.asarray([x['score'] for x in dev]);t=normal_threshold(cal);fp=int(((y==0)&(s>t)).sum());fn=int(((y==1)&(s<=t)).sum());metrics.append({'class':cls,'seed':seed,'arm':arm,'threshold':float(t),'fp':fp,'fn':fn,'fpr':fp/12,'recall':1-fn/12,'auroc':float(roc_auc_score(y,s)),'image_ap':float(average_precision_score(y,s))});decisions[cls,seed,arm]={x['image']:(labels[x['image']],x['score']>t) for x in dev}
 comparisons=[]
 for cls in cfg['config']['classes']:
  for seed in cfg['config']['reference_seeds']:
   for other in ('rotation','brightness','original'):
    by={r['arm']:r for r in metrics if r['class']==cls and r['seed']==seed};a1=decisions[cls,seed,'combined'];b1=decisions[cls,seed,other]
    if a1.keys()!=b1.keys():raise ValueError('PAIRED_IDS')
    trans=collections.Counter()
    for im,(y,a) in a1.items():
     yb,b=b1[im]
     if y!=yb:raise ValueError('PAIRED_LABEL')
     if a!=b:trans[('anomaly' if y else 'normal')+('_0_to_1' if a else '_1_to_0')]+=1
    comparisons.append({'class':cls,'seed':seed,'combined_vs':other,'delta_fp':by['combined']['fp']-by[other]['fp'],'delta_fn':by['combined']['fn']-by[other]['fn'],'delta_recall':by['combined']['recall']-by[other]['recall'],'delta_fpr':by['combined']['fpr']-by[other]['fpr'],'delta_auroc':by['combined']['auroc']-by[other]['auroc'],'delta_image_ap':by['combined']['image_ap']-by[other]['image_ap'],'decision_transitions':dict(trans)})
 aggregate={}
 for arm in ARMS:
  z=[r for r in metrics if r['arm']==arm];aggregate[arm]={'fp_per_48':sum(r['fp'] for r in z)/3,'fn_per_48':sum(r['fn'] for r in z)/3,'macro_auroc':float(np.mean([r['auroc'] for r in z])),'macro_image_ap':float(np.mean([r['image_ap'] for r in z])),'query_forwards_per_image':{'original':1,'rotation':4,'brightness':3,'combined':12}[arm]}
 c=aggregate['combined'];rot=aggregate['rotation'];b=aggregate['brightness'];classes=cfg['config']['classes'];improved=sum(sum(x['fn'] for x in metrics if x['class']==cl and x['arm']=='combined')<sum(x['fn'] for x in metrics if x['class']==cl and x['arm']=='rotation') for cl in classes)
 gates={'fn_gain_vs_rotation':c['fn_per_48']<=rot['fn_per_48']-1,'fp_vs_rotation':c['fp_per_48']<=rot['fp_per_48']+1,'fn_gain_vs_brightness':c['fn_per_48']<=b['fn_per_48']-1,'fp_vs_brightness':c['fp_per_48']<=b['fp_per_48']+1,'auroc_vs_rotation':c['macro_auroc']>=rot['macro_auroc']-.005,'image_ap_vs_rotation':c['macro_image_ap']>=rot['macro_image_ap']-.005,'two_classes_fn_improve_vs_rotation':improved>=2}
 save_json(run/'analysis/metrics.json',metrics);save_json(run/'analysis/paired.json',comparisons);save_json(run/'analysis/summary.json',{'status':'COMBINATION_SCREEN_QUALIFIED' if all(gates.values()) else 'COMBINATION_SCREEN_CRITERIA_NOT_MET','gates':gates,'aggregate':aggregate,'prior_replay_max_abs':replay,'view_fusion_max_abs':max(errors),'scope':'Image-level development only. 3 seeds reuse the same images; digital gamma changes brightness and contrast, not illumination angle. No equal-cost distinct 12-view rotation control, so extra-compute effects cannot be fully separated. No pixel-localization claim, method novelty or independent confirmation.'});print(json.dumps(json.loads((run/'analysis/summary.json').read_text()),indent=2))
if __name__=='__main__':main()
