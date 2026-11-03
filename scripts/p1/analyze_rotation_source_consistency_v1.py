"""Apply the fixed source-consistency screen after score and mask sealing."""
import argparse,collections,hashlib,json
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score
from common import ROOT,OUT,sha256,save_json
from analyze_diagnostic import normal_threshold
P=ROOT/'research/outputs/rotation_source_consistency_v1/protocol.json';ARMS=('global_1nn','rotation_score','aligned_mean','source_consistency','shuffled_source','source_only')
def main():
 p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();run=a.run.resolve();protocol=json.loads(P.read_text());prior=ROOT/'research/outputs/query_rotation_screen_v1/attempt01/scores.json'
 if sha256(__file__)!=protocol['analyzer_sha256'] or sha256(prior)!=protocol['prior_scores_sha256']:raise ValueError('ANALYSIS_PIN')
 done=json.loads((run/'completion.json').read_text());seal=json.loads((run/'scoring_seal.json').read_text());cfg=json.loads((run/'run_config.json').read_text());rows=json.loads((run/'scores.json').read_text());checks=json.loads((run/'parity.json').read_text())['distance_checks']
 if done['forward_images']!=1272 or len(rows)!=4032 or len(checks)!=48 or any(x['max_abs']>2e-5 or x['index_disagreements'] for x in checks) or sha256(run/'scores.json')!=seal['scores_sha256'] or cfg['protocol_sha256']!=sha256(P):raise ValueError('RUN_SEAL_OR_PROVENANCE_PARITY')
 old=json.loads(prior.read_text());key=lambda r:(r['image'],r['class_name'],r['role'],r['seed'],r['k']);replay={}
 for arm,priorarm in (('global_1nn','global_1nn'),('rotation_score','score_mean'),('aligned_mean','aligned_mean')):
  a1={key(r):r['score'] for r in rows if r['arm']==arm};b1={key(r):r['score'] for r in old if r['arm']==priorarm}
  if len(a1)!=672 or a1.keys()!=b1.keys():raise ValueError('BASELINE_IDENTITY')
  replay[arm]=max(abs(a1[k]-b1[k]) for k in a1)
  if replay[arm]>2e-5:raise ValueError('BASELINE_REPLAY')
 sel=json.loads((OUT/'selection_manifest.json').read_text());labels={x['image']:int(x['label']=='anomaly') for x in sel['samples']};groups=collections.defaultdict(list)
 for r in rows:groups[r['class_name'],r['seed'],r['arm']].append(r)
 metrics=[]
 for (cls,seed,arm),rs in sorted(groups.items()):
  cal=[x['score'] for x in rs if x['role']=='calibration'];dev=[x for x in rs if x['role']=='development_query']
  if len(cal)!=32 or len(dev)!=24:raise ValueError('GROUP_COUNT')
  t=normal_threshold(cal);y=np.asarray([labels[x['image']] for x in dev]);z=np.asarray([x['score'] for x in dev]);metrics.append({'class':cls,'seed':seed,'arm':arm,'fp':int(((y==0)&(z>t)).sum()),'fn':int(((y==1)&(z<=t)).sum()),'auroc':float(roc_auc_score(y,z)),'image_ap':float(average_precision_score(y,z)),'threshold':float(t)})
 patches=[]
 for r in sel['samples']:
  if r['role']!='development_query' or r['label']!='anomaly':continue
  token=hashlib.sha256(r['image'].encode()).hexdigest()[:16];gt=np.load(run/f'gt_{token}.npz')['occupancy'].ravel()>0
  for seed in cfg['config']['reference_seeds']:
   maps=np.load(run/r['class_name']/f'seed{seed}'/'k4'/f'{token}.npz')
   if not gt.any() or gt.all() or len(gt)!=len(maps['global_1nn']):raise ValueError('GT_UNIDENTIFIABLE')
   patches.append({'class':r['class_name'],'image':r['image'],'seed':seed,**{arm:float(average_precision_score(gt,maps[arm])) for arm in ARMS if arm!='rotation_score'}})
 if len(patches)!=144:raise ValueError('PATCH_COUNT')
 means={}
 for arm in ARMS:
  z=[m for m in metrics if m['arm']==arm]
  if len(z)!=12:raise ValueError('METRIC_COUNT')
  means[arm]={'fp_per_48':sum(x['fp'] for x in z)/3,'fn_per_48':sum(x['fn'] for x in z)/3,'macro_auroc':float(np.mean([x['auroc'] for x in z])),'macro_image_ap':float(np.mean([x['image_ap'] for x in z]))}
 ap=lambda arm:float(np.mean([x[arm] for x in patches]));c=means['source_consistency'];g=means['global_1nn'];sh=means['shuffled_source'];t=means['rotation_score'];classes=cfg['config']['classes'];improved=sum(sum(x['fn'] for x in metrics if x['class']==cl and x['arm']=='source_consistency')<sum(x['fn'] for x in metrics if x['class']==cl and x['arm']=='global_1nn') for cl in classes)
 gates={'fn_gain_vs_global':c['fn_per_48']<=g['fn_per_48']-1,'fp_vs_global':c['fp_per_48']<=g['fp_per_48']+1,'fn_gain_vs_misaligned':c['fn_per_48']<=sh['fn_per_48']-1,'fp_vs_misaligned':c['fp_per_48']<=sh['fp_per_48']+.5,'fn_vs_rotation':c['fn_per_48']<=t['fn_per_48']+1,'fp_vs_rotation':c['fp_per_48']<=t['fp_per_48']+1,'auroc_vs_rotation':c['macro_auroc']>=t['macro_auroc'],'grid_ap_vs_global':ap('source_consistency')>=ap('global_1nn'),'grid_ap_vs_misaligned':ap('source_consistency')>=ap('shuffled_source'),'two_classes_fn_improve':improved>=2}
 save_json(run/'analysis/metrics.json',metrics);save_json(run/'analysis/patch_metrics.json',patches);save_json(run/'analysis/summary.json',{'status':'SCREEN_QUALIFIED_FOR_FURTHER_STUDY' if all(gates.values()) else 'SCREEN_CRITERIA_NOT_MET','gates':gates,'means':means,'grid_ap':{arm:ap(arm) for arm in ARMS if arm!='rotation_score'},'replay_max_abs':replay,'classes_improved_fn':improved,'scope':'Exposed development images; 3 seeds reuse queries. The shuffled-grid control preserves each view source marginal but is a single deterministic shift, not a randomization test. Source IDs can be unstable near tied distances; only sampled queries undergo full FAISS index parity. Grid AP is not pixel AP/AUPRO. No independent confirmation or established novelty.'});print(json.dumps(json.loads((run/'analysis/summary.json').read_text()),indent=2))
if __name__=='__main__':main()
