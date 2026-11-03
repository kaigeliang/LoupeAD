"""Apply the fixed development screening gate after scoring seal and GT decode."""
import argparse,collections,hashlib,json
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score
from common import ROOT,OUT,sha256,save_json
from analyze_diagnostic import normal_threshold
P=ROOT/'research/outputs/anchor_edge_screen_v1/protocol.json'
ARMS=('global_1nn','neighbor_mean','anchor_relation','shuffled_relation','relation_only')
def main():
 p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();run=a.run.resolve();protocol=json.loads(P.read_text());prior=ROOT/'research/outputs/query_rotation_screen_v1/attempt01/scores.json'
 if sha256(__file__)!=protocol['analyzer_sha256'] or sha256(prior)!=protocol['previous_tta_scores_sha256']:raise ValueError('ANALYSIS_PIN')
 done=json.loads((run/'completion.json').read_text());seal=json.loads((run/'scoring_seal.json').read_text());cfg=json.loads((run/'run_config.json').read_text());rows=json.loads((run/'scores.json').read_text());checks=json.loads((run/'parity.json').read_text())['distance_checks']
 if done['forward_images']!=600 or done['score_rows']!=3360 or len(rows)!=3360 or len(checks)!=36 or any(x['max_abs']>2e-5 for x in checks) or sha256(run/'scores.json')!=seal['scores_sha256'] or cfg['protocol_sha256']!=sha256(P):raise ValueError('RUN_SEAL_OR_PARITY')
 old=json.loads(prior.read_text());key=lambda r:(r['image'],r['class_name'],r['role'],r['seed'],r['k']);o={key(r):r['score'] for r in old if r['arm']=='global_1nn'};n={key(r):r['score'] for r in rows if r['arm']=='global_1nn'}
 if len(o)!=672 or o.keys()!=n.keys():raise ValueError('BASELINE_IDENTITY')
 err=max(abs(o[k]-n[k]) for k in o)
 if err>2e-5:raise ValueError('BASELINE_REPLAY')
 for r in old:
  if r['arm']=='score_mean':rows.append({**r,'arm':'tta_four'})
 selection=json.loads((OUT/'selection_manifest.json').read_text());labels={r['image']:int(r['label']=='anomaly') for r in selection['samples']};group=collections.defaultdict(list)
 for r in rows:group[r['class_name'],r['seed'],r['arm']].append(r)
 metrics=[]
 for (cls,seed,arm),rs in sorted(group.items()):
  cal=[r['score'] for r in rs if r['role']=='calibration'];dev=[r for r in rs if r['role']=='development_query']
  if len(cal)!=32 or len(dev)!=24:raise ValueError('GROUP_SIZE')
  t=normal_threshold(cal);y=np.asarray([labels[r['image']] for r in dev]);v=np.asarray([r['score'] for r in dev]);metrics.append({'class':cls,'seed':seed,'arm':arm,'fp':int(((y==0)&(v>t)).sum()),'fn':int(((y==1)&(v<=t)).sum()),'auroc':float(roc_auc_score(y,v)),'threshold':float(t)})
 patches=[]
 for row in selection['samples']:
  if row['role']!='development_query' or row['label']!='anomaly':continue
  token=hashlib.sha256(row['image'].encode()).hexdigest()[:16];gt=np.load(run/f'gt_{token}.npz')['occupancy'].ravel()>0
  for seed in cfg['config']['reference_seeds']:
   maps=np.load(run/row['class_name']/f'seed{seed}'/'k4'/f'{token}.npz')
   if not gt.any() or gt.all() or len(gt)!=len(maps['global_1nn']):raise ValueError('GT_UNIDENTIFIABLE')
   patches.append({'class':row['class_name'],'image':row['image'],'seed':seed,**{arm:float(average_precision_score(gt,maps[arm])) for arm in ARMS}})
 if len(patches)!=144:raise ValueError('GT_GROUP_COUNT')
 classes=cfg['config']['classes'];seeds=cfg['config']['reference_seeds'];means={}
 for arm in ARMS+('tta_four',):
  group_arm=[m for m in metrics if m['arm']==arm]
  if len(group_arm)!=12:raise ValueError('METRIC_GROUP_COUNT')
  means[arm]={'fp_per_48':float(sum(x['fp'] for x in group_arm)/3),'fn_per_48':float(sum(x['fn'] for x in group_arm)/3),'macro_auroc':float(np.mean([x['auroc'] for x in group_arm]))}
 def ap(arm):return float(np.mean([x[arm] for x in patches]))
 c=means['anchor_relation'];g=means['global_1nn'];sh=means['shuffled_relation'];neighbor=means['neighbor_mean'];tta=means['tta_four']
 improvements=sum(sum(x['fn'] for x in metrics if x['class']==cl and x['arm']=='anchor_relation')<sum(x['fn'] for x in metrics if x['class']==cl and x['arm']=='global_1nn') for cl in classes)
 gates={'fn_gain_vs_global':c['fn_per_48']<=g['fn_per_48']-1,'fp_vs_global':c['fp_per_48']<=g['fp_per_48']+1,'fn_gain_vs_shuffle':c['fn_per_48']<=sh['fn_per_48']-1,'fp_vs_shuffle':c['fp_per_48']<=sh['fp_per_48']+.5,'fn_vs_neighbor':c['fn_per_48']<=neighbor['fn_per_48']+1,'fp_vs_neighbor':c['fp_per_48']<=neighbor['fp_per_48']+1,'fn_vs_tta':c['fn_per_48']<=tta['fn_per_48']+1,'fp_vs_tta':c['fp_per_48']<=tta['fp_per_48']+1,'auroc_vs_global':c['macro_auroc']>=g['macro_auroc'],'grid_ap_vs_global':ap('anchor_relation')>=ap('global_1nn'),'grid_ap_vs_shuffle':ap('anchor_relation')>=ap('shuffled_relation'),'two_classes_fn_improve':improvements>=2}
 save_json(run/'analysis/metrics.json',metrics);save_json(run/'analysis/patch_metrics.json',patches);save_json(run/'analysis/summary.json',{'status':'SCREEN_QUALIFIED_FOR_FURTHER_STUDY' if all(gates.values()) else 'SCREEN_CRITERIA_NOT_MET','gates':gates,'mean_metrics':means,'grid_ap':{arm:ap(arm) for arm in ARMS},'baseline_replay_rows':len(n),'baseline_max_abs_error':err,'classes_with_fn_improvement':improvements,'scope':'Development-only, exposed prior samples. 3 seeds share images. Grid-cell AP is not pixel AP/AUPRO or small-defect protection. Direction shuffle is one deterministic relation control; no independent confirmation.'});print(json.dumps(json.loads((run/'analysis/summary.json').read_text()),indent=2))
if __name__=='__main__':main()
