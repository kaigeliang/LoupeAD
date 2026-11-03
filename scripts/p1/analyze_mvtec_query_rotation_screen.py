"""Post-seal fixed MVTec development image-score evaluation."""
import argparse,collections,json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from common import ROOT,save_json,sha256

ARMS=('single','score_mean','aligned_mean')
def main():
 p=argparse.ArgumentParser();p.add_argument('run',type=Path);args=p.parse_args();run=args.run.resolve()
 planpath=ROOT/'research/outputs/mvtec_query_rotation_screen_v1/protocol.json';plan=json.loads(planpath.read_text())
 if sha256(__file__)!=plan['analyzer_sha256']:raise ValueError('ANALYZER_HASH_MISMATCH')
 for n,h in plan['input_sha256'].items():
  if sha256(ROOT/n)!=h:raise ValueError('INPUT_HASH_MISMATCH')
 done=json.loads((run/'completion.json').read_text());seal=json.loads((run/'scoring_seal.json').read_text());cfg=json.loads((run/'run_config.json').read_text())
 if done['forward_images']!=1056 or done['score_rows']!=1584 or done['distance_checks']!=48 or cfg['protocol_sha256']!=sha256(planpath) or seal['scores_sha256']!=sha256(run/'scores.json') or seal['development_gt_masks_read'] or seal['development_labels_used_in_scoring']:raise ValueError('INCOMPLETE_OR_UNSEALED')
 rows=json.loads((run/'scores.json').read_text());selection=json.loads((ROOT/plan['selection_path']).read_text());labels={x['image']:bool(x['label']) for x in selection['samples']};groups=collections.defaultdict(list)
 for r in rows:groups[(r['class_name'],r['seed'],r['arm'])].append(r)
 metrics=[];predictions={}
 for (cls,seed,arm),g in sorted(groups.items()):
  cal=sorted(r['score'] for r in g if r['role']=='calibration');dev=[r for r in g if r['role']=='development_query']
  if len(cal)!=20 or len(dev)!=24:raise ValueError('GROUP_SIZE_MISMATCH')
  y=np.array([labels[r['image']] for r in dev]);s=np.array([r['score'] for r in dev]);pred=s>cal[-1]
  metrics.append({'class':cls,'seed':seed,'arm':arm,'auroc':float(roc_auc_score(y,s)),'ap':float(average_precision_score(y,s)),
                  'fp':int(pred[~y].sum()),'fn':int((~pred[y]).sum()),'threshold':float(cal[-1])})
  predictions[(cls,seed,arm)]={r['image']:bool(v) for r,v in zip(dev,pred)}
 classes=list(selection['classes']);deltas={};transitions={}
 for cls in classes:
  subset=[r for r in metrics if r['class']==cls];avg=lambda arm,k:float(np.mean([r[k] for r in subset if r['arm']==arm]))
  deltas[cls]={k:avg('score_mean',k)-avg('single',k) for k in ('auroc','ap','fp','fn')}
  n=collections.Counter()
  for seed in (17,29,43):
   a=predictions[(cls,seed,'single')];b=predictions[(cls,seed,'score_mean')]
   if a.keys()!=b.keys():raise ValueError('PAIRED_IDS_MISMATCH')
   for image in a:
    y=labels[image];n.update({'rescued_fn':int(y and not a[image] and b[image]),'lost_tp':int(y and a[image] and not b[image]),
                              'new_fp':int(not y and not a[image] and b[image]),'removed_fp':int(not y and a[image] and not b[image])})
  transitions[cls]={k:n[k]/3 for k in ('rescued_fn','lost_tp','new_fp','removed_fp')}
 total=lambda arm,k:sum(x[k] for x in metrics if x['arm']==arm)/3
 fp={a:total(a,'fp') for a in ARMS};fn={a:total(a,'fn') for a in ARMS};auc={a:float(np.mean([x['auroc'] for x in metrics if x['arm']==a])) for a in ARMS}
 good=(fn['score_mean']<=fn['single']-4/3 and fp['score_mean']<=fp['single']+1 and auc['score_mean']>=auc['single'] and
       max(x['fn'] for x in deltas.values())<=3 and sum(x['fn']<0 for x in deltas.values())>=2)
 summary={'status':'SCREEN_QUALIFIED_FOR_FURTHER_STUDY' if good else 'SCREEN_CRITERIA_NOT_MET','class_deltas':deltas,'paired_transitions_per_class':transitions,
          'mean_fp_per_48':fp,'mean_fn_per_48':fn,'macro_auroc':auc,
          'scope':'MVTec historical-exposure development only; four classes selected by fixed metadata hash, 12 normals and 12 anomalies per class; 3 seeds reuse images. 20-normal max threshold. No pixel/localization evidence, independent confirmation, or significance claim.'}
 if (run/'analysis').exists():raise ValueError('ANALYSIS_ALREADY_EXISTS')
 save_json(run/'analysis/metrics.json',metrics);save_json(run/'analysis/summary.json',summary);print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
