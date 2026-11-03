"""Analyze frozen image-level texture screen only after scoring seal."""
import collections,json,sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from common import ROOT,OUT,sha256,save_json
p=json.loads((ROOT/'research/outputs/lbp_complement_screen_v1/protocol.json').read_text());out=Path(sys.argv[1]);seal=json.loads((out/'seal.json').read_text())
if sha256(__file__)!=p['analyzer_sha256'] or seal['protocol_sha256']!=sha256(ROOT/'research/outputs/lbp_complement_screen_v1/protocol.json'):raise ValueError('ANALYZER_PROTOCOL_PIN')
for f,k in [('scores.json','scores_sha256'),('descriptors.npz','descriptors_sha256'),('patch_distances.npz','distances_sha256'),('fit_receipt.json','fit_sha256')]:
 if sha256(out/f)!=seal[k]:raise ValueError('SEALED_HASH:'+f)
rows=json.loads((out/'scores.json').read_text());sel=json.loads((OUT/'selection_manifest.json').read_text());labels={r['image']:r['label']=='anomaly' for r in sel['samples']};groups=collections.defaultdict(list)
for r in rows:groups[r['class'],r['seed'],r['arm']].append(r)
metrics=[]
for (cls,seed,arm),xs in sorted(groups.items()):
 cal=[r['score'] for r in xs if r['role']=='calibration'];dev=[r for r in xs if r['role']=='development_query']
 if len(cal)!=16 or len(dev)!=24:raise ValueError('GROUP_SIZE')
 t=max(cal);y=np.asarray([int(labels[r['image']]) for r in dev]);scores=np.asarray([r['score'] for r in dev]);metrics.append({'class':cls,'seed':seed,'arm':arm,'threshold':t,'fp':int(((y==0)&(scores>t)).sum()),'fn':int(((y==1)&(scores<=t)).sum()),'auroc':float(roc_auc_score(y,scores)),'ap':float(average_precision_score(y,scores))})
# Prior four-view 32-normal calibration baseline is separately recomputed from sealed old scores.
old=json.loads((ROOT/'research/outputs/query_rotation_screen_v1/attempt01/scores.json').read_text())
for cls in p['classes']:
 for seed in p['seeds']:
  xs=[r for r in old if r['class_name']==cls and r['seed']==seed and r['arm']=='score_mean'];cal=[r['score'] for r in xs if r['role']=='calibration'];dev=[r for r in xs if r['role']=='development_query'];t=max(cal);y=np.asarray([int(labels[r['image']]) for r in dev]);scores=np.asarray([r['score'] for r in dev]);metrics.append({'class':cls,'seed':seed,'arm':'rotation32','threshold':t,'fp':int(((y==0)&(scores>t)).sum()),'fn':int(((y==1)&(scores<=t)).sum()),'auroc':float(roc_auc_score(y,scores)),'ap':float(average_precision_score(y,scores))})
if len(rows)!=3360 or len(metrics)!=72:raise ValueError('RESULT_COUNT')
M={a:{'fp':sum(x['fp'] for x in metrics if x['arm']==a)/3,'fn':sum(x['fn'] for x in metrics if x['arm']==a)/3,'auroc':float(np.mean([x['auroc'] for x in metrics if x['arm']==a])),'ap':float(np.mean([x['ap'] for x in metrics if x['arm']==a]))} for a in ('rotation','texture','max_fusion','mean_fusion','mismatch_max','rotation32')}
c=M['max_fusion'];r=M['rotation'];sh=M['mismatch_max'];full=M['rotation32'];avg=M['mean_fusion'];n=sum(sum(x['fn'] for x in metrics if x['class']==cl and x['arm']=='max_fusion')<sum(x['fn'] for x in metrics if x['class']==cl and x['arm']=='rotation') for cl in p['classes'])
gates={'fn_vs_rotation':c['fn']<=r['fn']-1,'fp_vs_rotation':c['fp']<=r['fp']+1,'fn_vs_mismatch':c['fn']<=sh['fn']-1,'fp_vs_mismatch':c['fp']<=sh['fp']+.5,'fn_vs_rotation32':c['fn']<=full['fn']+1,'fp_vs_rotation32':c['fp']<=full['fp']+1,'fn_vs_mean':c['fn']<=avg['fn']+1,'fp_vs_mean':c['fp']<=avg['fp']+1,'auroc_vs_rotation':c['auroc']>=r['auroc'],'ap_vs_rotation':c['ap']>=r['ap'],'two_classes_fn_improve':n>=2}
save_json(out/'analysis/metrics.json',metrics);save_json(out/'analysis/summary.json',{'status':'SCREEN_QUALIFIED_FOR_FURTHER_STUDY' if all(gates.values()) else 'SCREEN_CRITERIA_NOT_MET','gates':gates,'means':M,'classes_with_fn_improvement':n,'scope':'Image-level development only; no pixel localization, small-defect protection, independence, novelty or causal conclusion. Mispaired control shifts scores within a role and class; it is not a randomization test.'});print(json.dumps(json.loads((out/'analysis/summary.json').read_text()),indent=2))
