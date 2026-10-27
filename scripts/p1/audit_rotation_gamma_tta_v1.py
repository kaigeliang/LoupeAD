"""Independent saved-view fusion, metrics and paired decision audit; no re-encoding."""
import argparse,collections,json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from common import ROOT,OUT,sha256,save_json
p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();run=a.run.resolve();scores=json.loads((run/'scores.json').read_text());views=json.loads((run/'view_scores.json').read_text());metrics=json.loads((run/'analysis/metrics.json').read_text());pairs=json.loads((run/'analysis/paired.json').read_text());summary=json.loads((run/'analysis/summary.json').read_text());labels={x['image']:int(x['label']=='anomaly') for x in json.loads((OUT/'selection_manifest.json').read_text())['samples']};G=(.9,1.,1.1);keys=lambda r:(r['image'],r['class_name'],r['role'],r['seed']);v=collections.defaultdict(dict);groups=collections.defaultdict(list)
for x in views:
 k=keys(x);q=(x['rotation_k'],x['gamma']);assert q not in v[k];v[k][q]=x['score']
maxfusion=0.
for x in scores:
 z=v[keys(x)];assert len(z)==12;f={'original':z[0,1.],'rotation':sum(z[k,1.] for k in range(4))/4,'brightness':sum(z[0,g] for g in G)/3,'combined':sum(z[k,g] for k in range(4) for g in G)/12}[x['arm']];maxfusion=max(maxfusion,abs(x['score']-f));groups[x['class_name'],x['seed'],x['arm']].append(x)
maxmetric=0.;decisions={}
for m in metrics:
 rs=groups[m['class'],m['seed'],m['arm']];cal=[x['score'] for x in rs if x['role']=='calibration'];dev=[x for x in rs if x['role']=='development_query'];assert len(cal)==32 and len(dev)==24;t=max(cal);y=np.array([labels[x['image']] for x in dev]);s=np.array([x['score'] for x in dev]);fp=int(((y==0)&(s>t)).sum());fn=int(((y==1)&(s<=t)).sum());assert fp==m['fp'] and fn==m['fn'];maxmetric=max(maxmetric,abs(t-m['threshold']),abs(roc_auc_score(y,s)-m['auroc']),abs(average_precision_score(y,s)-m['image_ap']),abs(fp/12-m['fpr']),abs(1-fn/12-m['recall']));decisions[m['class'],m['seed'],m['arm']]={r['image']:(labels[r['image']],r['score']>t) for r in dev}
by_metric={(m['class'],m['seed'],m['arm']):m for m in metrics}
for x in pairs:
 cm=by_metric[x['class'],x['seed'],'combined'];bm=by_metric[x['class'],x['seed'],x['combined_vs']]
 for f in ('fp','fn','recall','fpr','auroc','image_ap'):
  assert abs(x['delta_'+f]-(cm[f]-bm[f]))<1e-12
 c=decisions[x['class'],x['seed'],'combined'];b=decisions[x['class'],x['seed'],x['combined_vs']];assert c.keys()==b.keys();trans=collections.Counter()
 for im,(y,a) in c.items():
  y2,z=b[im];assert y==y2
  if a!=z:trans[('anomaly' if y else 'normal')+('_0_to_1' if a else '_1_to_0')]+=1
 assert dict(trans)==x['decision_transitions']
A={arm:{'fp':sum(x['fp'] for x in metrics if x['arm']==arm)/3,'fn':sum(x['fn'] for x in metrics if x['arm']==arm)/3,'auc':float(np.mean([x['auroc'] for x in metrics if x['arm']==arm])),'ap':float(np.mean([x['image_ap'] for x in metrics if x['arm']==arm]))} for arm in ('original','rotation','brightness','combined')};c=A['combined'];r=A['rotation'];b=A['brightness'];classes={x['class'] for x in metrics};improved=sum(sum(x['fn'] for x in metrics if x['class']==cl and x['arm']=='combined')<sum(x['fn'] for x in metrics if x['class']==cl and x['arm']=='rotation') for cl in classes);gates={'fn_gain_vs_rotation':c['fn']<=r['fn']-1,'fp_vs_rotation':c['fp']<=r['fp']+1,'fn_gain_vs_brightness':c['fn']<=b['fn']-1,'fp_vs_brightness':c['fp']<=b['fp']+1,'auroc_vs_rotation':c['auc']>=r['auc']-.005,'image_ap_vs_rotation':c['ap']>=r['ap']-.005,'two_classes_fn_improve_vs_rotation':improved>=2}
assert len(scores)==2688 and len(views)==8064 and len(metrics)==48 and len(pairs)==36 and maxfusion<1e-12 and maxmetric<1e-12 and gates==summary['gates'];assert summary['status']==('COMBINATION_SCREEN_QUALIFIED' if all(gates.values()) else 'COMBINATION_SCREEN_CRITERIA_NOT_MET')
save_json(run/'analysis/independent_audit.json',{'status':'PASS_SAVED_VIEW_AND_ARITHMETIC_ONLY','views':len(views),'fused_scores':len(scores),'metric_groups':len(metrics),'paired_groups':len(pairs),'gates':len(gates),'max_view_fusion_error':maxfusion,'max_metric_error':maxmetric,'summary_sha256':sha256(run/'analysis/summary.json'),'limitations':'Recalculates from saved view scores and labels; does not independently re-encode images, reconstruct view transforms, FAISS distances, foreground masks or labels.'});print('AUDIT_PASS',len(views),'view scores',len(metrics),'metric groups',len(pairs),'paired groups')
