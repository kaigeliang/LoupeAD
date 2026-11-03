"""Independent intervention geometry and score/gate audit."""
import argparse,collections,json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from common import ROOT,OUT,sha256,save_json
p=argparse.ArgumentParser();p.add_argument('run',type=Path);run=p.parse_args().run;selection=json.loads((OUT/'selection_manifest.json').read_text());labels={r['image']:r['label']=='anomaly' for r in selection['samples']};rows=json.loads((run/'scores.json').read_text());records=json.loads((run/'interventions.json').read_text());metrics=json.loads((run/'analysis/metrics.json').read_text());summary=json.loads((run/'analysis/summary.json').read_text());lookup={(r['class_name'],r['seed'],r['image'],r['arm']):r['score'] for r in rows};groups=collections.defaultdict(list)
for r in rows:groups[r['class_name'],r['seed'],r['arm']].append(r)
err=0.;zero=0
for r in records:
 cl,seed,path=r['class'],r['seed'],r['image'];qy,qx=r['query_token_yx'];h,w=r['query_grid_hw'];ry,rx=r['reference_token_yx'];rh,rw=r['reference_grid_hw'];assert 0<=qy<h and 0<=qx<w and 0<=ry<rh and 0<=rx<rw and r['wrong_token_yx']==[(ry+rh//2)%rh,(rx+rw//2)%rw] and r['reference_image'] in selection['classes'][cl]['references'][str(seed)]['4'];zero+=int(r['matched_changed_values']==0);b=r['base'];d=r['before'];a=r['matched_after'];wrong=r['wrong_after'];expected={'identity_1nn':b,'matched_response':b+max(d-a,0.),'wrong_response':b+max(d-wrong,0.),'response_only':max(d-a,0.),'top_score':d}
 for arm,v in expected.items():err=max(err,abs(lookup[cl,seed,path,arm]-v))
for m in metrics:
 rs=groups[m['class'],m['seed'],m['arm']];cal=[x['score'] for x in rs if x['role']=='calibration'];dev=[x for x in rs if x['role']=='development_query'];assert len(cal)==32 and len(dev)==24;t=max(cal);y=np.array([int(labels[x['image']]) for x in dev]);s=np.array([x['score'] for x in dev]);assert m['fp']==int(((y==0)&(s>t)).sum()) and m['fn']==int(((y==1)&(s<=t)).sum());err=max(err,abs(m['threshold']-t),abs(m['auroc']-float(roc_auc_score(y,s))),abs(m['ap']-float(average_precision_score(y,s))))
ARMS=('identity_1nn','matched_response','wrong_response','response_only','top_score','full8_1nn','tta_four');M={a:{'fp':sum(x['fp'] for x in metrics if x['arm']==a)/3,'fn':sum(x['fn'] for x in metrics if x['arm']==a)/3,'auc':float(np.mean([x['auroc'] for x in metrics if x['arm']==a])),'ap':float(np.mean([x['ap'] for x in metrics if x['arm']==a]))} for a in ARMS};c=M['matched_response'];b=M['identity_1nn'];w=M['wrong_response'];top=M['top_score'];full=M['full8_1nn'];t=M['tta_four'];classes={x['class'] for x in metrics};n=sum(sum(x['fn'] for x in metrics if x['class']==cl and x['arm']=='matched_response')<sum(x['fn'] for x in metrics if x['class']==cl and x['arm']=='identity_1nn') for cl in classes)
gates={'fn_vs_identity':c['fn']<=b['fn']-1,'fp_vs_identity':c['fp']<=b['fp']+1,'fn_vs_wrong':c['fn']<=w['fn']-1,'fp_vs_wrong':c['fp']<=w['fp']+.5,'fn_vs_top':c['fn']<=top['fn']+1,'fp_vs_top':c['fp']<=top['fp']+1,'auroc_vs_top':c['auc']>=top['auc'],'fn_vs_full8':c['fn']<=full['fn']+1,'fp_vs_full8':c['fp']<=full['fp']+1,'fn_vs_tta':c['fn']<=t['fn']+1,'fp_vs_tta':c['fp']<=t['fp']+1,'auroc_vs_identity':c['auc']>=b['auc'],'auroc_vs_wrong':c['auc']>=w['auc'],'ap_vs_identity':c['ap']>=b['ap'],'ap_vs_wrong':c['ap']>=w['ap'],'two_classes_fn_improve':n>=2}
assert len(rows)==4704 and len(metrics)==84 and len(records)==672 and err<1e-10 and gates==summary['gates'] and summary['status']==('SCREEN_QUALIFIED_FOR_FURTHER_STUDY' if all(gates.values()) else 'SCREEN_CRITERIA_NOT_MET')
# Recreate input tensor patch-change counts for two development queries per class and seed.
import cv2,torch
from PIL import Image
from torchvision import transforms
tr=transforms.Compose([transforms.Resize(448,interpolation=transforms.InterpolationMode.BICUBIC,antialias=True),transforms.ToTensor(),transforms.Normalize((.485,.456,.406),(.229,.224,.225))]);sample=[];seen=collections.defaultdict(int)
for r in records:
 key=(r['class'],r['seed'])
 if r['role']!='development_query' or seen[key]>=2:continue
 seen[key]+=1;sample.append(r)
for r in sample:
 def tensor(path):
  bgr=cv2.imread(str(ROOT/'data/visa_p1/raw'/path));return tr(Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)))
 q=tensor(r['image']);ref=tensor(r['reference_image']);qy,qx=r['query_token_yx'];ry,rx=r['reference_token_yx'];wy,wx=r['wrong_token_yx'];matched=q.clone();wrong=q.clone();matched[:,qy*14:(qy+1)*14,qx*14:(qx+1)*14]=ref[:,ry*14:(ry+1)*14,rx*14:(rx+1)*14];wrong[:,qy*14:(qy+1)*14,qx*14:(qx+1)*14]=ref[:,wy*14:(wy+1)*14,wx*14:(wx+1)*14]
 assert int(torch.count_nonzero(matched!=q))==r['matched_changed_values'] and int(torch.count_nonzero(wrong!=q))==r['wrong_changed_values']
assert len(sample)==24
save_json(run/'analysis/independent_audit.json',{'status':'PASS','score_rows':len(rows),'intervention_geometry_records':len(records),'sampled_pixel_reconstructions':len(sample),'zero_change_matched':zero,'metric_groups':len(metrics),'gate_checks':len(gates),'max_arithmetic_error':err,'summary_sha256':sha256(run/'analysis/summary.json'),'limitations':'Rebuilt selected input edits and all saved score arithmetic; did not independently re-encode, reconstruct the 1NN anchor selection, PCA masks or all 672 input edits.'});print('AUDIT_PASS',len(records),'records',len(sample),'sample edits',len(metrics),'metric groups')
