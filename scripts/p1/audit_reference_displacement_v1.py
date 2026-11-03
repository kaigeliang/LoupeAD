"""Independent brute-force saved correspondence geometry and metrics audit."""
import argparse,collections,hashlib,json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from common import OUT,sha256,save_json
A=('identity_1nn','displacement','shuffled_displacement','source_switch','displacement_only');ALL=A+('full8_1nn','tta_four')
p=argparse.ArgumentParser();p.add_argument('run',type=Path);run=p.parse_args().run;labels={r['image']:r['label']=='anomaly' for r in json.loads((OUT/'selection_manifest.json').read_text())['samples']};rows=json.loads((run/'scores.json').read_text());metrics=json.loads((run/'analysis/metrics.json').read_text());patch=json.loads((run/'analysis/patch_metrics.json').read_text());summary=json.loads((run/'analysis/summary.json').read_text());groups=collections.defaultdict(list)
for r in rows:groups[r['class_name'],r['seed'],r['arm']].append(r)
err=0.;geomerr=0.;maperr=0.;aperr=0.
for v in metrics:
 rs=groups[v['class'],v['seed'],v['arm']];cal=[x['score'] for x in rs if x['role']=='calibration'];dev=[x for x in rs if x['role']=='development_query'];assert len(cal)==32 and len(dev)==24;t=max(cal);y=np.array([int(labels[x['image']]) for x in dev]);s=np.array([x['score'] for x in dev]);assert v['fp']==int(((y==0)&(s>t)).sum()) and v['fn']==int(((y==1)&(s<=t)).sum());err=max(err,abs(v['threshold']-t),abs(v['auroc']-float(roc_auc_score(y,s))))
for rec in patch:
 token=hashlib.sha256(rec['image'].encode()).hexdigest()[:16];gt=np.load(run/f'gt_{token}.npz')['occupancy'].ravel()>0;m=np.load(run/rec['class']/f"seed{rec['seed']}"/'k4'/f'{token}.npz');h,w=json.loads((run/f'geometry_{token}.json').read_text())['grid_hw'];idx=m['indices'];src=m['source'];grids=m['ref_grids'];d=m['forward_raw'];keep=m['keep_mask'];R=[];S=[]
 for i in range(h*w):
  y,x=divmod(i,w);k=int(src[i]);rw=int(grids[k,1]);cy,cx=divmod(int(idx[k,i]),rw);v=[];sw=[]
  for dy,dx in ((-1,0),(1,0),(0,-1),(0,1)):
   ny,nx=y+dy,x+dx
   if 0<=ny<h and 0<=nx<w:
    j=ny*w+nx;yy,xx=divmod(int(idx[k,j]),rw);v.append(min(((yy-cy-dy)**2+(xx-cx-dx)**2)**.5/4.,1.));sw.append(int(src[j]!=k))
  R.append(sum(v)/len(v));S.append(sum(sw)/len(sw))
 R=np.asarray(R,dtype=np.float32);S=np.asarray(S,dtype=np.float32);geomerr=max(geomerr,float(np.max(np.abs(R-m['relation']))),float(np.max(np.abs(S-m['source_switch_raw']))));shift=np.roll(R.reshape(h,w),(h//2,w//2),axis=(0,1)).ravel();exp={'identity_1nn':d,'displacement':d*(1+.5*R),'shuffled_displacement':d*(1+.5*shift),'source_switch':d*(1+.5*S),'displacement_only':R}
 for arm in A:maperr=max(maperr,float(np.max(np.abs(np.where(keep,exp[arm],0)-m[arm]))));aperr=max(aperr,abs(rec[arm]-float(average_precision_score(gt,m[arm]))))
assert len(metrics)==84 and len(patch)==144 and len(rows)==4704 and err<1e-10 and aperr<1e-10 and geomerr<1e-6 and maperr<2e-6
M={a:{'fp':sum(x['fp'] for x in metrics if x['arm']==a)/3,'fn':sum(x['fn'] for x in metrics if x['arm']==a)/3,'auc':float(np.mean([x['auroc'] for x in metrics if x['arm']==a]))} for a in ALL};Q={a:float(np.mean([x[a] for x in patch])) for a in A};c=M['displacement'];b=M['identity_1nn'];s=M['shuffled_displacement'];sw=M['source_switch'];f=M['full8_1nn'];t=M['tta_four'];classes={x['class'] for x in metrics};n=sum(sum(x['fn'] for x in metrics if x['class']==cl and x['arm']=='displacement')<sum(x['fn'] for x in metrics if x['class']==cl and x['arm']=='identity_1nn') for cl in classes)
gates={'fn_vs_identity':c['fn']<=b['fn']-1,'fp_vs_identity':c['fp']<=b['fp']+1,'fn_vs_shifted':c['fn']<=s['fn']-1,'fp_vs_shifted':c['fp']<=s['fp']+.5,'fn_vs_switch':c['fn']<=sw['fn']+1,'fp_vs_switch':c['fp']<=sw['fp']+1,'fn_vs_full8':c['fn']<=f['fn']+1,'fp_vs_full8':c['fp']<=f['fp']+1,'fn_vs_tta':c['fn']<=t['fn']+1,'fp_vs_tta':c['fp']<=t['fp']+1,'auroc_vs_identity':c['auc']>=b['auc'],'grid_ap_vs_identity':Q['displacement']>=Q['identity_1nn'],'grid_ap_vs_shifted':Q['displacement']>=Q['shuffled_displacement'],'grid_ap_vs_switch':Q['displacement']>=Q['source_switch'],'two_classes_fn_improve':n>=2}
assert gates==summary['gates'] and summary['status']==('SCREEN_QUALIFIED_FOR_FURTHER_STUDY' if all(gates.values()) else 'SCREEN_CRITERIA_NOT_MET')
save_json(run/'analysis/independent_audit.json',{'status':'PASS','score_rows':len(rows),'metric_groups':len(metrics),'anomaly_map_groups':len(patch),'gate_checks':len(gates),'max_metric_error':err,'max_grid_ap_error':aperr,'max_saved_map_formula_error':maperr,'max_geometry_error':geomerr,'summary_sha256':sha256(run/'analysis/summary.json'),'limitations':'Brute force reconstructed relations and saved map algebra from recorded nearest indices, plus metrics. Did not independently reconstruct reference features, nearest searches, query PCA masks, GT occupancy or encoder outputs.'});print('AUDIT_PASS',len(metrics),'metrics',len(patch),'maps',len(gates),'gates')
