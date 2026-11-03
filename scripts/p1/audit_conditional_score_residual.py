"""Independent direct algebra and pairwise AUROC check of frozen fusion screen."""
import hashlib,json,math
from pathlib import Path
from common import ROOT,OUT,save_json,sha256
from audit_depth_screen import auc_binary
import numpy as np
run=ROOT/'research/outputs/conditional_score_residual_v1/attempt01';old=ROOT/'research/outputs/noise_head_engineering_v2/attempt02/source/runs/attempt02';src=json.loads((old/'scores.json').read_text());new=json.loads((run/'scores.json').read_text());fits=json.loads((run/'normal_fit.json').read_text());metrics=json.loads((run/'metrics.json').read_text());summary=json.loads((run/'summary.json').read_text());labels={x['image']:x['label']=='anomaly' for x in json.loads((OUT/'selection_manifest.json').read_text())['samples']};keys={(r['class_name'],r['seed'],r['image'],r['arm']):r['score'] for r in src};val={(r['class'],r['seed'],r['image'],r['arm']):r['score'] for r in new};errors=[]
if len(new)!=5376 or len(val)!=len(new) or len(metrics)!=96 or len(fits)!=12:raise ValueError('COUNT_OR_DUPLICATE')
for f in fits:
 cls=f['class'];seed=f['seed'];ims=f['fit_images'];mu=f['mean'];std=f['std']; train=[[(keys[(cls,seed,im,a)]-mu[j])/std[j] for j,a in enumerate(('baseline','mlp','rotation_control'))] for im in ims];x=[t[0] for t in train];y=[t[1] for t in train];b=sum(a*c for a,c in zip(x,y))/(sum(a*a for a in x)+1);bs=sum(x[i]*y[(i-1)%16] for i in range(16))/(sum(a*a for a in x)+1)
 errors.extend([abs(b-f['beta']),abs(bs-f['beta_shuffled'])]);rr=[v-b*u for u,v in zip(x,y)];ss=[v-bs*u for u,v in zip(x,y)];mean=lambda v:sum(v)/len(v);sd=lambda v:math.sqrt(mean([(z-mean(v))**2 for z in v]));errors.extend([abs(mean(rr)-f['residual_mean']),abs(sd(rr)-f['residual_std']),abs(mean(ss)-f['shuffled_mean']),abs(sd(ss)-f['shuffled_std'])])
 images={r['image'] for r in new if r['class']==cls and r['seed']==seed}
 for im in images:
  z=[(keys[(cls,seed,im,a)]-mu[j])/std[j] for j,a in enumerate(('baseline','mlp','rotation_control'))];u,v,t=z;r=(v-b*u-mean(rr))/sd(rr);s=(v-bs*u-mean(ss))/sd(ss);expected={'baseline':u,'head':v,'rotation':t,'max':max(u,v),'mean':(u+v)/2,'residual':r,'conditional':max(u,r),'shuffled':max(u,s)}
  for arm,x in expected.items():errors.append(abs(x-val[(cls,seed,im,arm)]))
for m in metrics:
 g=[r for r in new if r['class']==m['class'] and r['seed']==m['seed'] and r['arm']==m['arm']];dev=[r for r in g if r['role']=='development_query'];cal=[r['score'] for r in g if r['role']=='calibration'];y=np.array([labels[r['image']] for r in dev]);v=np.array([r['score'] for r in dev]);t=max(cal);pred=v>t;errors.extend([abs(t-m['threshold']),abs(auc_binary(y,v)-m['auroc']),abs(int(pred[~y].sum())-m['fp']),abs(int((~pred[y]).sum())-m['fn'])])
arms=('baseline','head','rotation','max','mean','residual','conditional','shuffled'); fp={a:sum(m['fp'] for m in metrics if m['arm']==a)/3 for a in arms};fn={a:sum(m['fn'] for m in metrics if m['arm']==a)/3 for a in arms};au={a:sum(m['auroc'] for m in metrics if m['arm']==a)/12 for a in arms}
for a in arms:errors.extend([abs(fp[a]-summary['mean_fp_per_48'][a]),abs(fn[a]-summary['mean_fn_per_48'][a]),abs(au[a]-summary['macro_auroc'][a])])
d={}
for c in ('pcb1','macaroni1','capsules','cashew'):
 g=[m for m in metrics if m['class']==c];d[c]=sum(m['fn'] for m in g if m['arm']=='conditional')/3-sum(m['fn'] for m in g if m['arm']=='baseline')/3
qual=fn['conditional']<=fn['baseline']-1 and fp['conditional']<=fp['baseline']+2 and au['conditional']>=au['baseline']-.02 and max(d.values())<=3 and all(fn['conditional']<=fn[a]+1 and fp['conditional']<=fp[a]+1 for a in ('max','shuffled')) and (fn['conditional']<=fn['shuffled']-.5 or fp['conditional']<=fp['shuffled']-.5)
if max(errors)>1e-10 or summary['status']!=('SCREEN_CONTINUE_ONLY' if qual else 'SCREEN_CRITERIA_NOT_MET'):raise ValueError('AUDIT_FAIL')
out={'status':'PASS','score_groups':len(new),'normal_fit_groups':len(fits),'metric_groups':len(metrics),'max_absolute_error':max(errors),'auditor_sha256':sha256(__file__),'scope':'Independent scalar arithmetic and pairwise AUROC from sealed source scores. Does not reproduce original encoder, head training, original data or confirm independent generalization.'};save_json(run/'independent_audit.json',out);print(json.dumps(out,indent=2))
