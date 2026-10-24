"""Evaluate one sealed joint candidate, including per-image small-defect losses."""
import sys,csv,gzip
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.joint_calibration.core import *
from sklearn.metrics import roc_auc_score,average_precision_score
from statistics import mean

def main():
 freeze_check();normal=B/'normal01';receipt=read(normal/'receipt.json');assert receipt['status']=='NORMAL_MODEL_AND_THRESHOLDS_SEALED'
 for n,h in receipt['artifacts'].items():assert sha(normal/n)==h
 out=B/'evaluation01';assert not out.exists();out.mkdir();models=read(normal/'models.json');tau=read(normal/'thresholds.json');params=read(CM/'parameters/primary.json')
 rows=[r for r in gz(AF/'scores.json.gz') if r['role']=='test'];truth={r['image']:int(r['label']) for r in read(ROOT/'research/outputs/course_p1p2/manifest.json')['samples'] if r['role']=='test'}
 with gzip.open(AF/'components.csv.gz','rt') as f:comp={(r['class_name'],int(r['seed']),r['condition'],r['image'],r['arm']):r for r in csv.DictReader(f)}
 oldtau=read(OUT/'thresholds02/thresholds.json');oldmetrics=list(csv.DictReader((OUT/'evaluation03/metrics.csv').open()));oldraw={(r['configuration'],r['image']):r for r in gz(ROOT/'research/outputs/course_p3_readout_v1/scalar_features.json.gz') if r['role']=='test'}
 predictions=[];parity=0
 for r in rows:
  cls,seed,cond,i=r['class_name'],r['seed'],r['condition'],r['image'];key=f'{cls}_{seed}';p=params[f'ad_common448_k4_s{seed}'][cls];values={}
  for e in ('AC','AD'):
   g=r['scores'][e];l=r[e.lower()+'_map_max'];v=vector(g,l,p['experts'][e]);values[e]=predict(v,models[key][e])
   if cond=='clean':
    cfg='ac_common448' if e=='AC' else f'ad_common448_k4_s{seed}';orig=oldraw[cfg,i]
    assert abs(orig['global_score']-g)<2e-5 and abs(orig['local_max']-l)<2e-5;parity+=2
  value=mean(values.values());c=comp.get((cls,seed,cond,i,'Amulti'),{});small=int(c.get('small_regions',0));sh=int(c.get('small_hits',0));hit=int(c.get('gt_any_hit',0));hits=int(c.get('hits',0))
  pred=dict(JOINT203=int(value>tau[key]),EA203=int(r['scores']['E_mean']>oldtau[key]['E_mean']['n203_rank196']),EA50=int(r['scores']['E_mean']>oldtau[key]['E_mean']['n50_rank49']),AD203=int(r['scores']['AD_P']>oldtau[key]['AD_P']['n203_rank196']),AD50=int(r['scores']['AD_P']>oldtau[key]['AD_P']['n50_rank49']))
  predictions.append(dict(class_name=cls,seed=seed,condition=cond,image=i,label=truth[i],score=value,threshold=tau[key],small_regions=small,small_hits=sh,any_hit=hit,hits=hits,**pred))
 metrics=[];losses=[];protect=[]
 for cls in sorted({r['class_name'] for r in rows}):
  for seed in SEEDS:
   for cond in CONDITIONS:
    rr=[r for r in predictions if (r['class_name'],r['seed'],r['condition'])==(cls,seed,cond)];y=np.array([r['label'] for r in rr],bool);pn=np.array([r['JOINT203'] for r in rr],bool);val=np.array([r['score'] for r in rr]);small=np.array([r['small_regions']>0 for r in rr]);nh=sum(r['small_hits']*r['JOINT203'] for r in rr)
    metrics.append(dict(class_name=cls,seed=seed,condition=cond,variant='JOINT203',recall=float(pn[y].mean()),fpr=float(pn[~y].mean()),FP=int(pn[~y].sum()),FN=int((~pn[y]).sum()),image_auroc=roc_auc_score(y,val),image_ap=average_precision_score(y,val),joint_tp=sum(r['JOINT203']*r['any_hit'] for r in rr),joint_components=sum(r['JOINT203']*r['hits'] for r in rr),small_image_recall=float(pn[small].mean()) if small.any() else None,small_joint_hits=nh,small_regions=sum(r['small_regions'] for r in rr)))
    for base in ('EA50','EA203','AD50','AD203'):
     pb=np.array([r[base] for r in rr],bool);old=next(r for r in oldmetrics if r['class_name']==cls and int(r['seed'])==seed and r['condition']==cond and r['variant']==base)
     assert int(pb[~y].sum())==int(old['FP']) and int((~pb[y]).sum())==int(old['FN'])
     if base.startswith('EA'):
      protect.append(dict(class_name=cls,seed=seed,condition=cond,baseline=base,recall_delta=float(pn[y].mean()-pb[y].mean()),fpr_delta=float(pn[~y].mean()-pb[~y].mean()),small_joint_hits_delta=nh-sum(r['small_hits']*r[base] for r in rr),newly_lost_small_images=sum(r['small_regions']>0 and r[base] and not r['JOINT203'] for r in rr)))
      for r in rr:
       if r['label'] and r[base] and not r['JOINT203']:losses.append(dict(baseline=base,**r))
 macro=[];gates=[]
 for cond in CONDITIONS:
  rr=[r for r in metrics if r['condition']==cond];m=dict(condition=cond,variant='JOINT203',**{k:mean(r[k] for r in rr) for k in ('recall','fpr','image_auroc','image_ap')},**{k:sum(r[k] for r in rr) for k in ('FP','FN','joint_tp','joint_components','small_joint_hits','small_regions')});macro.append(m)
  for base in ('EA203','EA50','AD203','AD50'):
   rr=[r for r in oldmetrics if r['condition']==cond and r['variant']==base];bm={k:(sum(float(r[k]) for r in rr) if k in ('FP','FN','joint_tp','joint_components') else mean(float(r[k]) for r in rr)) for k in ('recall','fpr','image_auroc','image_ap','FP','FN','joint_tp','joint_components')}
   checks={k:bool(m[k]<=v+1e-12 if k in ('fpr','FP','FN') else m[k]>=v-1e-12) for k,v in bm.items()};gates.append(dict(condition=cond,baseline=base,checks=checks,PASS=all(checks.values())))
 # Paired original-image bootstrap, shared seeds; these are development intervals.
 intervals=[]
 for base in ('EA203','EA50'):
  boot={c:{k:np.zeros(2000) for k in ('recall','fpr')} for c in CONDITIONS}
  for cls in sorted({r['class_name'] for r in predictions}):
   ids=sorted({r['image'] for r in predictions if r['class_name']==cls});idx={(r['seed'],r['condition'],r['image']):r for r in predictions if r['class_name']==cls};y=np.array([truth[i] for i in ids],bool);rng=np.random.default_rng(int(hashlib.sha256(('joint-v1|'+cls).encode()).hexdigest()[:8],16));draws={v:rng.choice(np.flatnonzero(y==v),(2000,int((y==v).sum()))) for v in (True,False)}
   for cond in CONDITIONS:
    delta=np.mean([[idx[s,cond,i]['JOINT203']-idx[s,cond,i][base] for i in ids] for s in SEEDS],0)
    for k,v in [('recall',True),('fpr',False)]:boot[cond][k]+=delta[draws[v]].mean(1)/6
  for cond,mm in boot.items():
   for k,v in mm.items():lo,hi=np.quantile(v,[.025,.975]);intervals.append(dict(baseline=base,condition=cond,metric=k,low95=lo,high95=hi))
 for name,rr in [('predictions',predictions),('metrics',metrics),('macro',macro),('protection',protect),('new_misses',losses),('intervals',intervals)]:
  if rr:table(out/(name+'.csv'),rr)
 smallpass=all(r['newly_lost_small_images']==0 and r['small_joint_hits_delta']>=0 for r in protect);capspass=all(mean(r['recall_delta'] for r in protect if r['class_name']=='capsules' and r['condition']==c and r['baseline']=='EA203')>=-1e-12 for c in CONDITIONS);classpass=all(r['recall_delta']>=-.02-1e-12 and r['fpr_delta']<=.02+1e-12 for r in protect)
 save(out/'receipt.json',dict(status='EVALUATED',promote=bool(all(g['PASS'] for g in gates) and smallpass and capspass and classpass),gates=gates,small_defect_protection=smallpass,capsules_vs_EA203=capspass,class_2pp_protection=classpass,clean_raw_parity_checks=parity,plan_sha256=sha(B/'plan.json'),normal_receipt_sha256=sha(normal/'receipt.json'),new_GPU_forwards=0,map_updates=0,artifacts={p.name:sha(p) for p in out.iterdir()}))
 print(macro);print('small',smallpass,'capsules',capspass,'class',classpass)
if __name__=='__main__':main()
