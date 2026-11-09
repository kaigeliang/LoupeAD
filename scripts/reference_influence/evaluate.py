"""Evaluate only after verifying a complete pre-GT prediction seal."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score,average_precision_score
from scripts.reference_influence.run import ROOT,read,sha,dump

def main(path):
 p=Path(path); seal=read(p/'seal.json'); assert seal['status']=='PREDICTIONS_SEALED'
 for n,h in seal['files'].items(): assert sha(p/n)==h
 for n,path in [('inventory',ROOT/'research/outputs/deep_position_control_v1/cache_inventory.json'),('contract',ROOT/'research/outputs/context_mixture_pilot_v1/contract.json'),('official_core',ROOT/'scripts/crop_fusion/core.py'),('runner',ROOT/'scripts/reference_influence/run.py')]: assert sha(path)==seal['bindings'][n]
 rows=read(p/'predictions.json'); th=read(p/'thresholds.json'); assert len(rows)==459
 for r in rows: assert sha(p/r['map'])==r['map_sha256']
 assert seal['maps']==459 and seal['max_full_grid_error']<=2e-5 and seal['max_score_error']<=2e-5 and seal['max_rendered_map_error']<=2e-5
 # Ground-truth identities are opened only after all predictions, maps and thresholds validate.
 contract=read(ROOT/'research/outputs/context_mixture_pilot_v1/contract.json'); summaries=[]; paired=[]
 for sc in contract['scope']:
  ds,cl=sc['dataset'],sc['class_name']; ck=ds+'/'+cl; rr=[r for r in rows if r['dataset']==ds and r['class_name']==cl and r['role']=='test']; assert len(rr)==len(sc['test'])
  y=np.array([sc['expected_assets'][r['image']]['label'] for r in rr]); scores=np.array([r['scores'] for r in rr]); assert sum(y==1)==32
  base=scores[:,0]>th[ck]['thresholds'][0]; t=th[ck]['thresholds']; n0=int(sum(y==0)); n1=int(sum(y==1)); result=[]
  for i in range(5):
   for mode in (['own'] if i==0 else ['fixed_k4','own']):
    threshold=t[0] if mode=='fixed_k4' else t[i]; pred=scores[:,i]>threshold
    fp=int(sum((y==0)&pred)); fn=int(sum((y==1)&~pred)); rescue=int(sum((y==1)&~base&pred)); newfp=int(sum((y==0)&~base&pred)); lost=int(sum((y==1)&base&~pred)); removed=int(sum((y==0)&base&~pred))
    row=dict(dataset=ds,class_name=cl,arm=i,threshold_mode=mode,threshold=threshold,threshold_shift=threshold-t[0],fp=fp,fn=fn,fpr=fp/n0,recall=1-fn/n1,image_auroc=float(roc_auc_score(y,scores[:,i])),image_ap=float(average_precision_score(y,scores[:,i])),rescued_fn=rescue,new_fp=newfp,lost_tp=lost,removed_fp=removed)
    result.append(row); summaries.append(row)
    if i:
     for j,r in enumerate(rr): paired.append(dict(dataset=ds,class_name=cl,image=r['image'],source=i-1,threshold_mode=mode,label=int(y[j]),baseline_pred=int(base[j]),loo_pred=int(pred[j]),score_increase=float(scores[j,i]-scores[j,0])))
  delta=scores[:,1:]-scores[:,0,None]; shares=np.array([r['share'] for r in rr]); ent=np.array([r['entropy'] for r in rr]); maxshares=shares.max(1)
  valid=[]; margins=[]
  for r in rr:
   with np.load(p/r['map'],allow_pickle=False) as z:
    keep=z['keep']; k=max(1,int(keep.size*.01)); valid.append(int(keep.sum())>=k and np.count_nonzero(z['full'][keep]>0)>=k)
    a=z['margin'][keep]; margins.append(float(np.mean(a)) if len(a) else None)
  valid=np.array(valid); print(ck, 'baseline FP/FN',result[0]['fp'],result[0]['fn'],'own',[(x['fp'],x['fn'],x['rescued_fn'],x['new_fp']) for x in result if x['arm'] and x['threshold_mode']=='own'],flush=True)
  for i in range(4):
   vals=delta[:,i]; rho=spearmanr(vals[valid],shares[valid,i]).statistic if valid.sum()>2 and np.ptp(vals[valid]) and np.ptp(shares[valid,i]) else np.nan
   result.append(dict(arm=i+1,mean_increase=float(vals.mean()),median_increase=float(np.median(vals)),q95_increase=float(np.quantile(vals,.95)),source_share_spearman=float(rho) if np.isfinite(rho) else None))
  def corr(a,b):
   a=np.asarray(a,float); b=np.asarray(b,float); ok=np.isfinite(a)&np.isfinite(b)
   if ok.sum()<3 or np.ptp(a[ok])==0 or np.ptp(b[ok])==0:return None
   v=spearmanr(a[ok],b[ok]).statistic
   return float(v) if np.isfinite(v) else None
  diagnostics=[]
  for i in range(4):
   js=np.array([r['top_jaccard'][i] for r in rr],float); rank=np.array([r['keep_rank_correlation'][i] if r['keep_rank_correlation'][i] is not None else np.nan for r in rr]); d=delta[:,i]; mg=np.array([v if v is not None else np.nan for v in margins]);
   diagnostics.append(dict(source=i,delta_score_spearman=corr(d,scores[:,0]),delta_mean_margin_spearman=corr(d,mg),delta_source_share_spearman=corr(d[valid],shares[valid,i]),top_jaccard_median_valid=float(np.median(js[valid])) if valid.any() else None,rank_correlation_median=float(np.nanmedian(rank)) if np.isfinite(rank).any() else None,threshold_shift=t[i+1]-t[0]))
  th[ck]['diagnostics']={'per_source':result[-4:],'comparison':diagnostics,'valid_top_share_count':int(valid.sum()),'invalid_top_share_count':int((~valid).sum()),'mean_max_share_valid':float(maxshares[valid].mean()) if valid.any() else None,'mean_entropy_valid':float(ent[valid].mean()) if valid.any() else None}
 out={'status':'IMAGE_EVALUATION_COMPLETE','scope':'historically exposed development data','summary':summaries,'diagnostics':th,'seal_sha256':sha(p/'seal.json'),'limitations':['Pixel metrics and AUPRO not evaluated in this stage','No independent human or agent review'], 'no_test_tuning':True}
 dump(p/'image_evaluation.json',out); dump(p/'paired_changes.json',paired); dump(p/'image_evaluation_seal.json',{'files':{'image_evaluation.json':sha(p/'image_evaluation.json'),'paired_changes.json':sha(p/'paired_changes.json')},'prediction_seal_sha256':sha(p/'seal.json'),'evaluator_sha256':sha(__file__)})
if __name__=='__main__': main(sys.argv[1])
