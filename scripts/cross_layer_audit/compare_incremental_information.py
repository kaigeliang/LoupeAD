#!/usr/bin/env python3
"""M5: frozen query-level LOQO description from sealed normal-only records."""
import csv, hashlib, json, shutil, time
from pathlib import Path
import numpy as np
from scipy.stats import rankdata, kendalltau
ROOT=Path(__file__).resolve().parents[2]
P=ROOT/'research/outputs/score_calibration_interaction_v1'; O=P/'m5_attempt01'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p): return json.loads(p.read_text())
def key(r): return (r['dataset'],r['class_name'],r['image'],int(r['layer']))
def readcsv(p):
 with p.open(newline='') as f: return list(csv.DictReader(f))
def writecsv(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def pearson(x,y):
 x=np.asarray(x);y=np.asarray(y)
 return None if np.ptp(x)==0 or np.ptp(y)==0 else float(np.corrcoef(x,y)[0,1])
def stats(y,p):
 return {'pearson':pearson(y,p),'spearman':pearson(rankdata(y),rankdata(p)), 'kendall_tau_b':None if np.ptp(y)==0 or np.ptp(p)==0 else float(kendalltau(y,p).statistic),'mae':float(np.mean(np.abs(y-p))),'rmse':float(np.sqrt(np.mean((y-p)**2)))}
def main():
 start=time.monotonic();c=load(O/'execution_contract.json');assert c['status']=='FROZEN_BEFORE_M5_RESULT'; assert shutil.disk_usage(O).free>=1024**3
 assert set(x.name for x in O.iterdir())=={'execution_contract.json'}
 review=load(P/'m4_attempt01/m4_independent_review.json');assert review['status']=='INDEPENDENT_M4_READONLY_NUMERICAL_REVIEW_PASS'
 for name,h in review['reviewed_files_sha256'].items():assert sha(P/'m4_attempt01'/name)==h,name
 audit=load(P/'m1_attempt01/m1_audit.json'); assert sha(P/'m1_attempt01/m1_query_metrics.csv')==audit['files']['m1_query_metrics.csv']
 # Independently bind the M1 audit to its prior independent review.
 assert sha(P/'m1_attempt01/m1_audit.json')==load(P/'independent_review.json')['m1_audit_sha256']
 m4=readcsv(P/'m4_attempt01/m4_query_level_features.csv');m1=readcsv(P/'m1_attempt01/m1_query_metrics.csv'); d1={key(r):r for r in m1}; assert len(d1)==len(m1)==len(m4)==502 and len({key(r) for r in m4})==502 and set(d1)=={key(r) for r in m4}
 groups={};targets=['mean_abs_score_delta','joint_flip_rate']; features=['base_score','absolute_margin','loo_sd','bootstrap_sd_l12','replacement_sd','replacement_mad','rank_range','threshold_shift_abs_mean','score_flip_rate','threshold_flip_rate']
 for r in m4:
  if int(r['layer'])!=12:continue
  k=key(r); q=d1[k]; assert float(r['base_score'])==float(q['baseline_score']) and float(r['base_threshold'])==float(q['threshold'])
  r={**r,'mean_abs_score_delta':q['score_delta_abs_mean']}; numeric={x:float(r[x]) for x in features+targets};assert np.isfinite(list(numeric.values())).all();groups.setdefault((r['dataset'],r['class_name']),[]).append((r,numeric))
 expected={('visa','candle'):100,('visa','pcb1'):100,('mvtec_ad','capsule'):23,('mvtec_ad','carpet'):28};assert {k:len(v) for k,v in groups.items()}==expected
 models={'simple':['base_score','absolute_margin'],'strong':['base_score','absolute_margin','loo_sd','bootstrap_sd_l12'],'strong_plus_replacement':['base_score','absolute_margin','loo_sd','bootstrap_sd_l12','replacement_sd','replacement_mad']}
 predictions=[];univariate=[];metrics=[];rng=np.random.default_rng(c['random_seed'])
 for (ds,cl),group in sorted(groups.items()):
  group.sort(key=lambda z:z[0]['image']);n=len(group)
  for target in targets:
   y=np.array([z[1][target] for z in group]);
   for feature in features:
    x=np.array([z[1][feature] for z in group]); st=stats(y,x);univariate.append({'dataset':ds,'class_name':cl,'target':target,'feature':feature,'n_query':n,'pearson':st['pearson'],'spearman':st['spearman'],'kendall_tau_b':st['kendall_tau_b'],'note':'transductive_existing_rank_descriptive_only' if feature=='rank_range' else ('class_constant' if np.ptp(x)<1e-14 else ('shared_bank_or_decision_descriptive_only' if feature in ('replacement_sd','replacement_mad','score_flip_rate','threshold_flip_rate') else ''))})
   pred={name:np.empty(n) for name in ['train_mean','random_training_label',*models]}
   for i in range(n):
    idx=np.arange(n)!=i;yt=y[idx];pred['train_mean'][i]=yt.mean();pred['random_training_label'][i]=rng.choice(yt)
    for name,cols in models.items():
     X=np.array([[z[1][col] for col in cols] for z in group]); train=X[idx]; mean=train.mean(axis=0);sd=train.std(axis=0);sd=np.where(sd<1e-12,1.0,sd);A=(train-mean)/sd;v=(X[i]-mean)/sd
     beta=np.linalg.solve(A.T@A+np.eye(len(cols)),A.T@(yt-yt.mean()));pred[name][i]=yt.mean()+v@beta
   ms={name:stats(y,p) for name,p in pred.items()}
   for name,st in ms.items():
    metrics.append({'dataset':ds,'class_name':cl,'n_query':n,'target':target,'model':name,**st,'mae_reduction_vs_simple':1-st['mae']/ms['simple']['mae'] if ms['simple']['mae'] else None,'mae_reduction_vs_strong':1-st['mae']/ms['strong']['mae'] if ms['strong']['mae'] else None,'note':'descriptive_small_sample' if n<30 else 'historical_normal_descriptive'})
   for i,(r,_) in enumerate(group):
    predictions.append({'dataset':ds,'class_name':cl,'image':r['image'],'target':target,'observed':float(y[i]),**{name:float(p[i]) for name,p in pred.items()}})
 assert len(predictions)==502 and len(univariate)==80 and len(metrics)==40 and time.monotonic()-start<300
 writecsv(O/'m5_univariate_correlations.csv',univariate);writecsv(O/'m5_loqo_predictions.csv',predictions);writecsv(O/'m5_model_comparison.csv',metrics)
 result={'status':'M5_COMPLETE_REQUIRES_INDEPENDENT_REVIEW','contract_sha256':sha(O/'execution_contract.json'),'m4_review_sha256':sha(P/'m4_attempt01/m4_independent_review.json'),'m1_audit_sha256':sha(P/'m1_attempt01/m1_audit.json'),'script_sha256':sha(Path(__file__)),'outputs_sha256':{n:sha(O/n) for n in ['m5_univariate_correlations.csv','m5_loqo_predictions.csv','m5_model_comparison.csv']},'n_queries':251,'n_targets':2,'cv_unit':'query within class; fixed same 32 banks','elapsed_seconds':time.monotonic()-start,'scope':'exposed normal data; same bank scores used to construct replacement predictors and targets; conditional retrospective description only; no held-out physical sources or anomaly-risk claim','nn_calls':0,'encoder_calls':0,'gpu_calls':0,'gt_reads':0}
 (O/'m5_execution_receipt.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print('M5_COMPLETE',round(time.monotonic()-start,2),'s')
if __name__=='__main__': main()
