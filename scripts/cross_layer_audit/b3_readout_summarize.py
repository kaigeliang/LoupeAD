#!/usr/bin/env python3
"""Join sealed render scores to previously sealed historical labels and fusion."""
import csv,hashlib,json,sys
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
ROOT=Path(__file__).resolve().parents[2]; P=ROOT/'research/outputs/cross_layer_evidence_audit_v1';O=ROOT/'research/outputs/b3_readout_confound_v1/attempt01'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def k(x):return (x['dataset'],x['class_name'],x['image'])
def main():
 assert not (O/'analysis.json').exists(); seal=read(O/'prediction_seal.json');cs=read(O/'calibration_seal.json'); assert seal['status']=='TEST_SCORES_SEALED' and seal['render_sha_verified']==758 and sha(O/'test_scores.json')==seal['test_scores_sha256'] and sha(O/'calibration_seal.json')==seal['calibration_seal_sha256'] and sha(O/'calibration_scores.json')==cs['calibration_scores_sha256'] and sha(O/'thresholds.json')==cs['thresholds_sha256']
 b2=P/'b2_attempt01';b3=P/'b3_attempt01';ps=read(b2/'prediction_seal.json');es=read(b2/'b2_evaluation_seal.json');bs=read(b3/'prediction_seal.json');bc=read(b3/'calibration_seal.json');be=read(b3/'b3_evaluation_seal.json')
 assert sha(b2/'test_predictions.json')==ps['test_predictions_sha256'] and sha(b2/'prediction_seal.json')==es['prediction_seal_sha256'] and sha(b3/'prediction_seal.json')==be['prediction_seal_sha256'] and sha(b3/'test_predictions.json')==bs['test_predictions_sha256'] and sha(b3/'calibration_seal.json')==bs['calibration_seal_sha256'] and sha(b3/'calibration_predictions.json')==bc['calibration_predictions_sha256'] and sha(b3/'thresholds.json')==bc['thresholds_sha256'] and sha(b3/'rank_banks.json')==bc['banks_sha256']
 for n,h in es['files'].items():assert sha(b2/n)==h
 for n,h in be['files'].items():assert sha(b3/n)==h
 with (b2/'b2_paired_changes.csv').open() as f: labels={(k(r),int(r['layer'])):r for r in csv.DictReader(f)}
 inputs={k(r):r for r in read(b2/'test_predictions.json')}; fuse={k(r):r for r in read(b3/'test_predictions.json')}; cal=read(b3/'calibration_predictions.json');fth=read(b3/'thresholds.json'); native=read(b2/'thresholds.json');ts=read(O/'thresholds.json');raw=read(O/'test_scores.json');assert len(inputs)==len(fuse)==len(raw)==379 and {k(r) for r in raw}==set(inputs)==set(fuse)
 for group in fth:
  ds,cl=group.split('/');rr=[r for r in cal if (r['dataset'],r['class_name'])==(ds,cl)];assert len(rr)==20
  for arm,t in fth[group].items():assert abs(float(np.quantile([r['scores'][arm] for r in rr],.95))-t)<1e-12
 newcal=read(O/'calibration_scores.json'); oldcal={r['key']:r for r in read(b2/'calibration_predictions.json')};assert len(newcal)==len(oldcal)==len(cal)==80 and {r['key'] for r in newcal}==set(oldcal)=={r['key'] for r in cal}
 table=[];groups={}
 for r in raw:
  key=k(r);ds,cl,_=key;b=inputs[key];f=fuse[key];assert r['key']==b['key']==f['key'] and b['size_wh']==f['size_wh'] and f['scores']['L12']==b['scores']['12'];label=int(labels[(key,12)]['label']);assert label==int(labels[(key,9)]['label']);g=ds+'/'+cl
  scores={'native_L12':b['scores']['12'],**r['scores'],'fusion_L12_L9':f['scores']['L12_L9'],'fusion_L12_L6_L3':f['scores']['L12_L6_L3']};th={'native_L12':native[g]['12'],**ts[g],'fusion_L12_L9':fth[g]['L12_L9'],'fusion_L12_L6_L3':fth[g]['L12_L6_L3']};row={'dataset':ds,'class_name':cl,'image':key[2],'label':label}
  for arm,s in scores.items():row[arm+'_score']=s;row[arm+'_threshold']=th[arm];row[arm+'_pred']=int(s>th[arm])
  table.append(row);groups.setdefault(g,[]).append(row)
 arms=['native_L12','render_L12','rank_L12','render_L9','rank_L9','fusion_L12_L9','fusion_L12_L6_L3'];summary={};pairs=[('native_L12','render_L12'),('render_L12','rank_L12'),('rank_L12','fusion_L12_L9'),('render_L9','render_L12'),('native_L12','fusion_L12_L9')]
 for g,rs in sorted(groups.items()):
  result={};n0=sum(not r['label'] for r in rs);n1=sum(r['label'] for r in rs)
  for arm in arms:
   y=np.array([r['label'] for r in rs]);p=np.array([r[arm+'_pred'] for r in rs]);s=np.array([r[arm+'_score'] for r in rs]);auc=(rankdata(s)[y==1].sum()-n1*(n1+1)/2)/(n1*n0)
   result[arm]={'fp':int(np.sum((y==0)&(p==1))),'fn':int(np.sum((y==1)&(p==0))),'image_auroc':float(auc)}
  for a,b in pairs:
   normal=[r for r in rs if not r['label']];anomaly=[r for r in rs if r['label']];result[a+'_to_'+b]={'new_fp':sum(not r[a+'_pred'] and r[b+'_pred'] for r in normal),'removed_fp':sum(r[a+'_pred'] and not r[b+'_pred'] for r in normal),'rescued_fn':sum(not r[a+'_pred'] and r[b+'_pred'] for r in anomaly),'lost_tp':sum(r[a+'_pred'] and not r[b+'_pred'] for r in anomaly)}
  summary[g]={'n_normal':n0,'n_anomaly':n1,'results':result}
 with (O/'paired_predictions.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=table[0].keys());w.writeheader();w.writerows(table)
 out={'status':'READOUT_CONFOUND_DESCRIPTION_REQUIRES_REVIEW','source_prediction_seal_sha256':sha(O/'prediction_seal.json'),'paired_csv_sha256':sha(O/'paired_predictions.csv'),'classes':summary,'limits':'Historical exposed images; 20 calibration images also form self-included CDF banks; each step separately recalibrated. Sequential paired description is not causal attribution; no independent source or anomaly-risk generalization.'};(O/'analysis.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
