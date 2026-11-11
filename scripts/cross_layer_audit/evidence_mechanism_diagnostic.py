#!/usr/bin/env python3
"""Bounded read-only replay of two frozen historical mechanism diagnostics."""
import collections,csv,hashlib,json,math,resource,shutil,time
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[2]/'research/outputs'; O=R/'evidence_mechanism_diagnostic_v1'; B1=R/'cross_layer_evidence_audit_v1/b1_attempt01';B2=R/'cross_layer_evidence_audit_v1/b2_attempt01';C=R/'crop_fusion_pilot_v1/evidence'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text())
def rows(p):
 with p.open(newline='') as f:return list(csv.DictReader(f))
def checkfiles(base,files):
 for k,h in files.items():assert sha(base/k)==h,k
def k(r):return (r['dataset'],r['class_name'],r['image'])
def write(p,r):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=r[0].keys());w.writeheader();w.writerows(r)
def main():
 start=time.monotonic();contract=load(O/'contract.json');assert contract['status']=='FROZEN_BEFORE_DIAGNOSTIC' and set(p.name for p in O.iterdir())=={'contract.json'} and shutil.disk_usage(O).free>=1024**3
 b1s=load(B1/'prediction_seal.json');b1e=load(B1/'b1_evaluation_seal.json');b2s=load(B2/'prediction_seal.json');b2c=load(B2/'calibration_seal.json');b2e=load(B2/'b2_evaluation_seal.json');cs=load(C/'score_seal.json');ce=load(C/'evaluation_seal.json')
 checkfiles(B1,b1e['files']);checkfiles(B2,b2e['files']);checkfiles(C,cs['files']);checkfiles(C,ce)
 assert sha(B1/'predictions.json')==b1s['predictions_sha256'] and sha(B1/'prediction_seal.json')==b1e['prediction_seal_sha256']
 assert sha(B2/'test_predictions.json')==b2s['test_predictions_sha256'] and sha(B2/'calibration_seal.json')==b2s['calibration_seal_sha256'] and sha(B2/'calibration_predictions.json')==b2c['predictions_sha256'] and sha(B2/'thresholds.json')==b2c['thresholds_sha256'] and sha(B2/'prediction_seal.json')==b2e['prediction_seal_sha256']
 ca=load(C/'scores.json'); labels=load(C/'image_evaluation.json');cal=load(B2/'calibration_predictions.json');pred=load(B2/'test_predictions.json');thresholds=load(B2/'thresholds.json');ct=load(C/'thresholds.json'); patch=rows(B1/'b1_image_metrics.csv');bp=rows(B2/'b2_paired_changes.csv')
 assert len(ca)==459 and len({k(x) for x in ca})==459 and len(pred)==379 and len({k(x) for x in pred})==379 and len(cal)==80
 lab={k(x):x['label'] for x in labels if x['arm']=='AD_official'};assert len(lab)==379 and set(lab)=={k(x) for x in pred}=={k(x) for x in ca if x['role']=='test'} and sum(lab.values())==128
 byclass=collections.defaultdict(list)
 for x in ca:
  if x['role']=='calibration':byclass[(x['dataset'],x['class_name'])].append(x)
 for group,vals in byclass.items():
  assert len(vals)==20
  for arm,t in ct['/'.join(group)].items():assert abs(np.quantile([v['scores'][arm] for v in vals],.95)-t)<1e-12
 for group,t in thresholds.items():
  vals=[x for x in cal if (x['dataset'],x['class_name'])==tuple(group.split('/'))];assert len(vals)==20
  for layer in ['3','6','9','12']:assert abs(np.quantile([x['scores'][layer] for x in vals],.95)-t[layer])<1e-12
 paired={(k(r),int(r['layer'])):r for r in bp};assert len(paired)==1516
 for x in pred:
  assert all(float(paired[(k(x),int(z))]['score'])==v and int(paired[(k(x),int(z))]['label'])==lab[k(x)] for z,v in x['scores'].items())
 area={(k(r),int(r['layer'])):r for r in patch if r['projection']=='area' and r['layer'] in ('9','12')};assert len(area)==758
 A=[]
 for x in pred:
  key=k(x);y=lab[key];d={'dataset':key[0],'class_name':key[1],'image':key[2],'label':y}
  for layer in [9,12]:
   p=paired[(key,layer)];a=area[(key,layer)];assert int(a['label'])==y
   d['score_l'+str(layer)]=float(p['score']);d['threshold_l'+str(layer)]=float(p['threshold']);d['alarm_l'+str(layer)]=int(p['pred']);d['patch_ap_l'+str(layer)]=float(a['ap']) if a['ap'] else ''
  d['patch_ap_delta_l9_l12']=d['patch_ap_l9']-d['patch_ap_l12'] if d['patch_ap_l9']!='' and d['patch_ap_l12']!='' else '';A.append(d)
 aset={};qual=[];deltas=[]
 for group in sorted(byclass):
  v=[x for x in A if (x['dataset'],x['class_name'])==group];an=[x for x in v if x['label']==1];norm=[x for x in v if not x['label']];dv=[x['patch_ap_delta_l9_l12'] for x in an if x['patch_ap_delta_l9_l12']!=''];deltas+=dv
  med=float(np.median(dv)) if dv else None
  if len(dv)>=3:qual.append(med>0)
  aset['/'.join(group)]={'normal_n':len(norm),'anomaly_n':len(an),'valid_ap_pairs':len(dv),'invalid_ap_pairs':len(an)-len(dv),'ap_delta_mean':float(np.mean(dv)) if dv else None,'ap_delta_median':med,'ap_delta_positive':sum(x>0 for x in dv),'l12_fp':sum(x['alarm_l12'] for x in norm),'l9_fp':sum(x['alarm_l9'] for x in norm),'l12_fn':sum(not x['alarm_l12'] for x in an),'l9_fn':sum(not x['alarm_l9'] for x in an),'fn_saved':sum(not x['alarm_l12'] and x['alarm_l9'] for x in an),'tp_lost':sum(x['alarm_l12'] and not x['alarm_l9'] for x in an)}
 loo=(sum(deltas)-max(deltas))/(len(deltas)-1) if len(deltas)>1 else None;ascreen=len(qual)>=3 and sum(qual)>=3 and loo is not None and loo>0
 B=[]; bs={}
 for g in sorted(byclass):
  grp=[x for x in ca if x['role']=='test' and (x['dataset'],x['class_name'])==g and lab[k(x)]==0]
  for arm0 in ['W_map_top1','LoFusion_K']:
   t0=ct['/'.join(g)][arm0];t1=ct['/'.join(g)]['CropFusion_K'];cn=collections.Counter()
   for x in grp:
    s0=x['scores'][arm0];s1=x['scores']['CropFusion_K'];d00=s0>t0;d10=s1>t0;d01=s0>t1;d11=s1>t1;new=not d00 and d11
    cn['n']+=1;cn['base_fp']+=d00;cn['joint_fp']+=d11;cn['new_fp']+=new;cn['removed_fp']+=d00 and not d11;cn['new_fp_score_not_increased']+=new and s1<=s0;cn['new_fp_score_only_sufficient']+=new and d10;cn['threshold_only_flip']+=d00!=d01;cn['score_only_flip']+=d00!=d10
    B.append({'dataset':g[0],'class_name':g[1],'image':x['image'],'comparison':arm0+'_to_Hi','s0':s0,'s1':s1,'t0':t0,'t1':t1,'d00':int(d00),'d10':int(d10),'d01':int(d01),'d11':int(d11),'new_fp':int(new),'new_fp_score_not_increased':int(new and s1<=s0),'new_fp_score_only_sufficient':int(new and d10)})
   bs['/'.join(g)+'/'+arm0]=dict(cn)
 agg=collections.Counter()
 for z,c in bs.items():
  if z.endswith('/W_map_top1'):agg.update(c)
 n=agg['new_fp'];bscore={'new_fp':n,'not_increased':agg['new_fp_score_not_increased'],'score_only_sufficient':agg['new_fp_score_only_sufficient'],'not_increased_fraction':agg['new_fp_score_not_increased']/n if n else None,'score_only_sufficient_fraction':agg['new_fp_score_only_sufficient']/n if n else None,'threshold_explanation_screen':agg['new_fp_score_not_increased']/n>=.25 if n else None,'score_explanation_screen':agg['new_fp_score_only_sufficient']/n>=.25 if n else None}
 write(O/'a_query.csv',A);write(O/'b_normal_cells.csv',B)
 out={'status':'DIAGNOSTIC_COMPLETE_REQUIRES_REVIEW','contract_sha256':sha(O/'contract.json'),'script_sha256':sha(Path(__file__)),'input_seal_sha256':{str(p.relative_to(R)):sha(p) for p in [B1/'prediction_seal.json',B1/'b1_evaluation_seal.json',B2/'calibration_seal.json',B2/'prediction_seal.json',B2/'b2_evaluation_seal.json',C/'score_seal.json',C/'evaluation_seal.json']},'remote_map_hash_preflight':'379 B1 test and 80 B2 calibration NPZ verified against existing manifests, remote only','A':{'by_class':aset,'valid_ap_pairs':len(deltas),'pooled_mean_delta':float(np.mean(deltas)),'pooled_mean_without_largest_positive':loo,'qualifying_classes':len(qual),'positive_medians':sum(qual),'exploratory_screen_pass':ascreen},'B':{'by_class_and_comparison':bs,'W_to_Hi_pooled':bscore},'outputs_sha256':{n:sha(O/n) for n in ['a_query.csv','b_normal_cells.csv']},'limits':contract['report'],'nn_calls':0,'encoder_calls':0,'gpu_calls':0,'raw_gt_decodes':0,'wall_seconds':time.monotonic()-start,'max_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}
 assert out['wall_seconds']<300
 (O/'receipt.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps({'A':out['A'],'B':bscore},indent=2))
if __name__=='__main__':main()
