#!/usr/bin/env python3
"""M4: read sealed normal-only records and describe query-level mechanisms."""
import csv, hashlib, json, collections
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parents[2]
P=ROOT/'research/outputs/score_calibration_interaction_v1'
OUT=P/'m4_attempt01'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text())
def key(r): return (r['dataset'],r['class_name'],r['image'],int(r['layer']))
def corr(a,b):
 if len(set(a))<2 or len(set(b))<2: return None
 return float(spearmanr(a,b).statistic)
def csvout(p, rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def main():
 assert not OUT.exists(), 'output already exists'
 archive=read(P/'m2_archive_receipt.json'); audit=read(P/'m1_attempt01/m1_audit.json'); review=read(P/'independent_review.json')
 for n,h in archive['files'].items(): assert sha(P/n)==h,n
 for n,h in audit['files'].items(): assert sha(P/'m1_attempt01'/n)==h,n
 assert sha(P/'m1_attempt01/m1_audit.json')==review['m1_audit_sha256']
 assert sha(P/'m3_file_bootstrap.json')==review['m3_file_bootstrap_sha256']
 assert sha(P/'m3_bootstrap_summary.json')==review['m3_bootstrap_summary_sha256']
 seal=read(P/'m2_attempt01/execution_seal.json'); cseal=read(P/'m2_attempt01/calibration_seal.json')
 assert sha(P/'m2_attempt01/calibration_seal.json')==seal['calibration_seal_sha256']
 assert sha(P/'m2_attempt01/interaction_records.json')==seal['interaction_sha256']
 assert sha(P/'m2_attempt01/thresholds.json')==cseal['thresholds_sha256']
 src=ROOT/'research/outputs/file_level_replacement_v1/attempt02'; sseal=read(src/'execution_seal.json')
 assert sha(src/'execution_seal.json')==seal['query_seal_sha256']==audit['source_seal_sha256']
 assert sha(src/'file_replacement_records.json')==sseal['records_sha256']
 original={key(x):x for x in read(src/'file_replacement_records.json')}; records=read(P/'m2_attempt01/interaction_records.json')
 with (P/'m1_attempt01/m1_query_metrics.csv').open() as f: m1={key(x):x for x in csv.DictReader(f)}
 boots=read(P/'m3_file_bootstrap.json'); boot={key(x):x for x in boots['rows']}; thresholds=read(P/'m2_attempt01/thresholds.json')
 assert len(records)==len(original)==len(m1)==502 and len(boot)==251 and {key(x) for x in records}==set(original)==set(m1) and set(boot)=={k for k in original if k[3]==12}
 assert boots['replacement_seal_sha256']==seal['query_seal_sha256']
 features=[]; overlap={}; groups=collections.defaultdict(list)
 for r in records:
  k=key(r); a=m1[k]; o=original[k]; ds,cl,img,layer=k; b=boot.get(k); th=thresholds[f'{ds}/{cl}/{layer}']; banks={(v['drop'],v['add']):v['threshold'] for v in th['banks']}; srcbanks={(v['drop'],v['add']):v['score'] for v in o['candidates']}
  assert len(banks)==len(srcbanks)==len(r['cells'])==32 and len({(c['drop'],c['add']) for c in r['cells']})==32
  assert set(banks)==set(srcbanks)=={(c['drop'],c['add']) for c in r['cells']}
  assert r['s0']==o['baseline_score']==float(a['baseline_score']) and r['t0']==o['threshold']==float(a['threshold'])==th['base_threshold']
  if b: assert b['baseline_score']==r['s0']
  cnt=collections.Counter(); scores=[]; shifts=[]
  for c in r['cells']:
   bk=(c['drop'],c['add']); assert c['s1']==srcbanks[bk] and c['t1']==banks[bk]
   d=[r['s0']>r['t0'],c['s1']>r['t0'],r['s0']>c['t1'],c['s1']>c['t1']]
   assert d==[c[x] for x in ('d00','d10','d01','d11')]
   pat=''.join(str(int(x)) for x in d); cnt[pat]+=1
   f1=d[1]!=d[0]; f2=d[2]!=d[0]; fj=d[3]!=d[0]
   for name,v in [('score_flip',f1),('threshold_flip',f2),('joint_flip',fj),('both_single_flip',f1 and f2),('either_single_flip',f1 or f2),('cancel_both',f1 and f2 and not fj),('suppressed_single',f1 != f2 and not fj),('amplify_neither',not f1 and not f2 and fj),('joint_up',not d[0] and d[3]),('joint_down',d[0] and not d[3]),('score_up',not d[0] and d[1]),('score_down',d[0] and not d[1]),('threshold_up',not d[0] and d[2]),('threshold_down',d[0] and not d[2])]: cnt[name]+=int(v)
   scores.append(c['s1']); shifts.append(c['t1']-r['t0'])
  assert np.isclose(np.std(scores),float(a['score_sd_population']),atol=1e-14) and np.isclose(np.ptp(scores),float(a['score_range']),atol=1e-14)
  row={'dataset':ds,'class_name':cl,'image':img,'layer':layer,'base_score':r['s0'],'base_threshold':r['t0'],'signed_margin':r['s0']-r['t0'],'absolute_margin':abs(r['s0']-r['t0']),'replacement_mean':float(np.mean(scores)),'replacement_sd':float(np.std(scores)),'replacement_mad':float(np.median(np.abs(scores-np.median(scores)))),'replacement_range':float(np.ptp(scores)),'rank_range':float(a['replacement_query_rank_range']),'loo_sd':float(a['loo_sd_producer']),'bootstrap_sd_l12':b['bootstrap_score_sd'] if b else '', 'threshold_shift_mean':float(np.mean(shifts)),'threshold_shift_abs_mean':float(np.mean(np.abs(shifts))),'threshold_shift_min':min(shifts),'threshold_shift_max':max(shifts)}
  for name in ['score_flip','threshold_flip','joint_flip','joint_up','joint_down','score_up','score_down','threshold_up','threshold_down','both_single_flip','either_single_flip','cancel_both','suppressed_single','amplify_neither']: row[name+'_rate']=cnt[name]/32
  features.append(row); groups[(ds,cl,layer)].append(row)
  g=f'{ds}/{cl}/{layer}'; overlap.setdefault(g,collections.Counter()).update(cnt)
 summaries=[]; sensitivity={}
 for (ds,cl,layer),rs in sorted(groups.items()):
  n=len(rs); assert n=={('visa','candle'):100,('visa','pcb1'):100,('mvtec_ad','capsule'):23,('mvtec_ad','carpet'):28}[(ds,cl)]
  row={'dataset':ds,'class_name':cl,'layer':layer,'n_query':n,'banks_per_query':32,'precision_note':'very_low_n_23' if n==23 else ('small_n_28' if n==28 else 'conditional_fixed_banks')}
  for x in ['replacement_sd','replacement_mad','replacement_range','rank_range','score_flip_rate','threshold_flip_rate','joint_flip_rate','joint_up_rate','joint_down_rate','cancel_both_rate','suppressed_single_rate','amplify_neither_rate','threshold_shift_abs_mean']:
   row['mean_'+x]=float(np.mean([r[x] for r in rs]))
  for x in ['base_score','absolute_margin','loo_sd']+(['bootstrap_sd_l12'] if layer==12 else []):
   row['spearman_sd_vs_'+x]=corr([r['replacement_sd'] for r in rs],[r[x] for r in rs])
  rng=np.random.default_rng(20261111); dif=np.array([r['joint_flip_rate']-r['score_flip_rate'] for r in rs]); sample=rng.integers(0,n,(2000,n)); ci=np.quantile(dif[sample].mean(axis=1),[.025,.975]); row['mean_joint_minus_score_flip_rate']=float(dif.mean());row['paired_query_bootstrap_ci_low']=float(ci[0]);row['paired_query_bootstrap_ci_high']=float(ci[1]);summaries.append(row)
  # Rank residualization is descriptive; no fitting or held-out prediction claim.
  sensitivity[f'{ds}/{cl}/{layer}']={'rank_residualization':'not applied; univariate Spearman only; M5 conditional analysis deferred','bootstrap':'2000 paired query resamples seed 20261111; fixed banks and calibration; no physical-source uncertainty','n_query':n,'estimation_limits':'same-source replacement statistics are descriptive, not independent predictions; query correlation may remain'}
 OUT.mkdir(); csvout(OUT/'m4_query_level_features.csv',features)
 # normalize the L9/L12 column set
 cols=list(dict.fromkeys(k for r in summaries for k in r)); summaries=[{k:r.get(k,'') for k in cols} for r in summaries];csvout(OUT/'m4_class_mechanism_summary.csv',summaries)
 (OUT/'m4_factor_overlap.json').write_text(json.dumps({'definition':{'pattern':'d00,d10,d01,d11; bits are alarm decisions','cancel_both':'both isolated changes flip, joint does not','suppressed_single':'exactly one isolated change flips, joint does not','amplify_neither':'neither isolated change flips, joint does','scope':'cross cells are diagnostic counterfactuals, not causal'},'class_layer':{k:dict(v) for k,v in overlap.items()}},indent=2)+'\n')
 (OUT/'m4_sensitivity_audit.json').write_text(json.dumps({'status':'M4_DESCRIPTIVE_REQUIRES_INDEPENDENT_REVIEW','preflight':'PASS hash chain, 502 query-layer keys, 16064 bank cells, score and threshold identities','inputs':{'m1_audit_sha256':sha(P/'m1_attempt01/m1_audit.json'),'m2_archive_receipt_sha256':sha(P/'m2_archive_receipt.json'),'m3_sha256':sha(P/'m3_file_bootstrap.json'),'source_seal_sha256':sha(src/'execution_seal.json')},'output_sha256':{n:sha(OUT/n) for n in ['m4_query_level_features.csv','m4_class_mechanism_summary.csv','m4_factor_overlap.json']},'script_sha256':sha(Path(__file__)),'groups':sensitivity,'scope':'251 previously exposed normal queries; L12 main, L9 secondary; physical source independence unknown; no anomaly risk inference','nn_calls':0,'gpu_calls':0,'encoder_calls':0,'gt_reads':0},indent=2)+'\n')
 print('M4_COMPLETE 502 query-layer records, 16064 paired bank cells')
if __name__=='__main__': main()
