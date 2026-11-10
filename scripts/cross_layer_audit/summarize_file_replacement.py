"""Summarize sealed normal-only fixed-K4 file replacement results."""
import json,hashlib,sys,math,collections
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for x in iter(lambda:f.read(1048576),b''):h.update(x)
 return h.hexdigest()
def corr(a,b):
 if len(set(a))<2 or len(set(b))<2:return None
 v=float(spearmanr(a,b).statistic);return v if math.isfinite(v) else None

def main(directory):
 p=Path(directory);seal=json.loads((p/'execution_seal.json').read_text());assert seal['status']=='FILE_LEVEL_DIAGNOSTIC_COMPLETE_REQUIRES_REVIEW';assert sha(p/'file_replacement_records.json')==seal['records_sha256'] and sha(p/'parity_checks.json')==seal['parity_sha256'];x=json.loads((p/'file_replacement_records.json').read_text());assert len(x)==502 and len({(r['dataset'],r['image'],r['layer']) for r in x})==502
 out=[]
 for ds,cl in [('visa','candle'),('visa','pcb1'),('mvtec_ad','capsule'),('mvtec_ad','carpet')]:
  for layer in (12,9):
   z=[r for r in x if (r['dataset'],r['class_name'],r['layer'])==(ds,cl,layer)];assert len(z)=={'candle':100,'pcb1':100,'capsule':23,'carpet':28}[cl]
   counts=collections.Counter();d=[];rat=[];perbank=collections.Counter();baseline=sum(r['baseline_alarm'] for r in z)
   for r in z:
    assert len(r['candidates'])==32 and len({(v['drop'],v['add']) for v in r['candidates']})==32
    assert r['baseline_alarm']==(r['baseline_score']>r['threshold']) and abs(r['base_margin']-abs(r['baseline_score']-r['threshold']))<1e-12; counts['baseline_near_threshold_2e5']+=r['base_margin']<=2e-5; assert abs(r['replacement_mean_abs_delta']-float(np.mean([abs(v['delta']) for v in r['candidates']])))<1e-12; flips=0
    for v in r['candidates']:
     assert abs((v['score']-r['baseline_score'])-v['delta'])<1e-12 and v['flip']==((v['score']>r['threshold'])!=r['baseline_alarm']);assert v['within_2e5_of_threshold']==(abs(v['score']-r['threshold'])<=2e-5);counts['near_threshold_2e5']+=v['within_2e5_of_threshold'];d.append(abs(v['delta']));perbank[(v['drop'],v['add'])]+=v['score']>r['threshold']
     if v['flip']:
      flips+=1;counts['flip_1_to_0' if r['baseline_alarm'] else 'flip_0_to_1']+=1
    assert flips==r['flips'];rat.append(flips/32)
   out.append({'dataset':ds,'class_name':cl,'layer':layer,'queries':len(z),'base_fp_normal':int(baseline),'banks':32,'paired_query_bank_comparisons':len(d),'mean_abs_score_delta':float(np.mean(d)),'median_abs_score_delta':float(np.median(d)),'max_abs_score_delta':float(np.max(d)),'queries_with_any_flip':sum(r['flips']>0 for r in z),'flips_0_to_1':counts['flip_0_to_1'],'flips_1_to_0':counts['flip_1_to_0'],'flip_pair_fraction':float(np.mean(rat)),'replacement_bank_fp_min':min(perbank.values()),'replacement_bank_fp_max':max(perbank.values()),'near_threshold_pairs_2e5':counts['near_threshold_2e5'],'baseline_near_threshold_images_2e5':counts['baseline_near_threshold_2e5'],'spearman_margin_vs_mean_abs_delta':corr([r['base_margin'] for r in z],[r['replacement_mean_abs_delta'] for r in z]),'spearman_loo_sd_vs_mean_abs_delta':corr([r['loo_score_sd'] for r in z],[r['replacement_mean_abs_delta'] for r in z]),'spearman_baseline_score_vs_mean_abs_delta':corr([r['baseline_score'] for r in z],[r['replacement_mean_abs_delta'] for r in z])})
 target=p/'summary.json';assert not target.exists(),'refuse overwrite';target.write_text(json.dumps({'status':'DESCRIPTIVE_NORMAL_FILE_REPLACEMENT','input_execution_seal_sha256':sha(p/'execution_seal.json'),'summary_script_sha256':sha(__file__),'loo_sd_note':'producer-calculated from four K3 scores; individual K3 scores were not retained for independent recomputation','results':out,'scope':'historically exposed normal query only, identical fixed seed0 thresholds; file identity and not independent physical source; paired bank values not independent; Spearman descriptive and not held-out risk prediction'},indent=2)+'\n');print(target)
if __name__=='__main__':main(sys.argv[1])
