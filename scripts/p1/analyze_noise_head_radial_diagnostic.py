"""Aggregate a sealed normal-only perturbation diagnostic without fitting anything."""
import collections,json
from pathlib import Path
import numpy as np
from common import ROOT,save_json,sha256
run=ROOT/'research/outputs/noise_head_radial_diagnostic_v1/attempt01/source/runs/radial01';x=json.loads((run/'records.json').read_text());done=json.loads((run/'completion.json').read_text());records=x['records']
if sha256(run/'records.json')!=done['records_sha256'] or len(records)!=1536 or done['forwards']!=128:raise ValueError('SEAL_MISMATCH')
keys={(r['class'],r['seed'],r['arm'],r['image']) for r in records}
if len(keys)!=len(records):raise ValueError('DUPLICATE')
result={};max_norm=max(r['norm_fixed_max_error'] for r in records); max_score=max(r['normal_score_error'] for r in records)
if max_score>2e-5 or max_norm>2e-5:raise ValueError('RECONSTRUCTION_FAIL')
for arm in ('linear','random_hidden','mlp','adaptor_mlp'):
 group=[r for r in records if r['arm']==arm];per_class={}
 for cls in ('pcb1','macaroni1','capsules','cashew'):
  g=[r for r in group if r['class']==cls]
  if len(g)!=96 or len({r['image'] for r in g})!=32:raise ValueError('SPLIT_MISMATCH')
  per_class[cls]={'normal_norm':float(np.mean([r['normal_norm'] for r in g])),'noisy_norm':float(np.mean([r['noisy_norm'] for r in g])),'noise_l2':float(np.mean([r['perturbation_l2'] for r in g]))}
  for key in ('mean_logit','mean_probability'):
   per_class[cls][key+'_delta']={v:float(np.mean([r[key][v]-r[key]['normal'] for r in g])) for v in ('noisy','norm_matched','radial_only')}
 result[arm]={'per_class':per_class,'macro_logit_delta':{v:float(np.mean([x['mean_logit_delta'][v] for x in per_class.values()])) for v in ('noisy','norm_matched','radial_only')},'macro_probability_delta':{v:float(np.mean([x['mean_probability_delta'][v] for x in per_class.values()])) for v in ('noisy','norm_matched','radial_only')}}
out={'status':'COMPLETE','records_sha256':sha256(run/'records.json'),'analyzer_sha256':sha256(__file__),'max_normal_score_error':max_score,'max_norm_match_error':max_norm,'results':result,'scope':'Class-equal macro of 32 normal calibration images and 3 fixed seeds; those images were used for threshold calibration. Length matching changes direction/magnitude. No inference about real anomalies, overall causal mechanism or new method effectiveness.'}
save_json(run/'summary.json',out);print(json.dumps({'max_score_error':max_score,'max_norm_error':max_norm,'mlp':result['mlp']},indent=2))
