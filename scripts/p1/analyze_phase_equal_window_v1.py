"""Preregistered equal-token follow-up; checks replay of prior diagnostic."""
import argparse,json,statistics,math
from collections import defaultdict
from pathlib import Path
from common import save_json,sha256
p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('old',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
d=json.loads(a.raw.read_text());old=json.loads(a.old.read_text());groups=defaultdict(dict);previous={}
for r in old['rows']:
 key=tuple(r[x] for x in ('class','image','seed','shift','kind'))
 if key in previous:raise ValueError('OLD_DUPLICATE')
 previous[key]=r
max_err=0.0
for r in d['rows']:
 key=tuple(r[x] for x in ('class','image','seed','shift','kind'));prev=previous[key]
 for k in ('support_mean','support_max','support_sum'):
  max_err=max(max_err,abs(r[k]-prev[k]))
 group=key[:4]
 if key[4] in groups[group]:raise ValueError('DUPLICATE')
 groups[group][key[4]]=r
if len(d['rows'])!=576 or len(groups)!=288 or d['forward_images']!=568 or len(previous)!=576:raise ValueError('CARDINALITY')
if d['locations']!=old['locations'] or max_err>2e-5:raise ValueError('REPLAY_MISMATCH')
if len(d['perturbation_checks'])!=32 or any(x['outside_max']>1e-6 or x['changed_channel_pixels']==0 for x in d['perturbation_checks']):raise ValueError('INTERVENTION')
response={}
for k,pr in groups.items():
 if set(pr)!={'clean','synthetic'}:raise ValueError('MISSING_PAIR')
 clean,syn=pr['clean'],pr['synthetic']
 if len(clean['window_distances'])!=4 or clean['window_indices']!=syn['window_indices']:raise ValueError('WINDOW_MISMATCH')
 if clean['support_patch_count']!=(1 if k[3]==7 else 4):raise ValueError('SUPPORT_GEOMETRY')
 c=clean['window_distances'];q=syn['window_distances'];response[k]={'mean':statistics.mean(q)-statistics.mean(c),'max':max(q)-max(c),'mean_paired':statistics.mean(x-y for x,y in zip(q,c))}
classes=('capsules','cashew','macaroni1','pcb1');seeds=(17,29,43);result={}
for seed in seeds:
 result[str(seed)]={}
 for cls in classes:
  ims=sorted({k[1] for k in response if k[0]==cls and k[2]==seed})
  if len(ims)!=8:raise ValueError('IMAGE_COUNT')
  result[str(seed)][cls]={}
  for metric in ('mean','max','mean_paired'):
   means={str(s):statistics.mean(response[cls,im,seed,s][metric] for im in ims) for s in (0,7,14)}
   means.update({'delta_7_vs_0':means['7']-means['0'],'delta_7_vs_14':means['7']-means['14']});result[str(seed)][cls][metric]=means
passing=[s for s in seeds if sum(result[str(s)][c]['mean']['delta_7_vs_0']>.005 and result[str(s)][c]['mean']['delta_7_vs_14']>.005 for c in classes)>=3]
save_json(a.output,{'status':'DESCRIPTIVE_SUPPORT' if len(passing)>=2 else 'NO_SUPPORT','passing_seeds':passing,'class_seed_results':result,'raw_sha256':sha256(a.raw),'prior_raw_sha256':sha256(a.old),'old_support_replay_max_abs':max_err,'faiss_max_abs':max(x['max_abs'] for x in d['parity']),'outside_intervention_max':max(x['outside_max'] for x in d['perturbation_checks']),'interpretation':'Adaptive follow-up on same normal images and synthetic intervention; equal-token control does not isolate position, context, clipping or establish real-defect performance.'})
