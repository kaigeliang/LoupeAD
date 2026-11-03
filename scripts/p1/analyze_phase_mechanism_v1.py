"""Apply the precommitted descriptive phase gate to frozen raw scores."""
import argparse, json, statistics
from collections import defaultdict
from pathlib import Path
from common import save_json,sha256
p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
d=json.loads(a.raw.read_text());rows=d['rows'];groups=defaultdict(dict)
for r in rows:
 k=(r['class'],r['image'],r['seed'],r['shift']);typ=r['kind']
 if typ in groups[k]:raise ValueError('DUPLICATE_ROW')
 groups[k][typ]=r
if len(rows)!=576 or len(groups)!=288 or d['forward_images']!=568:raise ValueError('CARDINALITY')
resp={}
for k,v in groups.items():
 if set(v)!={'clean','synthetic'}:raise ValueError('MISSING_PAIR')
 if v['clean']['support_patch_count']!=v['synthetic']['support_patch_count']:raise ValueError('SUPPORT_MISMATCH')
 if v['clean']['support_patch_count']!=(1 if k[3]==7 else 4):raise ValueError('GEOMETRY_MISMATCH')
 resp[k]={metric:v['synthetic']['support_'+metric]-v['clean']['support_'+metric] for metric in ('mean','max','sum')}
classes=('capsules','cashew','macaroni1','pcb1');seeds=(17,29,43);result={}
for seed in seeds:
 result[str(seed)]={}
 for cls in classes:
  ims=sorted({k[1] for k in resp if k[0]==cls and k[2]==seed})
  if len(ims)!=8:raise ValueError('IMAGE_COUNT')
  result[str(seed)][cls]={}
  for metric in ('mean','max','sum'):
   means={str(s):statistics.mean(resp[cls,im,seed,s][metric] for im in ims) for s in (0,7,14)}
   means['delta_7_vs_mean_0_14']=means['7']-(means['0']+means['14'])/2
   result[str(seed)][cls][metric]=means
pass_seeds=[s for s in seeds if sum(result[str(s)][c]['mean']['delta_7_vs_mean_0_14']>.005 for c in classes)>=3]
save_json(a.output,{'status':'DESCRIPTIVE_SUPPORT' if len(pass_seeds)>=2 else 'NO_SUPPORT','passing_seeds':pass_seeds,'class_seed_results':result,'raw_sha256':sha256(a.raw),'forward_images':d['forward_images'],'parity_max_abs':max(x['max_abs'] for x in d['parity']),'interpretation':'Normal-only synthetic diagnostic; support-size differences, positional embeddings and context prevent causal attribution and do not establish real defect performance.'})
