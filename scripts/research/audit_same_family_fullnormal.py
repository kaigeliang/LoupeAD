"""Verify exact-fold replay, full-normal ranks, real-miss joins and source type coverage."""
import json,hashlib
from pathlib import Path
from collections import Counter
root=Path(__file__).resolve().parents[2];d=root/'research/outputs/crossworktree_direction_audit_v1'
load=lambda n:json.loads((d/n).read_text());sha=lambda n:hashlib.sha256((d/n).read_bytes()).hexdigest()
p=load('same_family_fullnormal_protocol.json');r=load('same_family_fullnormal_result.json');old=load('same_family_transfer_result.json');miss=load('common_miss_operating_point_audit.json');types={x['image']:x['types'] for x in load('extended_defect_type_join.json')['rows']}
assert r['protocol_sha256']==sha('same_family_fullnormal_protocol.json')
assert p['original_result_sha256']==sha('same_family_transfer_result.json')
assert r['script_sha256']==hashlib.sha256((root/'scripts/research/probe_same_family_fullnormal.py').read_bytes()).hexdigest()
idx={(x['arm'],x['image'],x['model_fold']):x for x in r['rows']};assert len(idx)==len(r['rows'])
errors=[];checks=0
for x in old['rows']:
 y=idx[x['arm'],x['image'],x['fold']]
 for k in ['score','maximum','gt_maximum','token_ap','token_auc']:
  if x[k] is not None:errors.append(abs(x[k]-y[k]));checks+=1
assert max(errors)<1e-12
models={(m['arm'],m['category'],m['fold']):m for m in p['models']}
pools={}
for x in r['rows']:
 if not x['label']:pools.setdefault((x['arm'],x['category'],x['model_fold']),[]).append(x)
for key,ns in pools.items():
 assert {n['image'] for n in ns}==set(miss['normal_pools'][key[1]])
 checks+=1
for x in r['rows']:
 if not x['label']:continue
 ns=pools[x['arm'],x['category'],x['model_fold']]
 assert x['normal_count']==len(ns)
 for cost,nk,qk in [('image_cost','score','score'),('gt_cost','maximum','gt_maximum')]:
  val=sum(n[nk]>=x[qk] for n in ns)/len(ns);assert abs(val-x[cost])<1e-12;checks+=1
hard={x['image'] for x in miss['rows'] if x['all_scores_cost_above_10pct']};common={x['image'] for x in miss['rows']};assert len(hard)==47 and len(common)==68
rows=[]
for k in sorted(common):
 a={arm:next(x for x in r['rows'] if x['image']==k and x['arm']==arm) for arm in ['same_family','cross_family']}
 coverage={}
 for arm,x in a.items():
  m=models[arm,x['category'],x['model_fold']]
  c=Counter(t for im in m['train'] for t in types.get(im,[]))
  coverage[arm]={t:c[t] for t in types[k]}
 rows.append(dict(image=k,category=a['same_family']['category'],hard47=k in hard,types=types[k],source_image_type_counts=coverage,arms={arm:{f:x[f] for f in ['token_ap','image_cost','gt_cost']} for arm,x in a.items()}))
summary={}
for name,keys in [('hard47',hard),('common68',common),('all600',{x['image'] for x in r['rows'] if x['label']})]:
 summary[name]={}
 for arm in ['same_family','cross_family']:
  rs=[x for x in r['rows'] if x['arm']==arm and x['image'] in keys]
  summary[name][arm]=dict(n=len(rs),mean_ap=sum(x['token_ap'] for x in rs)/len(rs),image_le10=sum(x['image_cost']<=.1 for x in rs),gt_le10=sum(x['gt_cost']<=.1 for x in rs),image_and_gt_le10=sum(x['image_cost']<=.1 and x['gt_cost']<=.1 for x in rs))
assert len([x for x in r['rows'] if x['label']])==1200
out=dict(status='FULL_NORMAL_REPLAY_AND_COMMON_MISS_JOIN_VERIFIED',input_sha256={n:sha(n) for n in ['same_family_fullnormal_result.json','same_family_transfer_result.json','common_miss_operating_point_audit.json','extended_defect_type_join.json']},checks=checks,max_original_prediction_error=max(errors),summaries=summary,rows=rows,limits=['Development only; normal pool contains historical calibration images','GT peak is oracle, not full defect localization or segmentation','Type names and image counts do not match morphology or annotated pixel exposure','Not a new method, no new gate, original STOP unchanged'],method_go=False)
(d/'same_family_fullnormal_audit.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k not in ['rows','input_sha256']},indent=2))
