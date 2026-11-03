"""Recompute saved ranks, sampling isolation, summaries and frozen diagnostic gate."""
import hashlib
import json
import math
from pathlib import Path
root=Path(__file__).resolve().parents[2]
d=root/'research/outputs/crossworktree_direction_audit_v1'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
p=json.loads((d/'same_family_transfer_protocol.json').read_text())
r=json.loads((d/'same_family_transfer_result.json').read_text())
b=json.loads((d/'feature_readout_probe_protocol.json').read_text())
old=json.loads((d/'budget_matched_transfer_result.json').read_text())
assert r['protocol_sha256']==sha(d/'same_family_transfer_protocol.json')
assert r['script_sha256']==sha(root/'scripts/research/probe_same_family_transfer.py')
assert p['cross_result_sha256']==sha(d/'budget_matched_transfer_result.json')
cases={x['image']:x for x in b['cases']};checks=0
family=lambda c:'macaroni' if c.startswith('macaroni') else 'pcb'
for m in p['models']:
 assert len(set(m['train']))==40 and not set(m['train'])&set(m['test'])
 assert sum(cases[k]['label'] for k in m['train'])==20
 assert all(cases[k]['category']!=m['category'] and family(cases[k]['category'])==family(m['category']) and cases[k]['fold']!=m['fold'] for k in m['train'])
 assert set(m['test'])=={k for k,v in cases.items() if v['category']==m['category'] and v['fold']==m['fold']}
 checks+=5
cross=[x for x in r['rows'] if x['arm']=='cross_family']
assert cross==[x for x in old['rows'] if x['arm']=='cross_family'];checks+=1
assert len(r['rows'])==2404
errors=[]
for x in r['rows']:
 if not x['label']:continue
 ns=[n for n in r['rows'] if not n['label'] and n['category']==x['category'] and n['fold']==x['fold'] and n['arm']==x['arm']]
 assert x['normal_count']==len(ns)
 for field,key,q in [('image_cost','score','score'),('gt_cost','maximum','gt_maximum')]:
  v=sum(n[key]>=x[q] for n in ns)/len(ns);errors.append(abs(v-x[field]));checks+=1
for s in r['summaries']:
 a={arm:[x for x in r['rows'] if x['label'] and x['category']==s['category'] and x['arm']==arm] for arm in ['same_family','cross_family']}
 for arm,rows in a.items():
  assert len(rows)==100
  errors.append(abs(math.fsum(x['token_ap'] for x in rows)/100-s['arms'][arm]['mean_ap']))
  for metric in ['image','gt']:
   assert sum(x[metric+'_cost']<=.1 for x in rows)==s['arms'][arm][metric+'_cost_le10'];checks+=1
 errors.append(abs(s['arms']['same_family']['mean_ap']-s['arms']['cross_family']['mean_ap']-s['mean_ap_gap']))
 checks+=3
assert max(errors)<1e-12
counts={a:{k:sum(s['arms'][a][k] for s in r['summaries']) for k in ['image_cost_le10','gt_cost_le10']} for a in ['same_family','cross_family']}
passed=sum(s['mean_ap_gap']>=.1 for s in r['summaries'])>=4 and all(counts['same_family'][k]>=counts['cross_family'][k] for k in counts['same_family'])
out=dict(status='SAVED_ROWS_AND_PROTOCOL_AUDIT_PASS',result_sha256=sha(d/'same_family_transfer_result.json'),checks=checks,max_error=max(errors),counts=counts,diagnostic_gate_passed=passed,method_go=False,limitations=['No independent ridge refit or encoder rerun','Fold-normal retrospective ranks, not held-out deployment FPR','No defect-type or morphology matching'])
(d/'same_family_transfer_audit.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
