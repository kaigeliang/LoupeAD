"""Classify observed source-label overlap; no new fit or threshold selection."""
import json,hashlib
from pathlib import Path
from collections import Counter,defaultdict
root=Path(__file__).resolve().parents[2];d=root/'research/outputs/crossworktree_direction_audit_v1'
load=lambda n:json.loads((d/n).read_text())
a=load('same_family_fullnormal_audit.json');t=load('extended_defect_type_join.json');groups={}
for name,rows in [('hard47',[x for x in a['rows'] if x['hard47']]),('common68',a['rows'])]:
 g=defaultdict(list)
 for x in rows:
  if len(x['types'])!=1:key='mixed'
  else:
   typ=x['types'][0];cov=x['source_image_type_counts']
   key='both_sources' if all(cov[arm][typ]>0 for arm in cov) else 'same_family_only' if cov['same_family'][typ]>0 and cov['cross_family'][typ]==0 else 'other'
  g[key].append(x)
 groups[name]={key:dict(n=len(xs),types=dict(Counter(y for x in xs for y in x['types'])),joint_hits={arm:sum(x['arms'][arm]['image_cost']<=.1 and x['arms'][arm]['gt_cost']<=.1 for x in xs) for arm in ['same_family','cross_family']}) for key,xs in g.items()}
pop={f:dict(Counter(typ for x in t['rows'] if x['category'].startswith(f) for typ in x['types'])) for f in ['macaroni','pcb']}
shared=sorted(set(pop['macaroni'])&set(pop['pcb']))
assert shared==['scratch']
assert groups['hard47']['same_family_only']['n']==41 and groups['hard47']['both_sources']['n']==3
hits=[x['image'] for x in a['rows'] if x['hard47'] and x['arms']['same_family']['image_cost']<=.1 and x['arms']['same_family']['gt_cost']<=.1]
assert len(hits)==4 and all(x.startswith('macaroni2/') for x in hits)
out=dict(status='CLOSEOUT_NO_CVPR_DIRECTION_GO',input_sha256={n:hashlib.sha256((d/n).read_bytes()).hexdigest() for n in ['same_family_fullnormal_audit.json','extended_defect_type_join.json']},groups=groups,whole_six_category_type_image_counts=pop,shared_named_types=shared,hard_joint_hits=hits,conclusion='Some common misses improve descriptively, but source defect-type availability remains confounded with family. Do not attribute improvement to family or propose a novel source router from this evidence.',limits=['Same names do not guarantee same morphology; different names do not prove absence of a related visual defect','Current six-category development pool cannot provide cross-family named-type matched examples for the dominant hard cases','GT peak and retrospective normal ranks are diagnostics, not segmentation correctness or independent deployment performance','No new training or threshold sweep; original positive result and all STOP preserved'],method_go=False)
(d/'same_family_closeout.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
