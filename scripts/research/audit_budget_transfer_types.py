"""Audit actual selected source type coverage without refitting or reselection."""
import json,hashlib
from pathlib import Path
from statistics import mean
from collections import Counter
root=Path(__file__).resolve().parents[2]/'research/outputs/crossworktree_direction_audit_v1'
names=['budget_matched_transfer_protocol.json','budget_matched_transfer_result.json','extended_defect_type_join.json']
p,r,t=[json.loads((root/n).read_text()) for n in names]
types={x['image']:set(x['types']) for x in t['rows']}
models={(m['category'],m['fold'],m['arm']):m for m in p['models']}
support={k:Counter(v for image in m['train'] for v in types.get(image,set())) for k,m in models.items()}
rows={(x['image'],x['arm']):x for x in r['rows']};assert len(rows)==len(r['rows'])
pairs=[]
for (image,arm),w in rows.items():
 if arm!='within' or not w['label']:continue
 c=rows[image,'cross_family'];assert w['fold']==c['fold'] and w['normal_count']==c['normal_count']
 ts=types[image];counts={a:{v:support[w['category'],w['fold'],a][v] for v in sorted(ts)} for a in ['within','cross_family']}
 both=all(n>0 for d in counts.values() for n in d.values())
 pairs.append(dict(image=image,category=w['category'],fold=w['fold'],types=sorted(ts),source_counts=counts,all_types_seen_in_both=both,single_type=len(ts)==1,within_ap=w['token_ap'],cross_ap=c['token_ap'],gap=w['token_ap']-c['token_ap']))
assert len(pairs)==600
summary=[]
for cat in sorted({x['category'] for x in pairs}):
 for subset in ['all','all_types_seen_in_both','single_type_seen_in_both']:
  rs=[x for x in pairs if x['category']==cat and (subset=='all' or x['all_types_seen_in_both']) and (subset!='single_type_seen_in_both' or x['single_type'])]
  summary.append(dict(category=cat,subset=subset,n=len(rs),within_ap=mean(x['within_ap'] for x in rs) if rs else None,cross_ap=mean(x['cross_ap'] for x in rs) if rs else None,gap=mean(x['gap'] for x in rs) if rs else None,within_wins=sum(x['gap']>0 for x in rs)))
out=dict(status='POSTHOC_ACTUAL_SOURCE_TYPE_COVERAGE_DIAGNOSIS',inputs={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in names},script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),summaries=summary,rows=pairs,limits=['Source membership frozen before this audit; no data reselection or refit.','Same public type name does not certify same morphology, severity, material, or source acquisition.','Type labels are image-level filename joins; mixed-image token masks do not assign individual defect types.','Normal fold controls unchanged; no target-derived model selection or method GO.','Subset analysis is posthoc descriptive, not a new frozen acceptance test.'])
(root/'budget_transfer_type_coverage_audit.json').write_text(json.dumps(out,indent=2)+'\n')
for x in summary:
 if x['subset']=='single_type_seen_in_both':print(x)
