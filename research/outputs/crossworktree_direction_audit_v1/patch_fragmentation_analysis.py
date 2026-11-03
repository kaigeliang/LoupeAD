import json,hashlib,time
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
p=Path('research/outputs/crossworktree_direction_audit_v1');sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();start=time.monotonic();protocol=json.loads((p/'patch_fragmentation_protocol.json').read_text())
for n,h in protocol['inputs'].items():assert sha(p/n)==h
old=json.loads((p/'failure_size_proxy_audit.json').read_text());receipt=json.loads((p/'spatial_candidate_gap_result.json').read_text());lookup={r['image']:r for r in receipt['records']};rows=[];groups=[];checks=0
for r in old['rows']:
 rec=lookup[r['image']];f=Path('cache/spatial_candidate_gap')/rec['file'];assert sha(f)==rec['sha256'];checks+=1
 gt=np.load(f)['gt_fraction'];total=float(gt.sum());assert total>0
 rows.append({'image':r['image'],'category':r['category'],'hard':r['all_six_cost_above_10pct'],'total_fraction':total,'max_patch_share':float(gt.max())/total})
for cat in sorted({r['category'] for r in rows}):
 rr=[r for r in rows if r['category']==cat];edges=np.quantile([r['total_fraction'] for r in rr],[.25,.5,.75]);bins=[]
 for b in range(4):
  br=[r for r in rr if np.searchsorted(edges,r['total_fraction'],side='right')==b];y=[int(r['hard']) for r in br]
  if len(set(y))<2:continue
  scores=[[-r['max_patch_share'] for r in br],[-r['total_fraction'] for r in br]];aucs=[]
  for sc in scores:
   a=float(roc_auc_score(y,sc));pos=np.array(sc)[np.array(y)==1];neg=np.array(sc)[np.array(y)==0]
   pair=float(((pos[:,None]>neg).astype(float)+.5*(pos[:,None]==neg)).mean());assert abs(a-pair)<1e-12;checks+=1;aucs.append(a)
  bins.append({'bin':b,'n':len(br),'hard_n':sum(y),'fragment_auc':aucs[0],'negative_area_auc':aucs[1]})
 fa=float(np.mean([b['fragment_auc'] for b in bins])) if bins else None;aa=float(np.mean([b['negative_area_auc'] for b in bins])) if bins else None
 groups.append({'category':cat,'edges':edges.tolist(),'bins':bins,'fragment_auc':fa,'negative_area_auc':aa,'pass':bool(fa is not None and fa>=.6 and fa-aa>=.02)})
passed=sum(g['pass'] for g in groups);d={'status':'MOTIVATION_ELIGIBLE_NOT_METHOD_GO' if passed>=4 else 'STOP_FIXED_GEOMETRIC_PROXY','protocol_sha256':sha(p/'patch_fragmentation_protocol.json'),'source_script_sha256':sha(Path(__file__)),'checks':checks,'elapsed_seconds':time.monotonic()-start,'pass_count':passed,'categories':groups,'rows':rows}
assert len(rows)==600 and sum(r['hard'] for r in rows)==64
assert d['elapsed_seconds']<60
(p/'patch_fragmentation_result.json').write_text(json.dumps(d,indent=2)+'\n')
for g in groups:print(g['category'],g['fragment_auc'],g['negative_area_auc'],g['pass'])
print(d['status'],checks)
