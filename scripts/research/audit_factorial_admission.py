"""Metadata-only bounded admission audit. No fitting or model inference."""
from pathlib import Path
import json,itertools,collections,hashlib,statistics
root=Path(__file__).resolve().parents[2];d=root/'research/outputs/crossworktree_direction_audit_v1';cache=root/'cache/factorial_admission'
paths=[root/'research/course/mvtec_ad_v1/manifest.json',root/'research/outputs/defect_type_diagnosis_v1/image_join.json',d/'extended_defect_type_join.json']
m=json.loads(paths[0].read_text());v=json.loads(paths[1].read_text())+json.loads(paths[2].read_text())['rows']
counts={name:collections.defaultdict(collections.Counter) for name in ['mvtec','visa']};cells=collections.defaultdict(list)
for x in m['samples']:
 if x['label']:
  c=x['class_name'];t=x['image'].split('/')[2];counts['mvtec'][c][t]+=1;cells[c,t].append(x)
for x in v:
 if x.get('label',1) and len(x['types'])==1:counts['visa'][x.get('category',x.get('class_name'))][x['types'][0]]+=1
rectangles={}
for name,cs in counts.items():
 out=[]
 for a,b in itertools.combinations(cs,2):
  for t,u in itertools.combinations(sorted(cs[a].keys()&cs[b].keys()),2):
   ns=[cs[a][t],cs[a][u],cs[b][t],cs[b][u]]
   if min(ns)>=20:out.append(dict(products=[a,b],types=[t,u],counts=ns))
 rectangles[name]=out
assert len(rectangles['mvtec'])==2 and len(rectangles['visa'])==2
areas=[]
for rect in rectangles['mvtec']:
 for t in rect['types']:
  vals={c:[x['mask_audit']['positive_pixels']/(x['image_audit']['size_wh'][0]*x['image_audit']['size_wh'][1]) for x in cells[c,t]] for c in rect['products']}
  lo=max(min(x) for x in vals.values());hi=min(max(x) for x in vals.values())
  areas.append(dict(products=rect['products'],type=t,common_range=[lo,hi],retained_counts={c:sum(lo<=x<=hi for x in xs) for c,xs in vals.items()},medians={c:statistics.median(xs) for c,xs in vals.items()}))
visual=json.loads((cache/'factorial_admission_panel.json').read_text());by={x['image']:x for x in m['samples']}
for x in visual:
 assert x['sha256']==by[x['image']]['image_audit']['sha256'];assert x['mask_sha256']==by[x['image']]['mask_audit']['sha256']
r=dict(status='CLOSE_CURRENT_CANDIDATE_NO_TRAINING',input_sha256={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},label_rectangles=rectangles,mvtec_area_diagnostic=areas,visual_records=visual,panel_sha256=hashlib.sha256((cache/'factorial_admission_panel.png').read_bytes()).hexdigest(),visual_review='MODEL_VISUALLY_REVIEWED: 14 lexicographically first examples, RGB and GT-bbox crop. Capsule cracks include shell breakage, pill cracks are edge notches; scratches range from thin lines to broad metal abrasion; color spots differ. Illustrative, not full morphology equivalence assessment.',data_verdict='Label-level crossings feasible; mechanism and normal-appearance controls NOT_ESTABLISHED. No inference of impossibility for all public data.',area_limit='Posthoc diagnostic, not a new frozen rejection threshold; fraction of image area is not object-relative physical severity. Does not enumerate all possible mixtures or synonyms.',sources=[dict(url='https://arxiv.org/html/2203.14506',read_scope='Sections4.2-4.4, Appendix A.2 and C.3 text/Table9',finding='DRA separates known/unseen anomaly tests and evaluates cross-domain transfer with normal-target adaptation. Not the proposed fully crossed design.'),dict(url='https://arxiv.org/html/2604.02905v1',read_scope='Sections4.1.1-4.1.2, Appendix A.1-A.2 text',finding='InsA splits defect classes within four datasets and tests three separate domains. Uses labeled defect exemplars and removes normal images; not normal-reference FPR evaluation.' )],novelty_verdict='Adjacent questions established; exact equivalence not demonstrated, and novelty not established by absence of a matching paper in this bounded review.',decision='Close this candidate under the agreed admission gate; preserve diagnostic findings, do not train, relabel, expand budget or start another direction.',new_training_runs=0,new_encoder_forwards=0)
(d/'factorial_admission_result.json').write_text(json.dumps(r,indent=2)+'\n');print('CLOSE; 2 MVTec and 2 VisA label rectangles; 14 source RGB/mask hash pairs verified; no training')
