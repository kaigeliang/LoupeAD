"""Freeze three disjoint new reference sets using only training metadata."""
import hashlib,json
from common import ROOT,save_json,sha256
source=ROOT/'research/course/mvtec_ad_v1/manifest.json'; old=ROOT/'research/outputs/mvtec_rotation_expanded_v1/selection.json'
m=json.loads(source.read_text()); prior=json.loads(old.read_text()); samples=[x for x in prior['samples'] if x['role']!='reference']; classes={}
lookup={x['image']:x for x in m['samples']}
for cls,spec in prior['classes'].items():
 forbidden=set(spec['calibration'])|{r for group in spec['references'].values() for r in group}
 pool=[x['image'] for x in m['samples'] if x['class_name']==cls and x['role']=='train' and x['label']==0 and x['image'] not in forbidden]
 refs={}
 for seed in (59,71,83):
  ranked=sorted(pool,key=lambda p:hashlib.sha256(f'mvtec-newrefs-v1|{seed}|{p}'.encode()).hexdigest())
  picked=ranked[:4]
  if len(picked)!=4:raise ValueError('INSUFFICIENT_NORMAL_REFERENCES')
  refs[str(seed)]=picked; pool=[p for p in pool if p not in picked]
 for image in sorted({x for a in refs.values() for x in a}):
  x=lookup[image];samples.append({'class':cls,'image':image,'role':'reference','label':0,'image_sha256':x['image_audit']['sha256'],'mask':None,'mask_sha256':None})
 classes[cls]={'references':refs,'calibration':spec['calibration'],'queries':spec['queries'],'reference_unique':12}
counts={'classes':len(classes),'reference_unique':sum(x['role']=='reference' for x in samples),'calibration':sum(x['role']=='calibration' for x in samples),'development_query':sum(x['role']=='development_query' for x in samples)}
if counts!={'classes':15,'reference_unique':180,'calibration':300,'development_query':1629}:raise ValueError('COUNT_MISMATCH')
out={'status':'HISTORICALLY_EXPOSED_DEVELOPMENT_SELECTION','classes':classes,'samples':samples,'counts':counts,'source_manifest_sha256':sha256(source),'old_selection_sha256':sha256(old),'selector_sha256':sha256(__file__),'scope':'New references selected without replacement across the three sets and excluding all prior references and fixed calibration. Same historically exposed development queries; no independent confirmation.'}
save_json(ROOT/'research/outputs/mvtec_rotation_newrefs_v1/selection.json',out);print(json.dumps(counts))
