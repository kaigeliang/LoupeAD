"""Freeze MVTec development subset from existing metadata, independent of results."""
import hashlib,json
from pathlib import Path
from common import ROOT,save_json,sha256

source=ROOT/'research/course/mvtec_ad_v1/manifest.json';m=json.loads(source.read_text());classes=sorted(m['classes'],key=lambda c:hashlib.sha256(('mvtec-tta-screen-v1|'+c).encode()).hexdigest())[:4]
lookup={r['image']:r for r in m['samples']};result={};image_records=[]
for cls in classes:
 spec=m['classes'][cls];refs={str(seed):spec['references'][str(seed)]['4'] for seed in (17,29,43)};cal=spec['calibration']
 queries={}
 for y in (0,1):
  paths=[r['image'] for r in m['samples'] if r['class_name']==cls and r['role']=='test' and r['label']==y]
  paths.sort(key=lambda x:(hashlib.sha256(('mvtec-tta-query-v1|'+x).encode()).hexdigest(),x))
  if len(paths)<12:raise ValueError('INSUFFICIENT_TEST')
  queries[str(y)]=paths[:12]
 refset={p for values in refs.values() for p in values};all_paths=refset|set(cal)|set(queries['0'])|set(queries['1'])
 if len(cal)!=20 or any(len(set(v))!=4 for v in refs.values()) or refset&set(cal) or (refset|set(cal))&(set(queries['0'])|set(queries['1'])):raise ValueError('ROLE_OVERLAP')
 result[cls]={'references':refs,'calibration':cal,'queries':queries,'reference_unique':len(refset)}
 for path in sorted(all_paths):
  r=lookup[path];role='reference' if path in refset else ('calibration' if path in cal else 'development_query')
  image_records.append({'class':cls,'image':path,'role':role,'label':r['label'],'sha256':r['image_audit']['sha256'],'decoded_sha256':r['image_audit']['decoded_sha256']})
assert len({x['image'] for x in image_records})==len(image_records)
# Dataset-wide exact duplicate status is a historical audit; do not infer acquisition-group independence.
out={'status':'DEVELOPMENT_SELECTION_FROZEN','classes':result,'samples':image_records,'class_rule':'first four SHA256(mvtec-tta-screen-v1|class), from all 15 class keys',
     'query_rule':'per class and label, first twelve SHA256(mvtec-tta-query-v1|path)',
     'source_manifest_sha256':sha256(source),'selector_sha256':sha256(__file__),
     'scope':'MVTec images and labels have prior project exposure, not independent confirmation. Metadata-only selection; no image or mask read and no VisA reserved image used.'}
save_json(ROOT/'research/outputs/mvtec_query_rotation_screen_v1/selection.json',out)
print(json.dumps({'classes':classes,'selected_images':len(image_records),'unique_reference_counts':{c:result[c]['reference_unique'] for c in classes}},indent=2))
