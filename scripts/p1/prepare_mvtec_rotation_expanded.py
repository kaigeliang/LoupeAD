"""Freeze the remaining historically exposed MVTec test roles by metadata."""
import json
from pathlib import Path
from common import ROOT,save_json,sha256
source=ROOT/'research/course/mvtec_ad_v1/manifest.json';first=ROOT/'research/outputs/mvtec_query_rotation_screen_v1/selection.json'
m=json.loads(source.read_text());s=json.loads(first.read_text());exclude={r['image'] for r in s['samples'] if r['role']=='development_query'}
if len(exclude)!=96:raise ValueError('SCREEN_EXCLUSION_MISMATCH')
lookup={x['image']:x for x in m['samples']};classes={};samples=[]
for cls,spec in sorted(m['classes'].items()):
 refs={str(seed):spec['references'][str(seed)]['4'] for seed in (17,29,43)};refset={x for values in refs.values() for x in values};cal=spec['calibration']
 dev=[x for x in m['samples'] if x['class_name']==cls and x['role']=='test' and x['image'] not in exclude]
 if len(cal)!=20 or len(refset&set(cal)) or any(len(v)!=4 for v in refs.values()):raise ValueError('REFERENCE_SPLIT_MISMATCH')
 if not any(x['label']==0 for x in dev) or not any(x['label']==1 for x in dev):raise ValueError('MISSING_CLASS_LABEL')
 classes[cls]={'references':refs,'calibration':cal,'queries':[x['image'] for x in dev],'reference_unique':len(refset)}
 for name in sorted(refset|set(cal)|{x['image'] for x in dev}):
  x=lookup[name];role='reference' if name in refset else ('calibration' if name in cal else 'development_query')
  samples.append({'class':cls,'image':name,'role':role,'label':x['label'],'image_sha256':x['image_audit']['sha256'],
                  'mask':x['mask'] if role=='development_query' else None,
                  'mask_sha256':x['mask_audit']['sha256'] if role=='development_query' and x.get('mask') else None})
if len(classes)!=15 or len(exclude&{x['image'] for x in samples})!=0:raise ValueError('EXCLUSION_FAIL')
counts={'classes':15,'reference_unique':sum(x['reference_unique'] for x in classes.values()),'calibration':sum(x['role']=='calibration' for x in samples),
        'development_query':sum(x['role']=='development_query' for x in samples),'normal_query':sum(x['role']=='development_query' and x['label']==0 for x in samples),
        'anomaly_query':sum(x['role']=='development_query' and x['label']==1 for x in samples),'prior_screen_excluded':len(exclude)}
if counts!={'classes':15,'reference_unique':170,'calibration':300,'development_query':1629,'normal_query':419,'anomaly_query':1210,'prior_screen_excluded':96}:raise ValueError('EXPECTED_COUNT_MISMATCH')
out={'status':'HISTORICALLY_EXPOSED_DEVELOPMENT_SELECTION','classes':classes,'samples':samples,'counts':counts,'source_manifest_sha256':sha256(source),
     'prior_screen_selection_sha256':sha256(first),'selector_sha256':sha256(__file__),
     'scope':'All remaining MVTec official test-role IDs after excluding the prior 96 screening query IDs. Existing project has evaluated these categories/images; not independent confirmation. All MVTec data are development, no VisA reservation used.'}
save_json(ROOT/'research/outputs/mvtec_rotation_expanded_v1/selection.json',out);print(json.dumps(counts,indent=2))
