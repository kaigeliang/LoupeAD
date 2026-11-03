"""Freeze normal-fit identity from training metadata, independent of image content/scores."""
import hashlib,json
from pathlib import Path
from common import ROOT,OUT,save_json,sha256

manifest_path=ROOT/'research/course/visa12_v1/manifest.json';selected_path=OUT/'selection_manifest.json'
m=json.loads(manifest_path.read_text());prior=json.loads(selected_path.read_text())
lookup={x['image']:x for x in m['samples']};chosen={};used={x['image'] for x in prior['samples']}
if len(lookup)!=len(m['samples']):raise ValueError('MANIFEST_ID_DUPLICATE')
for cls in sorted(prior['classes']):
    pool=[x for x in m['samples'] if x['class_name']==cls and x['role']=='train' and x['official_split']=='train' and x['label']==0 and x['image'] not in used]
    pool.sort(key=lambda x:(hashlib.sha256(('spatial-scan-fit-v1|'+x['image']).encode()).hexdigest(),x['image']))
    if len(pool)<32:raise ValueError('INSUFFICIENT_TRAIN_NORMALS')
    chosen[cls]=[{'image':x['image'],'sha256':x['image_audit']['sha256'],'decoded_sha256':x['image_audit']['decoded_sha256']} for x in pool[:32]]
all_fit=[x for xs in chosen.values() for x in xs];old=[lookup[x['image']] for x in prior['samples']]
for field in ('sha256','decoded_sha256'):
    a=[x[field] for x in all_fit];b={x['image_audit'][field] for x in old}
    if len(a)!=len(set(a)) or set(a)&b:raise ValueError('FIT_CONTENT_DUPLICATE_OR_OVERLAP:'+field)
output={'status':'FROZEN_NORMAL_TRAIN_FIT_IDS','classes':chosen,'fit_per_class':32,'fit_total':len(all_fit),
        'selection':'training role only, exclude all existing reference/calibration/development paths; SHA256(spatial-scan-fit-v1|path) ascending, first32; metadata only, no GT or score based selection',
        'identity_checks':'path, file SHA and decoded SHA exclude existing selected identities; near-duplicate and acquisition-group independence unknown',
        'source_manifest_sha256':sha256(manifest_path),'prior_selection_sha256':sha256(selected_path),'script_sha256':sha256(__file__),
        'new_image_reads':0,'new_model_forwards':0,'confirmation_reads':0}
save_json(ROOT/'research/outputs/scan_readout_screen_v1/normal_fit_manifest.json',output)
print(json.dumps({'status':output['status'],'fit_total':len(all_fit),'path_and_content_overlap':0},indent=2))
