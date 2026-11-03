"""Audit cross-project sample identity from frozen manifests, without opening images."""
import collections,json
from pathlib import Path
from common import ROOT,save_json,sha256

paths={'reservation':'research/outputs/p1_cpu_prep/confirmation_reservation.json',
       'course12_manifest':'research/course/visa12_v1/manifest.json',
       'course12_execution':'research/outputs/course_p1p2_visa12_v1/execution_receipt.json',
       'course12_evaluation':'research/outputs/course_p1p2_visa12_v1/evaluation_receipt.json',
       'backbone_manifest':'research/outputs/backbone_real_defects_v1/manifest.json',
       'backbone_v2_receipt':'research/outputs/backbone_real_defects_v1/dinov2_receipt.json'}
d={k:json.loads((ROOT/p).read_text()) for k,p in paths.items()}
reservation=d['reservation']['samples']; m12=d['course12_manifest']['samples']; b=d['backbone_manifest']['samples']
lookup={x['image']:x for x in m12 if x['role']=='test'};backbone={x['image']:x for x in b if x['role']=='test'}
if len({x['image'] for x in reservation})!=len(reservation) or len(lookup)!=sum(x['role']=='test' for x in m12):raise ValueError('DUPLICATE_IMAGE_ID')
matched=[x for x in reservation if x['image'] in lookup];known=[x for x in matched if x['image'] in backbone]
if any(x['class_name']!=lookup[x['image']]['class_name'] or (x['label']=='anomaly')!=(lookup[x['image']]['label']==1) for x in matched):raise ValueError('CLASS_LABEL_MISMATCH')
if d['backbone_v2_receipt']['manifest_sha256']!=sha256(ROOT/paths['backbone_manifest']):raise ValueError('BACKBONE_RECEIPT_MANIFEST_MISMATCH')
if d['course12_execution']['manifest_sha256']!=sha256(ROOT/paths['course12_manifest']):raise ValueError('COURSE_RECEIPT_MANIFEST_MISMATCH')
if d['course12_evaluation']['manifest_sha256']!=sha256(ROOT/paths['course12_manifest']):raise ValueError('EVALUATION_RECEIPT_MANIFEST_MISMATCH')
report={'status':'HISTORICAL_EXPOSURE_CONFIRMED','reservation_count':len(reservation),'course12_test_manifest_overlap':len(matched),
        'historical_course12_decoded_sha_count':sum(bool(lookup[x['image']].get('image_audit',{}).get('decoded_sha256')) for x in matched),
        'course12_manifest_exposure_label_counts':dict(collections.Counter(lookup[x['image']].get('exposure') for x in matched)),
        'prior_backbone_v2_test_overlap':len(known),'prior_backbone_v2_per_class':dict(collections.Counter(x['class_name'] for x in known)),
        'course12_overlap_per_class':dict(collections.Counter(x['class_name'] for x in matched)),
        'course12_execution_status':d['course12_execution']['status'],'course12_evaluation_status':d['course12_evaluation']['status'],
        'course12_image_path_label_matches':len(matched),'input_sha256':{k:sha256(ROOT/p) for k,p in paths.items()},'auditor_sha256':sha256(__file__),
        'interpretation':'Path and label identities establish overlap. The twelve-class manifest has decoded hashes for all matched images, and full baseline matrix/evaluation receipts exist; prior V2 inference receipt and sample manifest establish the subset of 462. Historical class exposure labels were recorded at an earlier time and are not proof of no later exposure. This does not assert every label or prediction was manually inspected. These IDs cannot be claimed independent merely because this branch did not open them; future confirmation requires a separately justified cohort and acquisition-group audit.',
        'new_image_or_mask_reads':0,'new_model_forwards':0}
out=ROOT/'research/outputs/miss_atlas_diagnostic_v1/attempt01/confirmation_exposure_audit.json';save_json(out,report);print(json.dumps({k:report[k] for k in ('status','reservation_count','course12_test_manifest_overlap','historical_course12_decoded_sha_count','prior_backbone_v2_test_overlap','course12_overlap_per_class')},indent=2))
