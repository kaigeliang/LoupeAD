#!/usr/bin/env python3
"""CPU-only replay of frozen normal geometry receipts; no locator or inference run."""
import argparse
import hashlib
import json
import math
import statistics
import struct
import subprocess
from fractions import Fraction
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--source-root', type=Path, required=True)
ap.add_argument('--normal-root', type=Path, required=True)
ap.add_argument('--output', type=Path, required=True)
args = ap.parse_args()
root, rgbroot, output = args.source_root.resolve(), args.normal_root.resolve(), args.output.resolve()
if output.exists() or output.is_relative_to(root) or output.is_relative_to(rgbroot):
    raise ValueError('Use a fresh output outside both read-only source and normal roots')
prefix = 'research/outputs/p3_crop_boundary_v1/'
entry = prefix + 'moving_v1/'
hashes = {}

def data(rel):
    b = (root / rel).read_bytes()
    hashes[rel] = hashlib.sha256(b).hexdigest()
    return b

def read(rel):
    return json.loads(data(rel))

def require(ok, message):
    if not ok:
        raise AssertionError(message)

def jpeg_wh(b):
    """Read JPEG SOF dimensions only; pixels are neither decoded nor inspected."""
    require(b[:2] == b'\xff\xd8', 'Expected JPEG source')
    i = 2
    sof = {0xc0,0xc1,0xc2,0xc3,0xc5,0xc6,0xc7,0xc9,0xca,0xcb,0xcd,0xce,0xcf}
    while i < len(b):
        require(b[i] == 0xff, 'Malformed JPEG marker')
        while b[i] == 0xff:
            i += 1
        marker = b[i]; i += 1
        if marker in {0xd8,0xd9,0x01} or 0xd0 <= marker <= 0xd7:
            continue
        n = struct.unpack('>H', b[i:i+2])[0]
        if marker in sof:
            h, w = struct.unpack('>HH', b[i+3:i+7])
            return w, h
        i += n
    raise ValueError('No JPEG SOF dimensions')

def boxes(center, wh, offsets):
    if center is None:
        return None
    w,h = wh; cx,cy = center
    require(w > 0 and h > 0 and all(math.isfinite(v) for v in center), 'Invalid geometry')
    cw,ch = round(256*w/448), round(256*h/448)
    result = []
    for dy in (-offsets[1],offsets[1]):
        for dx in (-offsets[0],offsets[0]):
            x,y = round((cx+dx)*w/448-cw/2), round((cy+dy)*h/448-ch/2)
            result.append([x,y,x+cw,y+ch])
    return None if any(x<0 or y<0 or x1>w or y1>h for x,y,x1,y1 in result) else result

def canvas(b, wh):
    w,h = wh
    return [tuple(round(v*448/(w if i%2==0 else h)) for i,v in enumerate(t)) for t in b]

def intersect(a, b):
    r = max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])
    return r if r[0] < r[2] and r[1] < r[3] else None

def union_area(rects):
    """Independent exact rectangle sweep, no original raster/mask implementation."""
    rects = [r for r in rects if r and r[0] < r[2] and r[1] < r[3]]
    xx = sorted({v for r in rects for v in (r[0],r[2])})
    total = 0
    for left,right in zip(xx,xx[1:]):
        ys = sorted((r[1],r[3]) for r in rects if r[0] <= left and r[2] >= right)
        length = 0; start = stop = None
        for a,b in ys:
            if stop is None:
                start,stop = a,b
            elif a > stop:
                length += stop-start; start,stop = a,b
            else:
                stop = max(stop,b)
        if stop is not None:
            length += stop-start
        total += (right-left)*length
    return total

labels = read(entry+'normal_product_boxes.json')
protocol = read(prefix+'member_b/server_v2/b2_protocol.json')
params = read(prefix+'member_b/server_v2/b2_results/parameters.json')
plan = read(entry+'geometry_v2_plan.json')
experiment = read(entry+'experiment_plan.json')
receipts = {v:read(entry+n) for v,n in [('v1','geometry_receipt.json'),('v2','geometry_v2_receipt.json')]}
for rel in ['scripts/moving_crop/geometry.py','scripts/moving_crop/geometry_v2.py',
            'scripts/moving_crop/preflight.py','scripts/moving_crop/preflight_v2.py',
            'scripts/crop_boundary_server_v2/study_b2.py','scripts/moving_crop/run.py']:
    data(rel)
for rel, expected in experiment['source_sha256'].items():
    if rel in hashes:
        require(hashes[rel] == expected, 'Frozen source hash mismatch: '+rel)
for rel, expected in experiment['input_sha256'].items():
    if rel in hashes:
        require(hashes[rel] == expected, 'Frozen input hash mismatch: '+rel)
require(labels['status'] == 'MODEL_VISUALLY_REVIEWED', 'Annotation identity changed')
require('half-open' in labels['coordinates'], 'Envelope coordinate convention')
fit, validation = set(protocol['fit_ids']), set(protocol['validation_ids'])
refs = set(sum(protocol['references'].values(), []))
require(len(fit)==len(validation)==25 and len(refs)==12, 'Normal cohort sizes')
require(not (fit&validation or fit&refs or validation&refs), 'Normal cohort overlap')
require(all(len(v)==4 for v in protocol['references'].values()), 'K=4 reference budget')
require(protocol['normal_threshold_used'] is False and protocol['test_images_used'] is False, 'B2 source boundaries')
annotations = {r['image']:r for r in labels['rows']}
require(len(labels['rows'])==len(annotations)==62 and set(annotations)==fit|validation|refs, '62 exact normal IDs')
wh = {}; rgb_hashes = {}
for im,row in annotations.items():
    require('/Normal/' in im and '..' not in Path(im).parts, 'Non-normal or invalid source path')
    b = (rgbroot/im).read_bytes(); digest = hashlib.sha256(b).hexdigest()
    require(digest==row['rgb_sha256']==protocol['input_sha256']['rgb/'+im], 'RGB hash mismatch: '+im)
    wh[im] = jpeg_wh(b); rgb_hashes[im] = digest
    a = row['box_448']
    require(len(a)==4 and 0<=a[0]<a[2]<=448 and 0<=a[1]<a[3]<=448, 'Bad half-open normal box')

conditions = {'clean','dim_070','bright_130','shift_12_m8'}
all_replays = {}; max_coverage_error = 0.; source_quality_rejections = []
roundtrip_checks = 0; quantization_max_canvas = 0.
for version, receipt in receipts.items():
    offset = (32,16) if version=='v1' else (61,29)
    rel = 'scripts/moving_crop/geometry'+('' if version=='v1' else '_v2')+'.py'
    require(receipt['geometry_sha256']==hashes[rel], 'Geometry receipt source hash')
    require(receipt['annotation_sha256']==hashes[entry+'normal_product_boxes.json'], 'Annotation receipt hash')
    rows = receipt['rows']
    keys = [(r['image'],r['condition'],r['mode']) for r in rows]
    expected = {(im,c,m) for im in annotations for c in conditions for m in ('static','moving')}
    require(len(rows)==len(set(keys))==496 and set(keys)==expected, 'Complete 496 normal row matrix')
    clean_centers = {r['image']:r['center'] for r in rows if r['role']=='fit' and r['condition']=='clean' and r['mode']=='moving'}
    median = [statistics.median(c[ax] for c in clean_centers.values()) for ax in (0,1)]
    require(median==receipt['fixed_center'], 'Static center derived from 25 recorded clean-fit centers')
    replay = []
    for r in rows:
        im = r['image']; w,h=wh[im]; center=r['center']; role='fit' if im in fit else 'validation' if im in validation else 'reference'
        require(r['role']==role, 'Role assignment')
        if r['mode']=='static':
            require(center==receipt['fixed_center'], 'Static center changed')
        b = boxes(center,(w,h),offset)
        require(b==r['boxes'], 'Native box mismatch: '+str((version,im,r['condition'],r['mode'])))
        require(('out_of_bounds' in r['reasons'])==(b is None), 'Recorded OOB reason')
        require(r['reject']==bool(r['reasons']), 'Reject must preserve every reason')
        why=[s for s in r['reasons'] if s!='out_of_bounds']
        if why: source_quality_rejections.append(dict(version=version,image=im,condition=r['condition'],mode=r['mode'],reasons=why))
        cb = canvas(b,(w,h)) if b else []
        for native,rendered in zip(b or [],cb):
            require(0<=native[0]<native[2]<=w and 0<=native[1]<native[3]<=h, 'No clamp/padding invariant')
            for j,v in enumerate(native):
                quantization_max_canvas=max(quantization_max_canvas,abs(rendered[j]-v*448/(w if j%2==0 else h)))
            for ax in (0,1):
                lo, extent = native[ax],native[ax+2]-native[ax]
                for p in [Fraction(0),Fraction(447,2),Fraction(447)]:
                    x=lo+(p+Fraction(1,2))*extent/448-Fraction(1,2)
                    back=(x+Fraction(1,2)-lo)*448/extent-Fraction(1,2)
                    require(back==p, 'Continuous pixel-center affine round trip')
                    roundtrip_checks+=1
        safe=[(x+14,y+14,x1-14,y1-14) for x,y,x1,y1 in cb] if not r['reject'] else []
        dx,dy = (round(12*w/448)*448/w,round(-8*h/448)*448/h) if r['condition']=='shift_12_m8' else (0.,0.)
        a=annotations[im]['box_448']
        target=intersect(tuple(round(v+(dx if i%2==0 else dy)) for i,v in enumerate(a)),(0,0,448,448))
        require(target is not None,'No empty transported envelope')
        cover=union_area([intersect(s,target) for s in safe])/union_area([target])
        effective=1. if r['reject'] else cover
        error=max(abs(cover-r['safe_box_coverage']),abs(effective-r['effective_whole_fallback_coverage']))
        max_coverage_error=max(max_coverage_error,error)
        require(error<=1e-12,'Independent rectangle coverage mismatch')
        replay.append(dict(role=role,condition=r['condition'],mode=r['mode'],reject=r['reject'],safe_box_coverage=cover))
    group_checks=[]
    for c in receipt['checks']:
        rr=[r for r in replay if (r['role'],r['condition'],r['mode'])==(c['role'],c['condition'],c['mode'])]
        accepted=[r for r in rr if not r['reject']]
        nreject=sum(r['reject'] for r in rr); minimum=min([r['safe_box_coverage'] for r in accepted],default=0)
        passed=bool(accepted) and nreject/len(rr)<=.05 and minimum>=.99
        require((len(rr),nreject,minimum,passed)==(c['n'],c['reject'],c['min_accepted_coverage'],c['PASS']), 'Cell gate mismatch')
        group_checks.append(dict(c,reject_rate=nreject/len(rr)))
    require(len(group_checks)==24,'24 cohort/condition/mode cells')
    status='PASS' if all(c['PASS'] for c in group_checks) else 'NO_GO'
    require(status==receipt['status']=='NO_GO','Preserve frozen negative conclusion')
    all_replays[version]=dict(rows_replayed=len(replay),cells_replayed=len(group_checks),source_receipt_commit=receipt['source_commit'],original_status=receipt['status'],replayed_status=status,failed_cells=[c for c in group_checks if not c['PASS']],all_cell_checks=group_checks)

# Reconstruct v2 offsets from clean FIT envelopes and recorded centres only.
r1=receipts['v1']; fixed=r1['fixed_center']
cc={r['image']:r['center'] for r in r1['rows'] if r['role']=='fit' and r['condition']=='clean' and r['mode']=='moving'}
extent=[]; components=[]
for axis, stress in enumerate([12,8]):
    stat=max(max(fixed[axis]-annotations[im]['box_448'][axis],annotations[im]['box_448'][axis+2]-fixed[axis])+stress for im in fit)
    moving=max(max(c[axis]-annotations[im]['box_448'][axis],annotations[im]['box_448'][axis+2]-c[axis]) for im,c in cc.items())
    extent.append(max(stat,moving)+14+2)
    components.append(dict(static_plus_known_stress=stat,moving_clean_extent=moving,safe_margin=14,rounding_allowance=2))
require(max(abs(a-b) for a,b in zip(extent,plan['derived_half_extent']))<1e-8,'Frozen fit extent rounding')
require([math.ceil(e-128) for e in extent]==plan['offsets']==[61,29],'Fit-only v2 offsets')

# Newer compact receipts recover the twelve reference centres omitted from B2's
# older compact export. This checks stored records, not fresh locator output.
reference_medians = {}
for version, receipt in receipts.items():
    centers = {r['image']: r['center'] for r in receipt['rows']
               if r['role']=='reference' and r['condition']=='clean' and r['mode']=='moving'}
    require(set(centers)==refs, 'Twelve clean reference centres')
    reference_medians[version] = {}
    for seed, images in protocol['references'].items():
        median = [statistics.median(centers[im][axis] for im in images) for axis in (0,1)]
        require(median==params['reference_centers']['fit_occupancy_quantile'][seed],
                'B2 reference median changed')
        reference_medians[version][seed] = median

# Synthetic boundary/union checks test the specified geometry rather than detector behavior.
central=boxes([224,224],(448,448),(61,29))
require(central==[[35,67,291,323],[157,67,413,323],[35,125,291,381],[157,125,413,381]],'V2 canonical identity')
require(union_area(central)==378*314,'V2 raw union')
require(union_area([(x+14,y+14,x1-14,y1-14) for x,y,x1,y1 in central])==350*286,'V2 safe union')
for center,accepted in [([189,157],True),([259,291],True),([188,157],False),([260,291],False),([189,156],False),([259,292],False)]:
    require((boxes(center,(448,448),(61,29)) is not None)==accepted,'OOB boundary rejection')
require(union_area([(0,0,4,3),(2,1,5,4)])==17,'Overlapping half-open rectangles')
require(quantization_max_canvas<=.5+1e-12,'Canvas endpoint nearest rounding')

for rel,expected_hash in hashes.items():
    require(hashlib.sha256((root/rel).read_bytes()).hexdigest()==expected_hash,'Source changed during audit')
result={
 'audit_status':'PASS_RECEIPT_REPLAY_ONLY',
 'method_status':'v1 NO_GO and v2 NO_GO retained; no new method or gate',
 'scope':'62 previously exposed clean normal images only; file hashes and JPEG size headers read; recorded centers reused; no locator rerun, RGB pixel decoding, GPU/model/SSH/test/threshold-normal access',
 'source_head_at_finish':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
 'source_root':str(root),'normal_root':str(rgbroot),
 'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 'source_sha256':hashes,'normal_rgb_sha256':rgb_hashes,
 'normal_budget':{'fit_geometry':25,'internal_validation':25,'distinct_reference':12,'total_read':62,'K_per_seed':4,'seeds':[17,29,43],'normal_threshold_images_read':0,'test_images_read':0,'geometry_images_part_of_normal_fit':50,'additional_threshold_budget_in_detector_plan_not_read':50,'detector_normal_budget_all_seeds':112},
 'versions':all_replays,'max_coverage_absolute_error':max_coverage_error,
 'fit_offset_derivation':{'components':components,'half_extents':extent,'ceil_half_extent_minus_128':[math.ceil(e-128) for e in extent],'fit_only_images':25},
 'reference_medians_crosschecked_against_b2':reference_medians,
 'coordinate_checks':{'native_box_rows':992,'continuous_affine_roundtrip_checks':roundtrip_checks,'max_canvas_endpoint_rounding_error':quantization_max_canvas,'synthetic_v2_raw_union_area':378*314,'synthetic_v2_safe_union_area':350*286,'boundary_cases':6,'no_clamp_or_extra_input_padding':True},
 'recorded_locator_quality_rejections_not_rerun':source_quality_rejections,
 'limitations':[
  'MODEL_VISUALLY_REVIEWED envelopes are not human or official product ground truth; exact replay does not validate semantic coverage or edge-defect recall.',
  'Centers and locator rejection reasons are consumed from frozen receipts, not regenerated from RGB. Raw image hashes and dimensions are verified.',
  'Transported half-open boxes are rounded and clipped to the 448 canvas. Coverage denominator is the visible transported envelope; it is not full pre-shift product mass.',
  '14-pixel erosion acts after canvas projection, not in original pixels. Continuous affine round-trip is mathematical; bilinear resize and smoothing are not invertible.',
  'whole-only fallback coverage=1 means canvas availability, not successful object localization, defect detection, or preserved recall.',
  'The fusion keeps normalized whole outside safe support, but inside it averages half whole plus half crop; this does not lower-bound the whole score or guarantee edge recall after recalibration.',
  'Preflight propagates locator why to both static and moving modes; run.encode_views uses no locator rejection in static mode. Their policies differ conditionally; frozen normal rows currently show the recorded cases without rerunning the locator.',
  'No output from anomaly evaluation or post-hoc test selection was read. This audit neither changes nor relaxes either existing NO_GO.',
 ]
}
with output.open('x') as stream:
    stream.write(json.dumps(result,indent=2)+'\n')
print(json.dumps({'audit_status':result['audit_status'],'normal_images':len(wh),'max_coverage_absolute_error':max_coverage_error,'offsets':plan['offsets'],'versions':{v:{'rows':d['rows_replayed'],'status':d['replayed_status'],'failed_cells':len(d['failed_cells'])} for v,d in all_replays.items()},'output':str(output)},indent=2))
