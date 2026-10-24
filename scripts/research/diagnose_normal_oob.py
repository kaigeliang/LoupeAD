#!/usr/bin/env python3
"""Read-only analytic diagnosis of frozen v2 normal OOB; no locator/model run."""
import argparse
import hashlib
import json
import math
import struct
import subprocess
from fractions import Fraction
from pathlib import Path

ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--prior-audit',type=Path,required=True)
ap.add_argument('--source-root',type=Path,required=True)
ap.add_argument('--normal-root',type=Path,required=True)
ap.add_argument('--output',type=Path,required=True)
a=ap.parse_args()
root,nroot,out=a.source_root.resolve(),a.normal_root.resolve(),a.output.resolve()
if out.exists() or out.is_relative_to(root) or out.is_relative_to(nroot):
    raise ValueError('Use a fresh output outside both read-only source roots')
def check(ok,msg):
    if not ok: raise AssertionError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
prior_bytes=a.prior_audit.read_bytes();prior=json.loads(prior_bytes)
check(prior['audit_status']=='PASS_RECEIPT_REPLAY_ONLY','Expected completed independent normal replay')
pins=prior['source_sha256']
for rel,expected in pins.items():check(sha((root/rel).read_bytes())==expected,'Source hash drift: '+rel)
def read(rel):
    check(rel in pins,'Only previously authenticated source inputs allowed')
    return json.loads((root/rel).read_text())
base='research/outputs/p3_crop_boundary_v1/'
v1=read(base+'moving_v1/geometry_receipt.json')
v2=read(base+'moving_v1/geometry_v2_receipt.json')
ann=read(base+'moving_v1/normal_product_boxes.json')
plan=read(base+'moving_v1/geometry_v2_plan.json')
check(v1['status']==v2['status']=='NO_GO','Preserve original NO_GO')
check(plan['offsets']==[61,29],'No geometry parameter change')

def jpeg_wh(b):
    check(b[:2]==b'\xff\xd8','Expected JPEG')
    i=2;sof={0xc0,0xc1,0xc2,0xc3,0xc5,0xc6,0xc7,0xc9,0xca,0xcb,0xcd,0xce,0xcf}
    while i<len(b):
        check(b[i]==255,'Bad JPEG marker')
        while b[i]==255:i+=1
        marker=b[i];i+=1
        if marker in {0xd8,0xd9,1} or 0xd0<=marker<=0xd7:continue
        n=struct.unpack('>H',b[i:i+2])[0]
        if marker in sof:
            h,w=struct.unpack('>HH',b[i+3:i+7]);return w,h
        i+=n
    raise ValueError('JPEG has no dimensions')

sizes={}
for r in ann['rows']:
    im=r['image'];check('/Normal/' in im and '..' not in Path(im).parts,'Normal path only')
    b=(nroot/im).read_bytes()
    check(sha(b)==r['rgb_sha256']==prior['normal_rgb_sha256'][im],'Normal RGB hash changed')
    sizes[im]=jpeg_wh(b)
check(len(sizes)==62,'Exactly 62 previously exposed normals')

def interval(n,offset):
    # round(z)>=0 iff z>=-1/2. round(z)<=N admits N+1/2 iff N is even.
    tile=round(256*n/448)
    low=Fraction(offset)+Fraction(tile-1,2)*448/n
    high=Fraction(448)-low
    return low,high,(n-tile)%2==0,tile

def allowed(center,wh):
    result=True
    for c,n,offset in zip(center,wh,(61,29)):
        lo,hi,closed,_=interval(n,offset);f=Fraction.from_float(float(c))
        result=result and f>=lo and (f<=hi if closed else f<hi)
    return result

def literal_boxes(center,wh,offsets=(61,29)):
    # Literal frozen floating-point formula. Unlike boxes(), retain OOB boxes for diagnosis.
    w,h=wh;cw,ch=round(256*w/448),round(256*h/448);cx,cy=center
    result=[]
    for dy in (-offsets[1],offsets[1]):
        for dx in (-offsets[0],offsets[0]):
            x,y=round((cx+dx)*w/448-cw/2),round((cy+dy)*h/448-ch/2)
            result.append([x,y,x+cw,y+ch])
    return result

def overflow(center,wh):
    b=literal_boxes(center,wh);w,h=wh
    amounts={'left':max(0,-min(t[0] for t in b)),
             'right':max(0,max(t[2] for t in b)-w),
             'top':max(0,-min(t[1] for t in b)),
             'bottom':max(0,max(t[3] for t in b)-h)}
    bad={k:v for k,v in amounts.items() if v}
    check((not bad)==allowed(center,wh),'Exact interval and literal source formula disagree')
    return bad,b

def endpoint_record(n,offset):
    lo,hi,closed,tile=interval(n,offset)
    N=n-tile
    # Exact ties-to-even boundary proof, independent of floating approximation.
    check(round(Fraction(-1,2))==0,'Lower boundary ties-to-even')
    check((round(Fraction(2*N+1,2))<=N)==closed,'Upper boundary parity')
    for p,expected in [(lo,True),(lo-Fraction(1,10**6),False),(hi,closed),(hi+Fraction(1,10**6),False)]:
        left=round((p-offset)*n/448-Fraction(tile,2))
        right=round((p+offset)*n/448-Fraction(tile,2))+tile
        check((left>=0 and right<=n)==expected,'Exact analytic endpoint')
    return {'source_pixels':n,'tile_pixels':tile,'lower_canvas':float(lo),'upper_canvas':float(hi),
            'lower_fraction':str(lo),'upper_fraction':str(hi),'lower_inclusive':True,'upper_inclusive':closed,
            'max_origin_native':N,'upper_tie_rounds_inward':closed}

intervals={f'{w}x{h}':{'x':endpoint_record(w,61),'y':endpoint_record(h,29)} for w,h in sorted(set(sizes.values()))}
old={(r['image'],r['condition'],r['mode']):r for r in v1['rows']}
lookup={(r['image'],r['condition'],r['mode']):r for r in v2['rows']}
check(len(lookup)==len(v2['rows'])==496,'Complete unique v2 normal matrix')
failures=[];analytic_disagreement=[];max_shift_error=0.;max_light_error=0.;ideal_oob_keys=[];observed_oob_keys=[]
for r in v2['rows']:
    key=(r['image'],r['condition'],r['mode']);im=r['image'];wh=sizes[im];w,h=wh;c=r['center']
    check(c is not None and all(math.isfinite(v) for v in c),'Finite frozen centers')
    clean=lookup[(im,'clean',r['mode'])]['center']
    expected_delta=[round(12*w/448)*448/w,round(-8*h/448)*448/h] if r['condition']=='shift_12_m8' and r['mode']=='moving' else [0.,0.]
    observed_delta=[c[j]-clean[j] for j in (0,1)]
    error=[observed_delta[j]-expected_delta[j] for j in (0,1)]
    if r['mode']=='moving':
        if r['condition']=='shift_12_m8':max_shift_error=max(max_shift_error,*map(abs,error))
        elif r['condition']!='clean':max_light_error=max(max_light_error,*map(abs,error))
    observed,b=overflow(c,wh)
    check(r['boxes']==(None if observed else b),'Exact source boxes / OOB replay')
    check(r['reject']==bool(observed) and r['reasons']==(['out_of_bounds'] if observed else []),'No hidden quality rejection')
    ideal=[clean[j]+expected_delta[j] for j in (0,1)]
    expected_overflow,ideal_boxes=overflow(ideal,wh)
    if observed:observed_oob_keys.append(key)
    if expected_overflow:ideal_oob_keys.append(key)
    if bool(observed)!=bool(expected_overflow):analytic_disagreement.append(key)
    if observed:
        excess={}
        margins={}
        for j,(axis,n,offset) in enumerate(zip(('x','y'),wh,(61,29))):
            lo,hi,closed,tile=interval(n,offset)
            excess[axis]={'below_canvas':max(0.,float(lo)-c[j]),'above_canvas':max(0.,c[j]-float(hi))}
            margins[axis]={'to_lower_canvas':clean[j]-float(lo),'to_upper_canvas':float(hi)-clean[j]}
        o=old[key]
        failures.append({'image':im,'role':r['role'],'condition':r['condition'],'mode':r['mode'],
           'source_wh':list(wh),'center':c,'clean_center':clean,'observed_center_delta_canvas':observed_delta,
           'native_rounded_expected_delta_canvas':expected_delta,'locator_delta_error_canvas':error,
           'native_overflow_pixels':observed,'center_excess_canvas':excess,'clean_margin_canvas':margins,
           'literal_unclamped_boxes_native':b,'ideal_zero_locator_change_center':ideal,
           'ideal_zero_locator_change_overflow_native':expected_overflow,
           'v1_same_observation':{'rejected':o['reject'],'coverage':o['safe_box_coverage']},
           'v2_original_coverage':r['safe_box_coverage'],'v2_original_effective_whole_coverage':r['effective_whole_fallback_coverage']})

# Explain each affected product's shift transition, including 406's recovered acceptance.
transitions=[]
for im in sorted({r['image'] for r in failures}):
    c=lookup[(im,'clean','moving')];s=lookup[(im,'shift_12_m8','moving')];w,h=sizes[im]
    delta=[round(12*w/448)*448/w,round(-8*h/448)*448/h]
    actual=[s['center'][j]-c['center'][j] for j in (0,1)]
    ideal=[c['center'][j]+delta[j] for j in (0,1)]
    transitions.append({'image':im,'role':c['role'],'source_wh':[w,h],'clean_center':c['center'],'shift_center':s['center'],
      'expected_delta_canvas':delta,'observed_delta_canvas':actual,'error_canvas':[actual[j]-delta[j] for j in (0,1)],
      'clean_overflow_native':overflow(c['center'],(w,h))[0],'shift_overflow_native':overflow(s['center'],(w,h))[0],
      'ideal_shift_overflow_native':overflow(ideal,(w,h))[0]})

check(set(observed_oob_keys)==set(ideal_oob_keys),'Counterfactual OOB membership differs; do not retain zero-drift attribution')
check(len(failures)==8,'Eight original OOB observations retained')
check(len({r['image'] for r in failures})==3,'Three original affected normal images')
for rel,expected in pins.items():check(sha((root/rel).read_bytes())==expected,'Source changed during diagnosis')
result={
 'status':'PASS_ANALYTIC_REPLAY_ONLY','v1_method_status':'NO_GO','v2_method_status':'NO_GO',
 'source_root':str(root),'source_head_at_finish':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
 'script_sha256':sha(Path(__file__).read_bytes()),'prior_audit_sha256':sha(prior_bytes),'input_sha256':pins,
 'normal_rgb_sha256':prior['normal_rgb_sha256'],
 'scope':'62 frozen normal JPEG hashes/size headers; 496 v2 recorded-center observations; no pixel decoding, locator, threshold normal, anomaly result, model forward or SSH',
 'source_coordinate_semantics':'Locator means are indices on 448 canvas; reproduce frozen formula literally. Native crop and target box intervals are half-open. No clamp/new input padding.',
 'allowed_center_derivation':{'tile':'c=round(256*n/448)','lower':'offset+(c-1)*224/n, inclusive',
   'upper':'448-lower; inclusive iff (n-c) is even','reason':'Python round ties-to-even at lower origin -0.5 and upper origin (n-c)+0.5'},
 'per_native_size_allowed_center':intervals,'rows_checked':496,'oob_rows':len(failures),'affected_unique_normals':3,
 'oob_observations':failures,'affected_clean_to_shift_transitions':transitions,
 'zero_locator_drift_counterfactual':{'definition':'Keep each image clean recorded center; add exact native-rounded stress for moving shift, zero for photometry; static stays fixed. Recompute only original boxes.',
   'oob_observation_count':len(ideal_oob_keys),'observed_oob_count':len(observed_oob_keys),'different_oob_membership':analytic_disagreement,
   'interpretation':'All eight observed OOB memberships persist at ideal photometric/translation equivariance; recorded locator drift is not necessary to explain these OOB decisions.'},
 'all_moving_normal_error':{'max_shift_Linf_canvas':max_shift_error,'max_photometric_Linf_canvas':max_light_error},
 'existing_gate_failures':{'v1':prior['versions']['v1']['failed_cells'],'v2':prior['versions']['v2']['failed_cells']},
 'frozen_geometry_tradeoff':{'v1_offset':[32,16],'v2_offset':[61,29],
  'raw_union_at_448_v1':[320,288],'raw_union_at_448_v2':[378,314],
  'safe_union_at_448_v1':[292,260],'safe_union_at_448_v2':[350,286],
  'allowed_448_center_v1':{'x':[159.5,288.5],'y':[143.5,304.5]},
  'allowed_448_center_v2':{'x':[188.5,259.5],'y':[156.5,291.5]},
  'interpretation':'The already chosen expansion increases interior coverage but shrinks the accepted center domain. This diagnoses this symmetric fixed-size grid; it does not prove all coordinate methods impossible.'},
 'limitations':['Allowed-center interval endpoints are derived in exact rational arithmetic with ties-to-even. All 496 recorded centers were checked against the literal source floating-point formula and agree. A one-ULP change in floating-point evaluation at or extremely near an analytic boundary can flip an integer rounding decision; this audit does not claim exact equivalence for every possible float input.',
  'Analytic counterfactual uses recorded clean centers, not human true object centers; semantic localization accuracy remains unknown.',
  'Model-reviewed bounding envelopes are not human or official contours; geometry cannot establish defect recall or natural-shift robustness.',
  'Ideal-center counterfactual changes only arithmetic inputs to existing box formulas; it is neither new image inference nor a new deployed method.',
  'No offsets, tile sizes, margins or gates were scanned, tuned or relaxed. No clamp/padding candidate was introduced.',
  'Source v2 reference stress gate remains NO_GO: one of 12 shifted references is rejected. Clean-reference acceptance alone cannot replace that gate.',
  'Whole fallback retains image coverage, not detection success; no later anomaly or threshold-normal outputs were inspected.']
}
with out.open('x') as f:f.write(json.dumps(result,indent=2)+'\n')
print(json.dumps({'status':result['status'],'oob_rows':len(failures),'affected_normals':3,'all_persist_at_zero_drift':not analytic_disagreement,'intervals':intervals,'transitions':transitions,'output':str(out)},indent=2))
