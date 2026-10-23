#!/usr/bin/env python3
"""Frozen normal-only reflected-source support diagnosis; CPU and read-only.

Only capsules' 60 already-exposed test-normal images are spatially evaluated.
This is a descriptive mechanism audit, never a method/threshold search or a
causal padding intervention. Integrity authentication covers the full cache,
but no anomaly map array is selected for diagnostics.
"""
import argparse
import csv
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.dont_write_bytecode = True
import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
ENTRY = ROOT / 'research/outputs/p3_crop_boundary_v1'
PROTOCOL = ENTRY / 'member_b/server_v2/support_protocol.json'
OLD = ENTRY / 'evidence/crop6_v1'
ARMS = ('HiFusion','BoundaryWhole','W_same_readout','LoFusion')
SEEDS = (17,29,43)
CONDITIONS = ('clean','shift_12_m8')
REGIONS = ('reflected_source_support','canvas_outer28','valid_source_outer28','canvas_inner')
TOP_K = 2007


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def module(path, name):
    spec = importlib.util.spec_from_file_location(name,path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def read(path):
    return json.loads(Path(path).read_text())


def write_csv(path, rows):
    with Path(path).open('w',newline='') as out:
        w = csv.DictWriter(out,sorted(set().union(*(r.keys() for r in rows))))
        w.writeheader();w.writerows(rows)


def reflected_support(width,height,shift_offsets):
    """Exact native warp validity, then same bilinear footprint as whole448.

    Float mask avoids uint8 rounding erasing small positive interpolation
    weights. clean receives this SAME spatial diagnostic region; no clean
    source pixel is asserted to be synthetic.
    """
    dx,dy = shift_offsets(width,height)
    transform = np.array([[1,0,dx],[0,1,dy]],dtype=np.float32)
    valid = cv2.warpAffine(np.ones((height,width),dtype=np.uint8),transform,(width,height),
                           flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    native = (1-valid).astype(np.float32)
    fraction = np.asarray(Image.fromarray(native).resize((448,448),Image.Resampling.BILINEAR),dtype=np.float32)
    require(np.isfinite(fraction).all() and fraction.min()>=0 and fraction.max()<=1,'INVALID_SUPPORT_WEIGHT')
    return fraction>0, fraction, (dx,dy)


def fractional_top(values,k=TOP_K):
    """Uniform fractional inclusion for all cutoff ties, never coordinate order."""
    a = np.asarray(values,dtype=np.float64)
    require(a.size>=k and k>0 and np.isfinite(a).all(),'INVALID_TOP_INPUT')
    cutoff = float(np.partition(a.ravel(),a.size-k)[a.size-k])
    above,tied = a>cutoff,a==cutoff
    n_above,n_tied = int(above.sum()),int(tied.sum())
    fraction = (k-n_above)/n_tied
    require(0<fraction<=1,'INVALID_TOP_TIE_FRACTION')
    weights = above.astype(np.float64)+tied*fraction
    require(abs(float(weights.sum())-k)<1e-8,'TOP_WEIGHT_SUM')
    return weights,dict(top_k=k,top_cutoff=cutoff,top_strict_above_pixels=n_above,
                        top_cutoff_tied_pixels=n_tied,top_cutoff_tie_inclusion_fraction=fraction)


def region_statistics(values, region, top_weights):
    a = np.asarray(values,dtype=np.float64)
    region = np.asarray(region,dtype=bool)
    require(a.shape==region.shape==top_weights.shape,'REGION_SHAPE')
    count = int(region.sum());area=count/a.size
    top_count=float(top_weights[region].sum());top_share=top_count/float(top_weights.sum())
    total=float(a.sum());response=float(a[region].sum())
    return dict(region_pixels=count,region_area_fraction=area,
                mean_response=float(a[region].mean()) if count else None,
                response_sum=response,response_mass_fraction=response/total if total>0 else None,
                top_fractional_pixels=top_count,top_pixel_share=top_share,
                top_area_enrichment=top_share/area if area>0 else None)


def paired_role(clean_positive,shift_positive):
    return ('persistent_FP' if clean_positive else 'new_FP') if shift_positive else ('recovered_FP' if clean_positive else 'stable_TN')


def original_score(m,fit):
    a=np.asarray(m,dtype=np.float64).ravel()
    scalars=(float(np.partition(a,a.size-TOP_K)[-TOP_K:].mean()),float(a.max()))
    return max((value-p[0])/p[1] for value,p in zip(scalars,fit))


def summaries(regional):
    rows=[]
    numeric=('mean_response','response_mass_fraction','top_pixel_share','top_area_enrichment')
    for seed in SEEDS:
        for arm in ARMS:
            for condition in CONDITIONS:
                for region in REGIONS:
                    cell=[r for r in regional if (r['seed'],r['arm'],r['condition'],r['region'])==(seed,arm,condition,region)]
                    require(len(cell)==60,'SIXTY_NORMALS_PER_CELL')
                    for role in ('all','new_FP','persistent_FP','recovered_FP','stable_TN'):
                        selected=cell if role=='all' else [r for r in cell if r['paired_role']==role]
                        out=dict(seed=seed,arm=arm,condition=condition,region=region,cohort=role,normal_images=len(selected),
                                 fixed_original_FP=sum(r['original_positive'] for r in selected),
                                 fixed_original_FPR=sum(r['original_positive'] for r in selected)/len(selected) if selected else None)
                        for key in numeric:
                            vals=[r[key] for r in selected if r[key] is not None]
                            out[key+'_mean']=float(np.mean(vals)) if vals else None
                            out[key+'_median']=float(np.median(vals)) if vals else None
                        rows.append(out)
    return rows


def paired_changes(regional):
    lookup={(r['seed'],r['arm'],r['image'],r['condition'],r['region']):r for r in regional}
    rows=[]
    for (seed,arm,image,condition,region),shift in lookup.items():
        if condition!='shift_12_m8':continue
        clean=lookup[seed,arm,image,'clean',region]
        out={k:shift[k] for k in ('seed','arm','image','region','paired_role')}
        for key in ('original_score','mean_response','response_mass_fraction','top_pixel_share','top_area_enrichment'):
            out[key+'_clean']=clean[key];out[key+'_shift']=shift[key]
            out[key+'_shift_minus_clean']=shift[key]-clean[key] if shift[key] is not None and clean[key] is not None else None
        rows.append(out)
    return rows


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--freeze-commit',required=True)
    ap.add_argument('--run-root',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    require(not args.out.exists(),'OUTPUT_EXISTS_NO_OVERWRITE')
    for protected in (ENTRY,args.run_root,ROOT/'report',ROOT/'research/outputs/writing_20261020'):
        require(not args.out.resolve().is_relative_to(protected.resolve()),'PROTECTED_OUTPUT_PATH')
    args.out.mkdir(parents=True)
    started=time.monotonic()
    cert=module(ROOT/'scripts/crop_boundary_server_v2/evaluate_b1.py','_support_cert')
    try:
        protocol=read(PROTOCOL)
        for path in (PROTOCOL,Path(__file__)):
            pinned=subprocess.check_output(['git','show',f'{args.freeze_commit}:{path.relative_to(ROOT)}'],cwd=ROOT)
            require(pinned==path.read_bytes(),'SUPPORT_SOURCE_CHANGED_AFTER_FREEZE')
        for name,digest in protocol['input_sha256'].items():cert.hash_check(ROOT/name,digest)
        _,legacy=cert.source_check(args.freeze_commit)
        authentication=cert.authenticate(args.run_root)
        cert.dump(args.out/'input_authentication.json',authentication)
        geometry=module(OLD/'geometry.py','_support_frozen_geometry')
        gidx=read(OLD/'evaluation/index.json')
        normal_rows=[r for r in gidx if r['class_name']=='capsules' and r['condition'] in CONDITIONS and r['label']==0]
        ids=sorted({r['image'] for r in normal_rows})
        require(len(ids)==60 and len(normal_rows)==120,'FROZEN_60_NORMAL_COHORT_REQUIRED')
        require(all(r['mask448_pixels']==0 for r in normal_rows),'NORMAL_GT_INDEX_CONFLICT')
        # Only read normal rows from the boundary compact CSV for diagnostic scores.
        boundary={}
        boundary_path=ENTRY/'evidence/crop6_boundary_foreground_v1/map_results/capsules_predictions.csv'
        for r in csv.DictReader(boundary_path.open()):
            if r['image'] in ids and r['condition'] in CONDITIONS and r['arm']=='BoundaryWhole':
                require(int(r['label'])==0,'BOUNDARY_NORMAL_LABEL_MISMATCH')
                boundary[int(r['seed']),r['condition'],r['image']]=r
        require(len(boundary)==360,'BOUNDARY_NORMAL_MATRIX')
        bparams=read(ENTRY/'evidence/crop6_boundary_foreground_v1/map_results/capsules_parameters.json')
        rp=read(cert.REBUILD_PROTOCOL)
        yy,xx=np.mgrid[:448,:448]
        band=np.minimum.reduce([yy,xx,447-yy,447-xx])<28
        supports={};identity=[]
        for image in ids:
            image_path=args.run_root/'assets/rgb'/image
            # Input bytes already authenticated; only dimensions are needed.
            with Image.open(image_path) as im:width,height=im.size
            support,fraction,(dx,dy)=reflected_support(width,height,geometry.shift_offsets)
            require(np.all(~support|band),'REFLECTED_SUPPORT_OUTSIDE_FROZEN_OUTER28')
            supports[image]=dict(reflected_source_support=support,canvas_outer28=band,
                                 valid_source_outer28=band&~support,canvas_inner=~band)
            identity.append(dict(image=image,width=width,height=height,native_shift_dx=dx,native_shift_dy=dy,
                                 reflected_support_pixels=int(support.sum()),reflected_fraction_sum=float(fraction.sum()),
                                 sha256=rp['input_files']['assets/rgb/'+image]))
        image_info={r['image']:r for r in identity}
        regional=[];map_rows=[];max_error=0.
        for seed in SEEDS:
            prior=OLD/f'groups/capsules_s{seed}'
            index=read(prior/'index.json');params=read(prior/'parameters.json')
            scores={(r['condition'],r['image']):r for r in read(prior/'scores.json')
                    if r['group']=='test' and r['condition'] in CONDITIONS and r['image'] in ids}
            require(len(scores)==120,'FROZEN_NORMAL_SCORE_MATRIX')
            selected=[(i,r) for i,r in enumerate(index) if r['group']=='test' and r['image'] in ids and r['condition'] in CONDITIONS]
            require(len(selected)==120,'NORMAL_MAP_SELECTION_INCOMPLETE')
            raw=np.load(args.run_root/f'groups/capsules_s{seed}/rawmaps.npy',mmap_mode='r',allow_pickle=False)
            require(raw.shape==(740,3,448,448) and raw.dtype==np.float32,'RAW_MAP_SHAPE')
            def frozen(image,condition,arm):
                if arm=='BoundaryWhole':
                    z=boundary[seed,condition,image]
                    return float(z['score']),float(z['threshold']),bparams[f'{seed}/{arm}']['fit']
                p=params['arms'][arm]
                return float(scores[condition,image]['scores'][arm]),p['threshold'],[[p[c]['median'],p[c]['iqr']] for c in ('top','max')]
            for i,record in selected:
                image,condition=record['image'],record['condition']
                require(np.isfinite(raw[i]).all(),'NONFINITE_NORMAL_MAP')
                maps=legacy.map_set(raw[i],params['scales'])
                for arm in ARMS:
                    m=maps[arm];value,tau,fit=frozen(image,condition,arm)
                    score=original_score(m,fit);error=abs(score-value);max_error=max(max_error,error)
                    require(error<1e-5 and (score>tau)==(value>tau),'NORMAL_MAP_READOUT_PARITY_FAILED')
                    clean,ct,_=frozen(image,'clean',arm);shift,st,_=frozen(image,'shift_12_m8',arm)
                    require(ct==st,'OLD_THRESHOLD_CHANGED_WITH_CONDITION')
                    role=paired_role(clean>ct,shift>st)
                    top_weights,ties=fractional_top(m)
                    base=dict(seed=seed,image=image,condition=condition,arm=arm,
                              source_width=image_info[image]['width'],source_height=image_info[image]['height'],
                              native_shift_dx=image_info[image]['native_shift_dx'],native_shift_dy=image_info[image]['native_shift_dy'],
                              original_score=value,original_threshold=tau,original_positive=value>tau,
                              rebuilt_score_at_original_fit=score,score_parity_absolute_error=error,
                              paired_role=role,global_mean_response=float(np.asarray(m,dtype=np.float64).mean()),**ties)
                    map_rows.append(base)
                    for region in REGIONS:
                        regional.append(dict(**base,region=region,**region_statistics(m,supports[image][region],top_weights)))
            del raw
        require(len(map_rows)==1440 and len(regional)==5760,'DIAGNOSTIC_MATRIX_INCOMPLETE')
        tables={'normal_identity.csv':identity,'map_readout_ties.csv':map_rows,'region_per_image.csv':regional,
                'region_summary.csv':summaries(regional),'paired_changes.csv':paired_changes(regional)}
        for name,rows in tables.items():write_csv(args.out/name,rows)
        cert.dump(args.out/'receipt.json',dict(evidence_id='CBS2-SUPPORT-001',type='OUR_EXPERIMENT',verification='VERIFIED',
             status='COMPLETE_NORMAL_ONLY_DESCRIPTIVE_AUDIT',scientific_claim='Association only; input-support mechanism remains OUR_HYPOTHESIS/UNVERIFIED.',
             unique_exposed_development_normals=60,normal_map_arm_records=len(map_rows),regional_records=len(regional),
             abnormal_map_slices_read=0,anomaly_mask_archive_loaded=False,new_model_forwards=0,thresholds_selected=0,
             max_normal_score_error=max_error,source_sha256=cert.sha(__file__),protocol_sha256=cert.sha(PROTOCOL),
             freeze_commit=args.freeze_commit,run_rebuild_receipt_sha256=cert.sha(args.run_root/'rebuild_receipt.json'),
             input_sha256=protocol['input_sha256'],seconds=time.monotonic()-started,numpy=np.__version__,opencv=cv2.__version__,
             pillow=Image.__version__,limitations=protocol['limitations'],
             integrity_scope='Full-cache SHA and prior score-parity authentication accesses artifact bytes/metadata; spatial analysis slices only the 60 listed normal IDs. No abnormal heatmap statistics.',
             outputs={p.name:cert.sha(p) for p in args.out.iterdir()}))
        print(json.dumps(dict(status='COMPLETE',normal_images=60,map_arm_records=len(map_rows),out=str(args.out))))
    except Exception as error:
        cert.dump(args.out/'failure_receipt.json',dict(evidence_id='CBS2-SUPPORT-001',type='OUR_EXPERIMENT',verification='BLOCKED',
             status='FAIL_CLOSED_NO_RETUNING',error=repr(error),seconds=time.monotonic()-started,source_sha256=cert.sha(__file__)))
        raise


if __name__=='__main__':main()
