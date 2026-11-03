#!/usr/bin/env python3
"""Independent CPU audit of frozen per-image descriptive failure analysis.

No producer import, encoder, fitting, or nearest-neighbor search. The original
GT is decoded only after the frozen source/prediction/mask hashes are checked.
Use --run-root RUN/results --protocol RUN/protocol.json --output RUN/audit.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse
import collections
import csv
import datetime
import hashlib
import json
import math
from pathlib import Path
import traceback
import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

CLASSES=('capsules','cashew')
SEEDS=(0,1,2)
PAIRS=((0,1),(0,2),(1,2))


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024**2),b''):h.update(block)
    return h.hexdigest()

def json_scalar(value):
    if isinstance(value,np.generic):return value.item()
    raise TypeError(f'Unsupported JSON value: {type(value).__name__}')

def read(path):return json.loads(Path(path).read_text())
def csv_read(path):
    with Path(path).open(newline='') as stream:return list(csv.DictReader(stream))

def stable_top(values):
    flat=np.asarray(values).ravel()
    if flat.size==0 or not np.isfinite(flat).all():raise ValueError('finite nonempty scores required')
    return np.lexsort((np.arange(flat.size),-flat))[:max(1,flat.size//100)]

def linear_quantile(values,q=.95):
    x=np.sort(np.asarray(values,dtype=np.float64))
    if x.ndim!=1 or len(x)<2 or not np.isfinite(x).all() or not 0<=q<=1:raise ValueError('invalid quantile input')
    position=(len(x)-1)*q;lo=int(math.floor(position));hi=int(math.ceil(position))
    return float(x[lo]+(position-lo)*(x[hi]-x[lo]))

def exact_display_fraction(mask,grid_hw):
    """Exact integral of piecewise-constant native pixels over display cells.

    Bilinear evaluation of the cumulative integral at fractional cell edges
    accounts for partial native pixels; this does not call cv2.resize.
    """
    mask=np.asarray(mask,dtype=np.float64)
    if mask.ndim!=2 or min(mask.shape)<=0 or len(grid_hw)!=2 or min(grid_hw)<=0 or not np.isfinite(mask).all() or np.any((mask<0)|(mask>1)):
        raise ValueError('invalid binary/fraction mask or display grid')
    h,w=mask.shape;gh,gw=map(int,grid_hw)
    integral=np.pad(np.cumsum(np.cumsum(mask,axis=0),axis=1),((1,0),(1,0)))
    yy=np.linspace(0,h,gh+1);xx=np.linspace(0,w,gw+1)
    y0=np.floor(yy).astype(int);x0=np.floor(xx).astype(int);y1=np.minimum(y0+1,h);x1=np.minimum(x0+1,w)
    fy=yy-y0;fx=xx-x0
    values=((1-fy)[:,None]*(1-fx)[None,:]*integral[y0[:,None],x0[None,:]]+
            (1-fy)[:,None]*fx[None,:]*integral[y0[:,None],x1[None,:]]+
            fy[:,None]*(1-fx)[None,:]*integral[y1[:,None],x0[None,:]]+
            fy[:,None]*fx[None,:]*integral[y1[:,None],x1[None,:]])
    masses=values[1:,1:]-values[:-1,1:]-values[1:,:-1]+values[:-1,:-1]
    return masses/((h/gh)*(w/gw))

def nearest_keep(keep,hw):
    gh,gw=keep.shape;h,w=map(int,hw)
    yy=(np.arange(h,dtype=np.int64)*gh//h);xx=(np.arange(w,dtype=np.int64)*gw//w)
    return keep[yy[:,None],xx[None,:]]

def boundary(keep):
    h,w=keep.shape;padded=np.pad(keep,1,constant_values=False);interior=np.ones_like(keep,dtype=bool)
    for dy in range(3):
        for dx in range(3):interior &= padded[dy:dy+h,dx:dx+w]
    return keep & ~interior

def component_count(selected):
    remaining=set(map(tuple,np.argwhere(selected)))
    count=0
    while remaining:
        queue=[remaining.pop()];count+=1
        while queue:
            y,x=queue.pop()
            for dy in (-1,0,1):
                for dx in (-1,0,1):
                    point=(y+dy,x+dx)
                    if point in remaining:remaining.remove(point);queue.append(point)
    return count


class Audit:
    def __init__(self):
        self.checks=0;self.numeric=0;self.max_error=0.;self.worst=None;self.hashes={}
    def check(self,condition,name):
        self.checks+=1
        if not condition:raise AssertionError(name)
    def bind(self,path,expected=None):
        path=str(Path(path).resolve());actual=sha(path)
        if expected is not None:self.check(actual==expected,'hash:'+path)
        if path in self.hashes:self.check(actual==self.hashes[path],'unchanged:'+path)
        self.hashes[path]=actual;return actual
    def array(self,path,expected=None):
        self.bind(path,expected)
        with np.load(path,allow_pickle=False) as z:return {key:z[key].copy() for key in z.files}
    def equal(self,actual,expected,name):
        if expected is None:self.check(actual is None or actual=='',name+':null')
        elif isinstance(expected,(bool,np.bool_)):
            self.check(actual==bool(expected) if not isinstance(actual,str) else actual==str(bool(expected)),name+':bool')
        elif isinstance(expected,(float,int,np.floating,np.integer)):
            actual=float(actual);expected=float(expected);self.numeric+=1
            self.check(np.isfinite(actual) and np.isfinite(expected),name+':finite')
            error=abs(actual-expected)
            if error>self.max_error:self.max_error=error;self.worst=name
            self.check(error<=2e-12+2e-9*abs(expected),name+':numeric')
        else:self.check(actual==expected,name+':identity')


def audit(protocol_path,results,output):
    a=Audit();p=read(protocol_path);receipt=read(results/'receipt.json')
    a.check(p['status']=='FROZEN' and tuple(p['classes'])==CLASSES and tuple(p['seeds'])==SEEDS,'frozen_fixed_scope')
    a.check(results.resolve()==Path(p['output_root']).resolve(),'frozen_results_path')
    a.bind(protocol_path);a.bind(results/'receipt.json')
    a.equal(receipt['protocol_sha256'],sha(protocol_path),'receipt_protocol')
    a.equal(receipt['script_sha256'],p['script_sha256'],'producer_source_hash')
    a.bind(results.parent/'source/analyze_image_failures.py',p['script_sha256'])
    a.equal(receipt['status'],'COMPLETE','completed_results')
    for key,value in [('query_images',128),('calibration_images',40),('gt_masks_decoded_unique',64),('new_encoder_forwards',0),('nearest_neighbor_calls',0)]:a.equal(receipt[key],value,'receipt_'+key)
    a.check(0<receipt['seconds']<=p['cpu_seconds'],'production_CPU_budget')
    source=Path(p['source_run']);data=Path(p['data_root'])
    for name,expected in p['parent_sha256'].items():a.bind(source/name,expected)
    for path,expected in receipt['input_sha256'].items():a.bind(path,expected)
    for name,expected in receipt['output_sha256'].items():
        path=results/name;a.check(path.resolve().is_relative_to(results.resolve()),'output_stays_in_results');a.bind(path,expected)
    a.check(set(receipt['output_sha256'])=={str(f.relative_to(results)) for f in results.rglob('*') if f.is_file() and f.name!='receipt.json'},'complete_production_output_list')
    manifest=read(source/'predictions/manifest.json');cohort=read(source/'cohort.json');seal=read(source/'prediction_seal.json')
    a.equal(seal['manifest_sha256'],sha(source/'predictions/manifest.json'),'parent_seal_manifest')
    a.equal(seal['protocol_sha256'],sha(source/'protocol.json'),'parent_seal_protocol')
    a.equal(cohort['protocol_sha256'],sha(source/'protocol.json'),'cohort_protocol')
    a.check(len(manifest)==504 and len({(r['image'],r['seed']) for r in manifest})==504,'unique_504_source_predictions')
    lookup={(r['image'],r['seed']):r for r in manifest}
    masks={}
    # No mask decoding before every declared source/prediction/mask is bound.
    for r in manifest:
        a.bind(source/'predictions'/r['file'],r['sha256'])
        if r['label']:
            masks[str(data/r['mask'])]=r['mask_sha256']
            a.bind(data/r['mask'],r['mask_sha256'])
    a.check(len(masks)==64,'64_unique_hashed_masks')
    for image,meta in cohort['identities'].items():a.bind(data/image,meta['sha256'])
    queries=sorted({r['image'] for r in manifest if r['role']=='query'})
    a.check(len(queries)==128,'128_query_sources')
    for cls in CLASSES:
        for seed in SEEDS:
            for role,counts in [('query',(32,32)),('cal',(20,0))]:
                rows=[r for r in manifest if r['class_name']==cls and r['seed']==seed and r['role']==role]
                a.check(tuple(sum(r['label']==lab for r in rows) for lab in (0,1))==counts,'balanced_source_matrix')
    per=csv_read(results/'per_record.csv');pairs=csv_read(results/'seed_pairs.csv');cal=csv_read(results/'calibration.csv')
    cases=read(results/'cases.json');arrays=read(results/'array_manifest.json');atlas=read(results/'atlas_manifest.json');summary=read(results/'summary.json');cal_summary=read(results/'calibration_summary.json')
    a.check(len(per)==384 and len(pairs)==384 and len(cal)==120 and len(cases)==128 and len(arrays)==128 and len(atlas)==18,'complete_output_counts')
    a.check([(r['id'],int(r['seed'])) for r in per]==[(image,s) for image in queries for s in SEEDS],'per_record_identity_order')
    a.check([(r['id'],int(r['seed_from']),int(r['seed_to'])) for r in pairs]==[(image,i,j) for image in queries for i,j in PAIRS],'all_seed_pair_order')
    a.check([r['id'] for r in cases]==queries and [r['id'] for r in arrays]==queries,'cases_array_manifest_identity')
    records={(r['id'],int(r['seed'])):r for r in per};pair_rows={(r['id'],int(r['seed_from']),int(r['seed_to'])):r for r in pairs}
    case_by={r['id']:r for r in cases};array_by={r['id']:r for r in arrays};cal_by={(r['id'],int(r['seed'])):r for r in cal}
    old_eval={(r['id'],int(r['seed']),r['arm']):r for r in csv_read(source/'evaluation/per_image.csv')}
    old_maps={(r['id'],int(r['seed'])):r for r in csv_read(source/'analysis_maps/per_image.csv') if r['arm']=='official'}
    a.check(len(old_maps)==384,'complete_old_geometry_controls')
    thresholds={};all_cal_ids=set()
    for cls in CLASSES:
        ids=sorted({r['image'] for r in manifest if r['class_name']==cls and r['role']=='cal'})
        a.check(len(ids)==20 and not set(ids).intersection(queries),'cal20_query_disjoint');all_cal_ids.update(ids)
        for seed in SEEDS:
            a.check(not set(ids).intersection(cohort['references'][cls][str(seed)]),'cal_reference_disjoint')
            scores=[float(a.array(source/'predictions'/lookup[image,seed]['file'])['image_scores'][0]) for image in ids]
            q=linear_quantile(scores);cs,=[r for r in cal_summary if r['class_name']==cls and r['seed']==seed]
            a.equal(cs['threshold'],q,'q95_independent_order_statistics');thresholds[cls,seed]=float(cs['threshold'])
            order=sorted(range(20),key=lambda i:(scores[i],i));loo=[]
            for i,image in enumerate(ids):
                value=linear_quantile(scores[:i]+scores[i+1:]);loo.append(value);r=cal_by[image,seed]
                for key,expected in dict(class_name=cls,id=image,seed=seed,score=scores[i],threshold=thresholds[cls,seed],leave_this_out_threshold=value).items():a.equal(r[key],expected,'cal:'+key)
            for key,expected in dict(second_largest_id=ids[order[-2]],largest_id=ids[order[-1]],second_largest_score=scores[order[-2]],largest_score=scores[order[-1]],leave_one_out_min=min(loo),leave_one_out_max=max(loo)).items():a.equal(cs[key],expected,'cal_summary:'+key)
    normal_scores={(cls,s):[float(old_eval[image,s,'official']['image_score']) for image in queries if lookup[image,s]['class_name']==cls and lookup[image,s]['label']==0] for cls in CLASSES for s in SEEDS}
    a.check(all(len(v)==32 for v in normal_scores.values()),'all_64_normal_controls')
    recomputed={};max_area_error=0.;max_area_mass_error=0.;max_score_error=0.;cutoff_tie_records=0;decoded=0
    fraction_overshoot_records=0;max_fraction_overshoot=0.;max_raw_vs_legacy_topk_mean=0.
    for image in queries:
        src=lookup[image,0];cls=src['class_name'];truth=int(src['label'])
        with Image.open(data/image) as original:w,h=original.size
        hw=(h,w)
        if truth:
            with Image.open(data/src['mask']) as im:mask=np.asarray(im)
            if mask.ndim==3:a.check(np.all(mask==mask[...,:1]),'equal_RGB_mask_channels');mask=mask[...,0]
            mask=mask>0;decoded+=1
            a.check(mask.shape==hw and mask.any(),'native_GT_geometry')
        else:mask=np.zeros(hw,dtype=bool)
        evidence=a.array(results/array_by[image]['file'],array_by[image]['sha256'])
        a.check(tuple(evidence['native_hw'])==hw and int(evidence['gt_pixels'])==int(mask.sum()),'evidence_native_geometry')
        top_sets=[];scores=[];alarms=[];keep_first=None
        for seed in SEEDS:
            src=lookup[image,seed];old=old_eval[image,seed,'official'];r=records[image,seed]
            z=a.array(source/'predictions'/src['file'],src['sha256']);grid=z['grid_scores'][0];keep=z['keep'].reshape(grid.shape)
            a.check(tuple(z['native_hw'])==hw and tuple(z['grid_hw'])==grid.shape,'source_geometry')
            a.check(np.isfinite(grid).all() and keep.dtype==np.bool_,'source_finite_bool')
            if keep_first is not None:a.check(np.array_equal(keep_first,keep),'reference_independent_keep')
            keep_first=keep
            a.check(np.array_equal(evidence[f'grid_{seed}'],grid) and np.array_equal(evidence[f'keep_{seed}'],keep),'evidence_inherits_exact_grid_keep')
            ids=stable_top(grid);a.check(np.array_equal(ids,evidence[f'top_ids_{seed}']),'independent_lexicographic_topk')
            top=np.zeros(grid.shape,dtype=bool);top.ravel()[ids]=True;top_sets.append(set(map(int,ids)))
            score=float(z['image_scores'][0]);reconstructed=float(np.sum(grid.ravel()[ids],dtype=np.float64)/len(ids));max_score_error=max(max_score_error,abs(score-reconstructed))
            a.equal(reconstructed,score,'full_grid_topk_score');a.equal(score,float(old['image_score']),'old_score_exact')
            threshold=thresholds[cls,seed];a.equal(threshold,float(old['image_threshold_cal20_q95_linear']),'old_q95_unchanged')
            alarm=score>threshold;a.equal(old['image_alarm'],alarm,'old_strict_alarm_unchanged');scores.append(score);alarms.append(alarm)
            fraction=evidence[f'gt_fraction_{seed}'];exact=exact_display_fraction(mask,grid.shape)
            a.check(fraction.shape==grid.shape and np.isfinite(fraction).all() and np.all((fraction>=0)&(fraction<=1+1e-6)),'display_GT_fraction_range')
            fraction_overshoot_records+=int(np.any(fraction>1))
            max_fraction_overshoot=max(max_fraction_overshoot,max(0.,float(fraction.max())-1))
            max_raw_vs_legacy_topk_mean=max(max_raw_vs_legacy_topk_mean,abs(float(fraction.ravel()[ids].mean())-float(np.clip(fraction,0,1).ravel()[ids].mean())))
            area_error=float(abs(fraction-exact).max());max_area_error=max(max_area_error,area_error)
            mass_error=abs(float(fraction.sum())-float(mask.mean()*grid.size));max_area_mass_error=max(max_area_mass_error,mass_error)
            a.check(area_error<=1e-6,'independent_fractional_native_pixel_integrals')
            a.check(mass_error<=1e-6*max(1.,float(exact.sum())),'display_GT_mass_conservation')
            fg=nearest_keep(keep,hw);nongt=fg&~mask;a.check(nongt.any(),'foreground_non_GT_partition')
            native=gaussian_filter(cv2.resize(np.asarray(grid,dtype=np.float64),(w,h),interpolation=cv2.INTER_LINEAR),sigma=4)
            a.check(np.isfinite(native).all(),'native_map_finite')
            peak_index=int(np.argmax(native));peak=(peak_index//w,peak_index%w);mass=float(fraction.sum());ns=normal_scores[cls,seed]
            item=dict(id=image,class_name=cls,label=truth,seed=seed,score=score,threshold=threshold,alarm=alarm,margin=score-threshold,score_over_threshold=score/threshold,
                normal_scores_below=sum(x<score for x in ns),normal_scores_equal=sum(x==score for x in ns),normal_controls=32,native_height=h,native_width=w,gt_pixels=int(mask.sum()),gt_fraction=float(mask.mean()),grid_height=grid.shape[0],grid_width=grid.shape[1],topk_cells=len(ids),kept_cells=int(keep.sum()),gt_effective_grid_cells=mass,gt_max_cell_occupancy=float(fraction.max()),
                gt_displaygrid_mass_kept=float(fraction[keep].sum()/mass) if truth else None,gt_displaygrid_mass_in_topk=float(fraction[top].sum()/mass) if truth else None,gt_native_fraction_in_nearest_keep=float(fg[mask].mean()) if truth else None,
                topk_gt_intersection_cells=int(np.sum(fraction.ravel()[ids]>0)),topk_boundary_fraction=float(boundary(keep).ravel()[ids].mean()),topk_components=component_count(top),grid_max=float(grid.max()),native_max=float(native.max()),native_peak_y=peak[0],native_peak_x=peak[1],native_peak_in_gt=bool(mask[peak]) if truth else None,native_gt_mean=float(native[mask].mean()) if truth else None,native_gt_max=float(native[mask].max()) if truth else None,native_non_gt_fg_q99=linear_quantile(native[nongt],.99),cutoff_ties=int(np.sum(grid==grid.ravel()[ids[-1]])),official_file=src['file'],official_sha256=src['sha256'])
            for key,value in item.items():a.equal(r[key],value,image+':'+str(seed)+':'+key)
            cutoff=float(grid.ravel()[ids[-1]]);selected_ties=sum(grid.ravel()[j]==cutoff for j in ids);cutoff_tie_records+=item['cutoff_ties']>selected_ties
            om=old_maps[image,seed]
            for key,value in [('native_gt_mean',item['native_gt_mean']),('native_foreground_non_gt_q99',item['native_non_gt_fg_q99']),('gt_fraction_within_shared_foreground',item['gt_native_fraction_in_nearest_keep']),('topk_gt_area_fraction_mean',float(np.clip(fraction,0,1).ravel()[ids].mean())),('topk_gt_intersection_cell_fraction',item['topk_gt_intersection_cells']/len(ids))]:a.equal(om[key],value,'old_geometry_crosscheck:'+key)
            recomputed[image,seed]=item
        a.check(np.array_equal(evidence['scores'],np.array(scores)),'evidence_three_scores')
        fail=[not alarm if truth else alarm for alarm in alarms]
        kind=('persistent_FN' if all(fail) else 'reference_flip_FN' if any(fail) else 'stable_TP') if truth else ('persistent_FP' if all(fail) else 'reference_flip_FP' if any(fail) else 'stable_TN')
        c=case_by[image];expected=dict(id=image,key=f'{cls}_{"A" if truth else "N"}_{Path(image).stem}',class_name=cls,label=truth,category=kind,failures=sum(fail),alarm_pattern=''.join(str(int(x)) for x in alarms),score_min=min(scores),score_max=max(scores),score_range=max(scores)-min(scores),threshold_range=max(thresholds[cls,s] for s in SEEDS)-min(thresholds[cls,s] for s in SEEDS),gt_pixels=int(mask.sum()),gt_fraction=float(mask.mean()))
        for key,value in expected.items():a.equal(c[key],value,'case:'+key)
        a.check(c['topk_gt_intersections']==[recomputed[image,s]['topk_gt_intersection_cells'] for s in SEEDS],'case_topk_GT')
        a.check(c['normal_scores_below']==[recomputed[image,s]['normal_scores_below'] for s in SEEDS],'case_normal_ranks')
        for arm in p['arms']:a.equal(c['methods_alarm_pattern'][arm],''.join('1' if old_eval[image,s,arm]['image_alarm']=='True' else '0' for s in SEEDS),'other_arm_historical_alarms')
        for i,j in PAIRS:
            si,sj=scores[i],scores[j];ti,tj=thresholds[cls,i],thresholds[cls,j]
            expected=dict(id=image,class_name=cls,label=truth,seed_from=i,seed_to=j,score_delta=sj-si,threshold_delta=tj-ti,margin_delta=(sj-si)-(tj-ti),decision_flip=alarms[i]!=alarms[j],decision_score_i_threshold_i=si>ti,decision_score_i_threshold_j=si>tj,decision_score_j_threshold_i=sj>ti,decision_score_j_threshold_j=sj>tj,topk_jaccard=len(top_sets[i]&top_sets[j])/len(top_sets[i]|top_sets[j]))
            for key,value in expected.items():a.equal(pair_rows[image,i,j][key],value,'seed_pair:'+key)
        if any(fail):
            a.equal(c['detail_file'],'cases/'+expected.get('key',c['key'])+'.jpg','all_failure_detail_identity')
            with Image.open(results/c['detail_file']) as im:a.check(im.size==(1280,620),'detail_card_size')
        else:a.check(c['detail_file'] is None,'no_success_cherry_picked_detail')
    a.check(decoded==64,'64_unique_GT_decodes')
    for (image,seed),item in recomputed.items():
        normals=[r for r in recomputed.values() if r['class_name']==item['class_name'] and r['seed']==seed and r['label']==0]
        a.check(len(normals)==32,'native_normal_controls32')
        count=sum(item['native_gt_max']>r['native_max'] for r in normals) if item['label'] else None
        item['native_gt_peak_exceeds_normal_max_count']=count;a.equal(records[image,seed]['native_gt_peak_exceeds_normal_max_count'],count,'normal_peak_rank')
    # Validate every atlas identity/row and every fixed-geometry rendered file.
    query_atlas_ids=[];cal_atlas_ids=[]
    for page in atlas:
        a.bind(results/page['file'],page['sha256'])
        is_cal=page['file'].endswith('_calibration.jpg')
        with Image.open(results/page['file']) as im:a.check(im.size==((1280,1450) if is_cal else (1280,2180)),'atlas_dimensions')
        if is_cal:a.check(len(page['ids'])==20,'cal_atlas20');cal_atlas_ids.extend(page['ids'])
        else:
            a.check(len(page['ids'])==8,'query_atlas8');query_atlas_ids.extend(page['ids'])
            for row,image in enumerate(page['ids'],1):a.check(case_by[image]['atlas_file']==page['file'] and case_by[image]['atlas_row']==row,'atlas_row_mapping')
    a.check(sorted(query_atlas_ids)==queries and len(query_atlas_ids)==128,'all128_query_atlas_once')
    a.check(set(cal_atlas_ids)==all_cal_ids and len(cal_atlas_ids)==40,'all40_cal_atlas_once')
    values=list(recomputed.values());fn=[r for r in values if r['label'] and not r['alarm']];fp=[r for r in values if not r['label'] and r['alarm']]
    categories={key:[c['id'] for c in cases if c['category']==key] for key in sorted({c['category'] for c in cases})}
    expected=dict(status='COMPLETE_POSTHOC_DEVELOPMENT',images=128,normal_images=64,anomaly_images=64,query_records=384,false_negatives=len(fn),false_positives=len(fp),fn_above_all_32_query_normals=sum(r['normal_scores_below']==32 for r in fn),fn_above_at_least_30_query_normals=sum(r['normal_scores_below']>=30 for r in fn),fn_native_gt_peak_above_all_32_normal_maxima=sum(r['native_gt_peak_exceeds_normal_max_count']==32 for r in fn),fn_topk_no_gt=sum(r['topk_gt_intersection_cells']==0 for r in fn),fn_gt_mean_above_own_fg_nongt_q99=sum(r['native_gt_mean']>r['native_non_gt_fg_q99'] for r in fn),max_score_reconstruction_error=max_score_error,new_encoder_forwards=0,nearest_neighbor_calls=0,training_updates=0)
    for key,value in expected.items():a.equal(summary[key],value,'summary:'+key)
    a.check(summary['categories']==categories,'category_membership_exact')
    a.check(len(fn)==51 and len(fp)==4,'historical_51FN_4FP_preserved')
    a.check(sum(c['detail_file'] is not None for c in cases)==24,'all24_unique_errors_detailed')
    prior_attempts=[]
    for previous,previous_source in [('audit','audit_source'),('audit_recheck','audit_recheck_source')]:
        prior_file=results.parent/previous/'failure.json'
        if prior_file.exists():
            entry=read(prior_file);a.bind(prior_file)
            a.bind(results.parent/previous_source/'audit_image_failures.py',entry['auditor_sha256'])
            partial=results.parent/previous/'receipt.json'
            if partial.exists():entry['preserved_partial_receipt_sha256']=a.bind(partial)
            entry['preserved_run_directory']=str(prior_file.parent);prior_attempts.append(entry)
    for path,expected_hash in list(a.hashes.items()):a.check(sha(path)==expected_hash,'final_unchanged:'+path)
    result=dict(schema='per-image-failure-independent-review-v1',status='PASS',review_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),auditor_sha256=sha(__file__),protocol_sha256=sha(protocol_path),producer_receipt_sha256=sha(results/'receipt.json'),checks_passed=a.checks,numeric_values_compared=a.numeric,max_numeric_difference=a.max_error,max_numeric_difference_field=a.worst,input_sha256=a.hashes,
        independent_geometry=dict(method='Exact fractional native-pixel integrals using cumulative sums; independent nearest mapping, eight-neighbor BFS components and Boolean erosion.',display_fraction_absolute_tolerance=1e-6,max_fraction_error=max_area_error,max_mass_conservation_error=max_area_mass_error,cutoff_tie_records=cutoff_tie_records),
        prior_audit_attempts=prior_attempts,legacy_fraction_contract=dict(old='np.clip(INTER_AREA_GT,0,1)',new='raw INTER_AREA_GT',records_with_fraction_above_one=fraction_overshoot_records,max_fraction_overshoot=max_fraction_overshoot,max_raw_vs_legacy_topk_mean=max_raw_vs_legacy_topk_mean,comparison='Emulate old clipping only for legacy cross-check; raw new projection independently checked against exact pixel-area integrals under unchanged 1e-6 tolerance.'),
        counts=dict(query_sources=128,normal_sources=64,abnormal_sources=64,per_records=384,seed_pairs=384,calibration_records=120,calibration_sources=40,query_atlas=16,calibration_atlas=2,detail_cards=24,gt_masks_decoded_unique=64),summary_recomputed=expected,category_counts={k:len(v) for k,v in categories.items()},new_encoder_forwards=0,nearest_neighbor_calls=0,training_updates=0,
        limitations=['Native maps use the specified OpenCV bilinear/scipy sigma4 operator; display-grid GT is independently integrated and is not a ViT receptive-field claim.','Reference seeds are repeated observations on 128 historical development sources, not independent trials.','GT crops, normal ranks and native peak comparisons remain retrospective diagnostics, never fitted detection rules.','Manifest identity and dimensions of all illustrations were checked; this arithmetic audit is not a human visual judgment of each image.','Raw GT data were decoded only after frozen source/mask/prediction identities were verified.'])
    with (output/'receipt.json').open('x') as f:json.dump(result,f,indent=2,sort_keys=True,allow_nan=False,default=json_scalar);f.write('\n')
    return result


def selftest():
    a=Audit();a.check(stable_top(np.array([1.,2.,2.,0.])).tolist()==[1],'stable_tie_order');a.check(len(stable_top(np.zeros(299)))==2,'full_grid_k')
    gt=np.zeros((5,7));gt[1:4,2:5]=1;exact=exact_display_fraction(gt,(2,3))
    a.equal(float(exact.sum()),float(gt.mean()*6),'noninteger_cell_mass_conservation')
    a.check(abs(exact-cv2.resize(gt,(3,2),interpolation=cv2.INTER_AREA)).max()<1e-6,'opencv_fraction_approximation')
    keep=np.array([[True,False,True],[False,True,False]])
    a.check(np.array_equal(nearest_keep(keep,(5,7)),cv2.resize(keep.astype(np.uint8),(7,5),interpolation=cv2.INTER_NEAREST).astype(bool)),'independent_nearest_geometry')
    a.check(component_count(np.eye(3,dtype=bool))==1,'eight_connected_diagonal');a.check(component_count(np.array([[1,0,0],[0,0,1]],bool))==2,'separate_components')
    b=boundary(np.ones((3,3),bool));a.check(b.sum()==8 and not b[1,1],'padded_foreground_boundary')
    a.equal(linear_quantile(range(20)),18.05,'cal20_q95');a.equal(linear_quantile(range(19)),17.1,'cal19_LOO_q95')
    a.check(not (.5>.5),'strict_threshold_tie');a.equal((.2-.1)-(.3-.31),(.2-.3)-(.1-.31),'margin_identity')
    a.check(json.loads(json.dumps({'count':np.int64(4),'flag':np.bool_(False)},default=json_scalar,allow_nan=False))=={'count':4,'flag':False},'numpy_scalar_receipt_serialization')
    rejected=0
    for call in [lambda:stable_top(np.array([np.nan])),lambda:linear_quantile([1]),lambda:exact_display_fraction(np.ones((2,2)),(0,2)),lambda:exact_display_fraction(np.array([[2.]]),(1,1)),lambda:json.dumps(np.float32(np.nan),default=json_scalar,allow_nan=False)]:
        try:call()
        except ValueError:rejected+=1
    a.check(rejected==5,'reject_invalid_inputs')
    return dict(status='PASS',checks=a.checks,rejects=rejected,new_encoder_forwards=0,nearest_neighbor_calls=0,real_GT_masks=0)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run-root',type=Path);ap.add_argument('--protocol',type=Path);ap.add_argument('--output',type=Path);ap.add_argument('--selftest',action='store_true');args=ap.parse_args()
    if args.selftest:print(json.dumps(selftest(),sort_keys=True));return
    if args.run_root is None or args.protocol is None or args.output is None:ap.error('--run-root, --protocol and --output are required')
    args.output.mkdir(parents=True,exist_ok=False)
    try:
        result=audit(args.protocol,args.run_root,args.output)
        print(json.dumps({k:result[k] for k in ['status','checks_passed','numeric_values_compared','max_numeric_difference']},sort_keys=True))
    except Exception as e:
        with (args.output/'failure.json').open('x') as f:json.dump(dict(status='FAILED',error=repr(e),traceback=traceback.format_exc(),auditor_sha256=sha(__file__),new_encoder_forwards=0,nearest_neighbor_calls=0),f,indent=2)
        raise


if __name__=='__main__':main()
