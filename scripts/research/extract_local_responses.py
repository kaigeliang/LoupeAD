#!/usr/bin/env python3
"""Frozen CPU extraction of GT-free HF blobs plus separate GT diagnostics/atlas.

No model, encoder, inference adaptation, feature selection or classifier is run.
GT is passed only to match_gt() and qualitative atlas helpers, never blob_features().
"""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import argparse
from collections import Counter
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import time
import zipfile
import numpy as np
import scipy
import cv2
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
from scipy.ndimage import label, find_objects

HELPER_SHA = '84c411843390f38236b1c7bd58f723eff972a57d510add4cdcd9f02a3d8c0f85'
PROTOCOL_SHA = 'd5391a5d59d913c9398cb4e6e2f1603c50e99704dd51df2d9bb4fd40d8790177'
_helper = Path(__file__).with_name('extract_rank_error_maps.py')
if hashlib.sha256(_helper.read_bytes()).hexdigest() != HELPER_SHA:
    raise ValueError('Pinned CPU helper mismatch')
import extract_rank_error_maps as base

FEATURES = ('area', 'area_fraction', 'bbox_fill', 'peak_over_pixel_threshold',
            'mean_excess_over_pixel_threshold', 'peak_border_distance', 'border14_fraction',
            'ring_contrast_ratio', 'W_support_fraction', 'H_support_fraction',
            'L_support_fraction', 'WH_contribution_ratio')
IDENTITY = ('class_name', 'seed', 'condition', 'image')


def thread_observation(stage):
    """Resource guard includes real Linux tasks, not just OpenCV configuration."""
    task_dir = Path('/proc/self/task')
    actual = len(list(task_dir.iterdir())) if task_dir.is_dir() else None
    observed = dict(stage=stage, opencv_threads=cv2.getNumThreads(),
                    opencv_opencl=bool(cv2.ocl.useOpenCL()), linux_task_count=actual)
    base.require(not observed['opencv_opencl'], 'OpenCV OpenCL setting changed')
    if sys.platform.startswith('linux'):
        base.require(actual == 1, 'CPU thread protocol violation: ' + repr(observed))
    return observed


def key(row):
    return tuple(row[k] for k in IDENTITY)


def ratio(numerator, denominator):
    if not np.isfinite(numerator) or not np.isfinite(denominator) or denominator <= 0:
        return None
    value = float(numerator / denominator)
    return value if np.isfinite(value) else None


def peak_ring(hf, positive, py, px):
    """14 < Chebyshev distance <= 28, clipped, excluding ALL HF positives."""
    h, w = hf.shape
    y0, y1 = max(0, py-28), min(h, py+29)
    x0, x1 = max(0, px-28), min(w, px+29)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    dist = np.maximum(np.abs(yy-py), np.abs(xx-px))
    ring = (dist > 14) & (dist <= 28) & ~positive[y0:y1, x0:x1]
    return hf[y0:y1, x0:x1][ring], [x0, y0, x1, y1]


def blob_features(maps, thresholds, scales):
    """Pure GT-free extractor. Coordinates are x,y; bounding boxes half-open."""
    hf = np.asarray(maps['HF'])
    base.require(hf.ndim == 2 and np.isfinite(hf).all(), 'Invalid HF map')
    for arm in base.MAPS:
        base.require(maps[arm].shape == hf.shape and np.isfinite(maps[arm]).all(), 'Map shape/finiteness')
        base.require(np.isfinite(thresholds[arm]), 'Invalid pixel threshold')
    h, w = hf.shape
    positive = hf > thresholds['HF']
    cc, number = label(positive, np.ones((3, 3), dtype=np.uint8))
    boxes = find_objects(cc)
    # Match the original float32 branch contributions before float64 summaries.
    wc = np.asarray(.5 * maps['W'] / scales['W']['iqr'], dtype=np.float32)
    hc = np.asarray(.5 * maps['H'] / scales['H']['iqr'], dtype=np.float32)
    result = []
    for bid, box in enumerate(boxes, 1):
        ys, xs = np.nonzero(cc[box] == bid)
        ys = ys + box[0].start; xs = xs + box[1].start
        values = np.asarray(hf[ys, xs], dtype=np.float64)
        peak_i = int(np.argmax(values))  # np.nonzero is row-major; first tie wins.
        py, px = int(ys[peak_i]), int(xs[peak_i])
        peak, mean = float(values[peak_i]), float(values.mean())
        area = int(values.size)
        x0, y0, x1, y1 = box[1].start, box[0].start, box[1].stop, box[0].stop
        ring, ring_box = peak_ring(hf, positive, py, px)
        ring_median = float(np.median(np.asarray(ring, dtype=np.float64))) if ring.size else None
        wmean = float(np.mean(wc[ys, xs], dtype=np.float64))
        hmean = float(np.mean(hc[ys, xs], dtype=np.float64))
        border = np.minimum.reduce((ys, xs, h-1-ys, w-1-xs))
        feature = dict(area=area, area_fraction=area/(h*w), bbox_fill=area/((x1-x0)*(y1-y0)),
            peak_over_pixel_threshold=ratio(peak, thresholds['HF']),
            mean_excess_over_pixel_threshold=ratio(mean-thresholds['HF'], thresholds['HF']),
            peak_border_distance=min(py, px, h-1-py, w-1-px),
            border14_fraction=float(np.mean(border < 14)),
            ring_contrast_ratio=None if ring_median is None else ratio(peak-ring_median, peak),
            W_support_fraction=float(np.mean(maps['W'][ys, xs] > thresholds['W'])),
            H_support_fraction=float(np.mean(maps['H'][ys, xs] > thresholds['H'])),
            L_support_fraction=float(np.mean(maps['L'][ys, xs] > thresholds['L'])),
            WH_contribution_ratio=ratio(wmean, wmean+hmean))
        base.require(tuple(feature) == FEATURES, 'Feature schema changed')
        result.append(dict(blob_id=bid, bbox_xyxy=[x0,y0,x1,y1], peak_xy=[px,py],
            ring_count=int(ring.size), ring_valid=feature['ring_contrast_ratio'] is not None,
            ring_bbox_xyxy=ring_box, validity={k:v is not None for k,v in feature.items()}, features=feature))
    return result, cc


def match_gt(gt, blobs, predicted_cc):
    """Posthoc sidecar only. Does not alter IDs, feature values or predictions."""
    base.require(gt.shape == predicted_cc.shape and np.isin(gt,[0,1]).all(), 'Invalid diagnostic GT')
    gtcc, number = label(gt.astype(bool), np.ones((3,3), dtype=np.uint8))
    areas = np.bincount(gtcc.ravel(), minlength=number+1)
    boxes = find_objects(gtcc)
    components = [dict(component_id=i, area=int(areas[i]), small=bool(areas[i]<=196),
        bbox_xyxy=[box[1].start,box[0].start,box[1].stop,box[0].stop]) for i,box in enumerate(boxes,1)]
    matches = []
    for blob in blobs:
        x0,y0,x1,y1 = blob['bbox_xyxy']
        region = predicted_cc[y0:y1,x0:x1] == blob['blob_id']
        ids, counts = np.unique(gtcc[y0:y1,x0:x1][region], return_counts=True)
        px,py = blob['peak_xy']; peak_gt=int(gtcc[py,px])
        matches.append(dict(blob_id=blob['blob_id'], peak_gt_component_id=peak_gt,
            is_small_peak=bool(peak_gt and areas[peak_gt]<=196),
            gt_intersections=[dict(component_id=int(i),area=int(areas[i]),small=bool(areas[i]<=196),
                overlap_pixels=int(n)) for i,n in zip(ids,counts) if i>0]))
    return dict(gt_components=components, blob_matches=matches), gtcc


def diagnostic_zoom(gt_info, hf, width=128):
    """Visual-only GT use. Minimum128 box, component bbox+14 margin when larger."""
    small = {x['component_id']:x for x in gt_info['gt_components'] if x['small']}
    hit = sorted({x['component_id'] for b in gt_info['blob_matches'] for x in b['gt_intersections'] if x['small']})
    chosen = hit[0] if hit else (min(small) if small else None)
    h,w = hf.shape
    if chosen is not None:
        x0,y0,x1,y1=small[chosen]['bbox_xyxy']
        cx,cy=(x0+x1)/2,(y0+y1)/2
        zw,zh=max(width,x1-x0+28),max(width,y1-y0+28)
        why='first_matched_small_GT' if hit else 'first_small_GT'
    else:
        py,px=np.unravel_index(int(np.argmax(hf)),hf.shape)
        cx,cy=px+.5,py+.5;zw=zh=width;why='HF_global_peak_no_small_GT'
    x0=max(0,int(np.floor(cx-zw/2)));y0=max(0,int(np.floor(cy-zh/2)))
    x1=min(w,int(np.ceil(cx+zw/2)));y1=min(h,int(np.ceil(cy+zh/2)))
    return dict(bbox_xyxy=[x0,y0,x1,y1],component_id=chosen,selection=why)


def render_atlas(cases, out):
    """Five fixed panels; four cases per sheet. All arrays are display-only."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    out.mkdir()
    manifest=[]
    for page_start in range(0,len(cases),4):
        selected=cases[page_start:page_start+4]
        fig,axes=plt.subplots(4,5,figsize=(20,17),dpi=120,squeeze=False)
        fig.subplots_adjust(left=.025,right=.94,top=.92,bottom=.035,wspace=.045,hspace=.31)
        for row in range(4):
            for col in range(5):axes[row,col].set_axis_off()
            if row>=len(selected):continue
            case=selected[row];rgb,gt,hf,pred=case['rgb'],case['gt'],case['hf'],case['positive']
            tau=case['metadata']['pixel_threshold_HF']
            base.require(np.isfinite(tau) and tau>0,'Atlas cannot normalize invalid pixel threshold')
            values=np.asarray(hf,dtype=np.float64)/tau
            axes[row,0].imshow(rgb,interpolation='nearest')
            axes[row,1].imshow(gt,cmap='gray',vmin=0,vmax=1,interpolation='nearest')
            axes[row,2].imshow(values,cmap='inferno',vmin=0,vmax=2,interpolation='nearest')
            axes[row,3].imshow(pred,cmap='gray',vmin=0,vmax=1,interpolation='nearest')
            if gt.any() and not gt.all():axes[row,3].contour(gt,levels=[.5],colors=['cyan'],linewidths=.65)
            x0,y0,x1,y1=case['metadata']['zoom']['bbox_xyxy']
            axes[row,4].imshow(rgb[y0:y1,x0:x1],interpolation='nearest')
            crop_gt=gt[y0:y1,x0:x1];crop_pred=pred[y0:y1,x0:x1]
            if crop_gt.any() and not crop_gt.all():axes[row,4].contour(crop_gt,levels=[.5],colors=['cyan'],linewidths=.8)
            if crop_pred.any() and not crop_pred.all():axes[row,4].contour(crop_pred,levels=[.5],colors=['yellow'],linewidths=.8,linestyles='--')
            captions=['Condition-correct RGB','Sealed GT448',f'HF / pixel threshold; max={values.max():.4g}',
                      'HF > pixel threshold; cyan=GT','Zoom: cyan=GT, yellow dashed=HF mask']
            for col,text in enumerate(captions):axes[row,col].set_title(text,fontsize=9,pad=4)
            meta=case['metadata'];r=meta['representative']
            title=f"{r['image']} | {r['condition']} seed={r['seed']} | "
            title+=f"prior new-small-FN observations={r['lost_observations']}" if 'lost_observations' in r else 'fixed normal FP representative'
            axes[row,0].text(0,1.15,title,transform=axes[row,0].transAxes,fontsize=10,fontweight='bold',ha='left')
            axes[row,0].text(0,-.085,f"pixel threshold={tau:.6g}; HF top={meta['HF_top']:.6g}, max={meta['HF_max']:.6g}",
                             transform=axes[row,0].transAxes,fontsize=8)
            axes[row,4].text(0,-.085,str(meta['zoom'].get('selection','synthetic')) + f" | xyxy={meta['zoom']['bbox_xyxy']}",
                             transform=axes[row,4].transAxes,fontsize=7)
            manifest.append(dict(**meta,page=page_start//4+1,row=row+1))
        cax=fig.add_axes([.955,.2,.012,.6])
        cb=fig.colorbar(ScalarMappable(norm=Normalize(0,2),cmap='inferno'),cax=cax,ticks=[0,1,2])
        cb.ax.axhline(1,color='cyan',linewidth=1)
        cb.set_label('HF / original pixel threshold; threshold=1; values >2 clipped for display',fontsize=9)
        page=page_start//4+1;fig.suptitle(f'Frozen local-response atlas | sheet {page} | original maps, no human-gold claim',fontsize=14,y=.99)
        fig.savefig(out/f'sheet_{page:02d}.png',dpi=120,facecolor='white');plt.close(fig)
    return manifest


def load_json_gz(path):
    with gzip.open(path,'rt') as f:return json.load(f)


def validate_plan(path,root,expected):
    base.require(base.sha(path)==expected,'Frozen local-response protocol mismatch')
    p=base.read(path)
    base.require(p['version']=='local-response-diagnosis-v1','Wrong protocol version')
    s=p['scope'];c=p['compute']
    base.require(tuple(s['classes'])==base.CLASSES and tuple(s['seeds'])==base.SEEDS and
        tuple(s['conditions'])==base.CONDITIONS and s['all_readout_rows']==13320 and
        s['test_observations']==11520 and s['normal_fit']==s['normal_threshold']==50 and s['K']==4,'Scope mismatch')
    base.require(c['CPU_only'] and c['threads']==1 and c['new_encoder_forwards']==c['new_gpu_jobs']==0 and
        0<c['max_wall_seconds']<=7200 and Path(p['source']['root']).resolve()==root,'Compute/source mismatch')
    base.require(tuple(p['primary_diagnosis']['features'])==FEATURES,'Feature list changed')
    return p


def run(root,out,inputs_root,protocol_path,expected):
    start=time.perf_counter();root=root.resolve();inputs_root=inputs_root.resolve()
    plan=validate_plan(protocol_path,root,expected)
    def guard():base.require(time.perf_counter()-start<plan['compute']['max_wall_seconds'],'CPU wall-time cap exceeded')
    base.require(not out.exists() and not out.resolve().is_relative_to(root),'New output outside source required')
    out.mkdir(parents=True);verified={};streams=[];thread_observations=[]
    try:
        thread_observations.append(thread_observation('startup'))
        base.verify_files(inputs_root,plan['input_sha256'],verified)
        prior_dir=inputs_root/'research/outputs/rank_error_bridge_v1/map_extract'
        prior=base.read(prior_dir/'receipt.json')
        base.require(prior['status']=='PASS_FROZEN_MAP_EXTRACTION' and prior['extractor_sha256']==HELPER_SHA,'Uncertified previous extraction')
        base.verify_files(prior_dir,prior['output_sha256'],verified)
        old_rows=load_json_gz(prior_dir/'readouts.json.gz');old={key(x):x for x in old_rows}
        base.require(len(old)==len(old_rows)==13320,'Previous readout keys')
        source=plan['source']
        base.verify_files(root,{'score_receipt.json':source['root_score_receipt_sha256'],
            'protocol.json':source['source_protocol_sha256'],'geometry.py':source['geometry_sha256'],
            'evaluation/masks.npz':source['gt_sha256']},verified)
        receipt=base.read(root/'score_receipt.json');source_protocol=base.read(root/'protocol.json')
        base.verify_files(root,receipt['artifacts'],verified);base.verify_files(root,receipt['source_sha256'],verified)
        seal=base.read(root/'evaluationinput_seal.json');base.verify_files(root,seal['artifacts'],verified)
        eindex=base.read(root/'evaluation/index.json')
        elook={(x['class_name'],x['condition'],x['image']):(i,x) for i,x in enumerate(eindex)}
        base.require(len(elook)==len(eindex)==3840,'Evaluation key coverage')
        mask_temp=out/'_masks.npy'
        with zipfile.ZipFile(root/'evaluation/masks.npz') as z:
            base.require(z.namelist()==['masks.npy'] and z.getinfo('masks.npy').file_size<(1<<30),'Unsafe mask archive')
            with z.open('masks.npy') as src,mask_temp.open('xb') as dst:shutil.copyfileobj(src,dst,8<<20)
        masks=np.load(mask_temp,mmap_mode='r',allow_pickle=False)
        base.require(masks.shape==(3840,448,448) and masks.dtype==np.uint8,'Mask shape/dtype')
        spec=importlib.util.spec_from_file_location('_frozen_crop6_geometry',root/'geometry.py')
        geom=importlib.util.module_from_spec(spec);spec.loader.exec_module(geom)
        representatives=plan['prior_failure_cohort']['representatives']+plan['normal_atlas_representatives']
        base.require(len(representatives)==88 and len({key(x) for x in representatives})==88,'Atlas representative coverage')
        rep_lookup={key(x):i for i,x in enumerate(representatives)};cases={}
        images=base.JsonArray(out/'images.json.gz');blobs_out=base.JsonArray(out/'blobs.json.gz');matches_out=base.JsonArray(out/'matches.json.gz')
        streams=[images,blobs_out,matches_out];seen=set();groups={};invalid=Counter()
        base.require(set(receipt['groups'])=={f'{c}_s{s}' for c in base.CLASSES for s in base.SEEDS},'Group coverage')
        for cls in base.CLASSES:
            for seed in base.SEEDS:
                guard();gstart=time.perf_counter();gname=f'{cls}_s{seed}';binding=receipt['groups'][gname]
                base.verify_files(root,{binding['receipt']:binding['sha256']},verified)
                d=root/'groups'/gname;gr=base.read(d/'score_receipt.json')
                base.require(gr['status']=='SCORES_SEALED' and gr['protocol_sha256']==source['source_protocol_sha256'],'Group receipt binding')
                base.verify_files(d,gr['artifacts'],verified)
                index=base.read(d/'index.json');params=base.read(d/'parameters.json');scores=base.read(d/'scores.json')
                raw=np.load(d/'rawmaps.npy',mmap_mode='r',allow_pickle=False)
                base.require(raw.shape==(len(index),3,448,448) and raw.dtype==np.float32,'Raw map shape/dtype')
                base.require(len(scores)==len(index)==gr['records'],'Group record count')
                tau=prior['groups'][gname]['pixel_thresholds'];scales=params['scales']
                group_error=0.;score_error=0.;decisions=0;group_blobs=0;group_zero=0;group_test=0
                for i,row in enumerate(index):
                    guard();ident={k:row[k] for k in IDENTITY};rk=key(row)
                    base.require(rk in old and rk not in seen and row['seed']==seed and row['class_name']==cls,'Row identity mismatch')
                    seen.add(rk);prev=old[rk]
                    base.require(prev['group']==row['group'],'Group role mismatch')
                    stored=scores[i];base.require(stored['index']==i and all(stored[k]==v for k,v in row.items()),'Score row mismatch')
                    maps=base.make_maps(raw[i],scales)
                    readouts={a:dict(zip(('top','max'),base.readout(m))) for a,m in maps.items()}
                    for arm in base.MAPS:
                        for statistic in ('top','max'):
                            err=abs(readouts[arm][statistic]-prev['maps'][arm][statistic]);group_error=max(group_error,err)
                            base.require(err==0.,'Frozen raw readout parity failed: '+gname+'/'+arm+'/'+statistic)
                    rebuilt={};preds={}
                    for arm in base.ALL_ARMS:
                        map_arm='W' if arm=='AD_P' else base.ARM_MAP[arm]
                        top=prev['native_top'] if arm=='AD_P' else readouts[map_arm]['top'];maximum=readouts[map_arm]['max']
                        ap=params['arms'][arm]
                        value=max((top-ap['top']['median'])/ap['top']['iqr'],(maximum-ap['max']['median'])/ap['max']['iqr'])
                        score_error=max(score_error,abs(value-stored['scores'][arm]))
                        base.require(np.isclose(value,stored['scores'][arm],rtol=2e-5,atol=2e-5),'Old scalar parity failed')
                        pred=value>ap['threshold'];base.require(pred==(stored['scores'][arm]>ap['threshold']),'Old strict decision parity failed')
                        rebuilt[arm]=float(value);preds[arm]=bool(pred);decisions+=1
                    b,cc=blob_features(maps,tau,scales)
                    for blob in b:
                        blobs_out.add(dict(**ident,group=row['group'],**blob))
                        invalid.update(k for k,v in blob['features'].items() if v is None)
                    group_blobs+=len(b);group_zero+=not b
                    images.add(dict(**ident,group=row['group'],group_row=i,blob_count=len(b),
                        HF_top=readouts['HF']['top'],HF_max=readouts['HF']['max'],pixel_threshold_HF=tau['HF'],
                        has_pixel_support=bool(b),readouts=readouts,scores=rebuilt,predictions=preds))
                    if row['group']=='test':
                        group_test+=1;mi,er=elook[(cls,row['condition'],row['image'])];gt=masks[mi]
                        base.require(np.isin(gt,[0,1]).all() and int(gt.sum())==er['mask448_pixels'],'GT pixel-count mismatch')
                        base.require(er['label']==int('/Anomaly/' in row['image']) and (er['label'] or not gt.any()),'GT label mismatch')
                        diagnostic,gtcc=match_gt(gt,b,cc)
                        matches_out.add(dict(**ident,GT_row=mi,label=er['label'],**diagnostic))
                        if rk in rep_lookup:
                            rgb_path=root/'assets/rgb'/row['image'];rgb_sha=base.sha(rgb_path)
                            base.require(rgb_sha==source_protocol['input_files']['assets/rgb/'+row['image']],'Atlas RGB hash mismatch')
                            rgb,*unused=geom.load_views(root,row['image'],row['condition'])
                            if not cases:thread_observations.append(thread_observation('first_load_views'))
                            base.require(rgb.shape==(448,448,3) and rgb.dtype==np.uint8,'Atlas RGB geometry')
                            native_wh=unused[-1];base.require(tuple(native_wh)==(er['width'],er['height']),'Atlas native dimensions')
                            zoom=diagnostic_zoom(diagnostic,maps['HF'])
                            metadata=dict(representative=representatives[rep_lookup[rk]],RGB_sha256=rgb_sha,
                                group=gname,group_row=i,GT_row=mi,pixel_threshold_HF=tau['HF'],
                                HF_top=readouts['HF']['top'],HF_max=readouts['HF']['max'],zoom=zoom,
                                geometry_sha256=source['geometry_sha256'],rawmaps_sha256=gr['artifacts']['rawmaps.npy'])
                            cases[rep_lookup[rk]]=dict(rgb=rgb.copy(),gt=gt.copy(),hf=maps['HF'].copy(),positive=(cc>0),metadata=metadata)
                groups[gname]=dict(rows=len(index),test_rows=group_test,blob_rows=group_blobs,zero_blob_rows=group_zero,
                    max_readout_error=group_error,max_scalar_error=score_error,strict_decision_checks=decisions,
                    pixel_thresholds=tau,elapsed_seconds=time.perf_counter()-gstart)
                del raw
                print(json.dumps(dict(stage='GROUP_COMPLETE',group=gname,total_elapsed_seconds=time.perf_counter()-start,**groups[gname])),flush=True)
        for stream in streams:stream.close()
        streams=[]
        base.require(len(seen)==images.count==13320 and matches_out.count==11520,'Final image coverage')
        base.require(len(cases)==88,'Missing atlas representative')
        thresholds={g:info['pixel_thresholds'] for g,info in groups.items()};base.write(out/'thresholds.json',thresholds)
        guard();atlas_manifest=render_atlas([cases[i] for i in range(88)],out/'atlas')
        thread_observations.append(thread_observation('atlas_complete'))
        base.require(len(atlas_manifest)==88 and len(list((out/'atlas').glob('sheet_*.png')))==22,'Atlas coverage')
        base.write(out/'atlas_manifest.json',dict(cases=atlas_manifest,pages=22,cases_per_page=4,
            panel_count=5,color_range=[0,2],pixel_threshold_color_value=1,GT_in_candidate=False))
        del masks;mask_temp.unlink();guard()
        names=['images.json.gz','blobs.json.gz','matches.json.gz','thresholds.json','atlas_manifest.json']
        names += [str(p.relative_to(out)) for p in sorted((out/'atlas').glob('*.png'))]
        import PIL, matplotlib
        result=dict(status='PASS_LOCAL_RESPONSE_EXTRACTION',protocol_sha256=expected,extractor_sha256=base.sha(__file__),
            helper_sha256=HELPER_SHA,source_sha256=verified,output_sha256={n:base.sha(out/n) for n in names},
            image_rows=images.count,blob_rows=blobs_out.count,match_image_rows=matches_out.count,
            groups=groups,invalid_feature_counts=dict(invalid),atlas_cases=88,atlas_pages=22,
            feature_names=list(FEATURES),GT_free_files=['images.json.gz','blobs.json.gz','thresholds.json'],
            GT_diagnostic_only_files=['matches.json.gz','atlas_manifest.json','atlas/'],
            implementation_clarifications=dict(mean_excess_over_pixel_threshold='(mean(HF_blob)-theta_HF)/theta_HF',
                ring='14<Chebyshev_distance<=28; exclude ALL HF-positive pixels; denominator nonpositive/nonfinite ->null',
                coordinates='x,y; half-open bbox; row-major first maximum',
                zoom='first matched-small component ID, else firstsmall ID, else global HF peak; minimum128 extent with14 margin'),
            elapsed_seconds=time.perf_counter()-start,new_gpu_work=False,encoder_forwards=0,
            runtime=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,Pillow=PIL.__version__,
                opencv=cv2.__version__,matplotlib=matplotlib.__version__,threads=1,thread_observations=thread_observations))
        base.write(out/'receipt.json',result)
        print(json.dumps({k:result[k] for k in ['status','image_rows','blob_rows','match_image_rows','atlas_cases','atlas_pages','elapsed_seconds']}),flush=True)
    except Exception as exc:
        for stream in streams:
            try:stream.close()
            except Exception:pass
        base.write(out/'failure.json',dict(status='FAILED_NO_AUTO_RETRY',error=repr(exc),protocol_sha256=expected,
            extractor_sha256=base.sha(__file__),source_sha256=verified,thread_observations=thread_observations,elapsed_seconds=time.perf_counter()-start))
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--inputs-root',type=Path,required=True)
    p.add_argument('--protocol',type=Path,required=True)
    p.add_argument('--expected-protocol-sha256',default=PROTOCOL_SHA)
    a=p.parse_args();run(a.root,a.out,a.inputs_root,a.protocol,a.expected_protocol_sha256)


if __name__=='__main__':main()
