"""Frozen CPU mask x smoothing diagnostic from verified four-view raw grids.

Stages preflight / prepare / evaluate use fresh directories. No model code or
GPU execution. Prepare seals normal-only calibration before GT decoding.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import time
from pathlib import Path

for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
import torch
from scipy.ndimage import gaussian_filter, label, find_objects
torch.set_num_threads(2)

ARMS=[('mask_s4',True,4),('mask_s0',True,0),('raw_s4',False,4),('raw_s0',False,0)]
PIXEL=['pixel_ap','pixel_auroc','aupro_005','aupro_030']


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return json.loads(Path(path).read_text())
def save(path,obj):
    with Path(path).open('x') as f: json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False)
def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def render(grid,shape,sigma):
    x=torch.from_numpy(np.asarray(grid,np.float32).copy())[None,None]
    m=torch.nn.functional.interpolate(x,size=tuple(int(v) for v in shape),mode='bilinear',align_corners=False)[0,0].numpy()
    return gaussian_filter(m,sigma=sigma) if sigma else m
def image_score(grid):
    x=grid.ravel().astype(np.float64);return float(np.sort(x)[-max(1,int(len(x)*.01)):].mean())
def grid_from(z,si,masked):
    g=z['views'][si].astype(np.float64).mean(axis=0)
    return np.where(z['keep'],g,0) if masked else g


def setup(path):
    p=read(path);assert p['status']=='FROZEN';assert sha(__file__)==p['runner_sha256']
    old=Path(p['old_run']); source=Path(p['upstream_source']);raw=old/'rebuild01'
    for rel,h in p['old_inputs'].items():assert sha(old/rel)==h,rel
    for rel,h in p['upstream_inputs'].items():assert sha(source/rel)==h,rel
    rows=read(raw/'manifest.json');selection=read(source/'research/outputs/p1_cpu_prep/selection_manifest.json')
    assert len(rows)==224 and len({r['image'] for r in rows})==224
    return p,old,source,raw,rows,selection


def verify_arrays(raw,rows):
    for r in rows:
        assert sha(raw/r['file'])==r['sha256'],r['file']
        with np.load(raw/r['file']) as z:
            assert z['views'].shape[:2]==(3,4)
            assert z['views'].shape[2:]==z['keep'].shape==tuple(z['grid_hw'])
            assert np.isfinite(z['views']).all() and z['views'].min()>=0
            assert len(z['original_hw'])==2 and min(z['original_hw'])>0


def preflight(p,old,source,raw,rows,selection,out):
    t=time.monotonic();verify_arrays(raw,rows)
    prep={r['source_path']:r for r in read(source/'research/outputs/p1_cpu_prep/prepared_files.json')['files']}
    samples={r['image']:r for r in selection['samples']};ids={r['image'] for r in rows}
    refs={r for c in p['classes'] for s in p['seeds'] for r in selection['classes'][c]['references'][str(s)]['4']}
    assert len(refs)==47 and not refs&ids
    rgb={im:sha(source/prep[im]['local_path']) for im in sorted(ids|refs)}
    assert all(h==prep[im]['sha256'] for im,h in rgb.items()) and len(set(rgb.values()))==271
    gt={samples[r['image']]['mask']:sha(source/'data/visa_p1/raw'/samples[r['image']]['mask']) for r in rows if r['role']=='query' and samples[r['image']]['mask']}
    assert len(gt)==48 and all(h==prep[im]['sha256'] for im,h in gt.items())
    assert not torch.cuda.is_initialized()
    save(out/'receipt.json',dict(status='CACHE_AND_SOURCE_HASH_PASS',arrays=224,unique_rgb=271,gt_files_hashed_not_decoded=48,
         rgb_sha256=rgb,gt_sha256=gt,cache_manifest_sha256=sha(raw/'manifest.json'),protocol_sha256=p['_protocol_sha'],runner_sha256=sha(__file__),elapsed_seconds=time.monotonic()-t,model_forwards=0,gpu_used=False))


def prepare(p,old,source,raw,rows,selection,out):
    t=time.monotonic();verify_arrays(raw,rows)
    oldscores={(r['image'],r['seed']):r for r in read(old/'score01/scores.json') if r['arm']=='map_mean'}
    scores=[];baseline_checks=0;monotonic_checks=0
    for ri,r in enumerate(x for x in rows if x['role'] in ['cal','query']):
        with np.load(raw/r['file']) as z:
            for si,seed in enumerate(p['seeds']):
                prev={}
                for arm,masked,sigma in ARMS:
                    g=grid_from(z,si,masked);score=image_score(g);q=None
                    if masked:
                        assert score==oldscores[r['image'],seed]['score'];baseline_checks+=1
                    if r['role']=='cal':
                        m=render(g,z['original_hw'],sigma);q=float(np.quantile(m,.999))
                        if arm=='mask_s4':assert q==oldscores[r['image'],seed]['pixel_cal_q999'];baseline_checks+=1
                        if masked:prev[sigma]=m
                        else:assert np.all(m>=prev[sigma]);monotonic_checks+=1
                    scores.append(dict(image=r['image'],class_name=r['class_name'],role=r['role'],seed=seed,arm=arm,score=score,pixel_q999=q))
        if (ri+1)%16==0:print('PREPARED',ri+1,'seconds',round(time.monotonic()-t,1),flush=True)
        assert time.monotonic()-t<p['resources']['prepare_seconds']
    thresholds=[]
    for c in p['classes']:
        for seed in p['seeds']:
            for arm,_,_ in ARMS:
                cc=[r for r in scores if r['class_name']==c and r['seed']==seed and r['arm']==arm and r['role']=='cal'];assert len(cc)==16
                thresholds.append(dict(class_name=c,seed=seed,arm=arm,image=max(r['score'] for r in cc),pixel=max(r['pixel_q999'] for r in cc)))
    lookup={(r['image'],r['seed'],r['arm']):r for r in scores}
    assert len(lookup)==len(scores)==1920 and len(thresholds)==48
    for r in scores:
        partner=r['arm'].replace('_s4','_s0')
        assert r['score']==lookup[r['image'],r['seed'],partner]['score']
    ts={(r['class_name'],r['seed'],r['arm']):r for r in thresholds}
    for r in thresholds:assert r['image']==ts[r['class_name'],r['seed'],r['arm'].replace('_s4','_s0')]['image']
    save(out/'scores.json',scores);save(out/'thresholds.json',thresholds)
    save(out/'seal.json',dict(status='CALIBRATION_AND_SCORES_SEALED_BEFORE_GT_DECODE',scores_sha256=sha(out/'scores.json'),thresholds_sha256=sha(out/'thresholds.json'),
         protocol_sha256=p['_protocol_sha'],runner_sha256=sha(__file__),cache_manifest_sha256=sha(raw/'manifest.json'),
         baseline_scalar_checks=baseline_checks,calibration_monotonic_maps=monotonic_checks,gt_decodes=0,model_forwards=0,gpu_used=False,elapsed_seconds=time.monotonic()-t))


def evaluate(p,old,source,raw,rows,selection,out,prepared):
    import cv2
    from sklearn.metrics import roc_auc_score,average_precision_score
    t=time.monotonic();verify_arrays(raw,rows)
    seal=read(prepared/'seal.json');assert seal['status']=='CALIBRATION_AND_SCORES_SEALED_BEFORE_GT_DECODE'
    assert seal['protocol_sha256']==p['_protocol_sha'] and seal['runner_sha256']==sha(__file__) and seal['cache_manifest_sha256']==sha(raw/'manifest.json')
    assert sha(prepared/'scores.json')==seal['scores_sha256'] and sha(prepared/'thresholds.json')==seal['thresholds_sha256']
    scores={(r['image'],r['seed'],r['arm']):r for r in read(prepared/'scores.json')}
    thresholds={(r['class_name'],r['seed'],r['arm']):r for r in read(prepared/'thresholds.json')}
    samples={r['image']:r for r in selection['samples']}
    prep={r['source_path']:r for r in read(source/'research/outputs/p1_cpu_prep/prepared_files.json')['files']}
    oldmetrics={(r['class_name'],r['seed']):r for r in read(old/'evaluate01/metrics.json') if r['arm']=='map_mean'}
    olddec={(r['image'],r['seed']):r for r in read(old/'evaluate01/decisions.json') if r['arm']=='map_mean'}
    legacy=module(old/'source/scripts/research/run_local_view_fusion.py','frozen_exact_metrics')
    kernel=module(old/'source/research/course/metrics.py','frozen_pixel_kernel');H=kernel.PixelHistogram
    metrics=[];observations=[];components=[];numeric=[];gt_identity=[];parity=[];query_mono=0
    for c in p['classes']:
        rr=[r for r in rows if r['class_name']==c and r['role']=='query'];assert len(rr)==24
        gts=[];ccs=[];small=[];arrays=[];shapes=[];y=[]
        for r in rr:
            with np.load(raw/r['file']) as z:arrays.append(dict(views=z['views'],keep=z['keep']));shapes.append(tuple(z['original_hw']))
            mp=samples[r['image']]['mask'];y.append(samples[r['image']]['label']=='anomaly')
            if mp:
                path=source/'data/visa_p1/raw'/mp;assert sha(path)==prep[mp]['sha256'];g=cv2.imread(str(path),0)>0
                gt_identity.append(dict(image=r['image'],mask=mp,sha256=sha(path)))
            else:g=np.zeros(shapes[-1],bool)
            assert g.shape==shapes[-1];cc,n=label(g,np.ones((3,3)));areas=np.bincount(cc.ravel());boxes=find_objects(cc)
            sm=[k for k in range(1,n+1) if areas[k]*(448/min(g.shape))**2<=196]
            for k in sm:
                box=boxes[k-1];components.append(dict(image=r['image'],class_name=c,component=k,area=int(areas[k]),bbox_yx=[box[0].start,box[1].start,box[0].stop,box[1].stop]))
            gts.append(g);ccs.append(cc);small.append(sm)
        y=np.array(y);assert y.sum()==12 and not y[:12].any() and y[12:].all()
        for si,seed in enumerate(p['seeds']):
            base_t=thresholds[c,seed,'mask_s4'];base_dec=np.array([olddec[r['image'],seed]['decision'] for r in rr])
            for arm,masked,sigma in ARMS:
                maps=[render(grid_from(z,si,masked),shape,sigma) for z,shape in zip(arrays,shapes)]
                if not masked:
                    for z,shape,m in zip(arrays,shapes,maps):
                        assert np.all(m>=render(grid_from(z,si,True),shape,sigma));query_mono+=1
                lo=min(float(m.min()) for m in maps);hi=max(float(m.max()) for m in maps)
                h1=H(lo,hi,65536);h2=H(lo,hi,131072);subset=H(lo,hi,131072)
                for i,(m,g) in enumerate(zip(maps,gts)):
                    h1.add(m,g);h2.add(m,g)
                    if i in [0,1,12,13]:subset.add(m,g)
                m1=h1.result();m2=h2.result();exact=legacy.exact_metrics([maps[i] for i in [0,1,12,13]],[gts[i] for i in [0,1,12,13]])
                delta=max(abs(m1[k]-m2[k]) for k in PIXEL);exerr=max(abs(subset.result()[k]-exact[k]) for k in PIXEL)
                by_metric={k:dict(hist_delta=abs(m1[k]-m2[k]),subset_exact_delta=abs(subset.result()[k]-exact[k])) for k in PIXEL}
                numeric.append(dict(class_name=c,seed=seed,arm=arm,hist_delta=delta,subset_exact_delta=exerr,numeric_uncertain=max(delta,exerr)>.001,
                    per_metric=by_metric,uncertain_metrics=[k for k in PIXEL if max(by_metric[k].values())>.001]))
                np.savez_compressed(out/f'hist_{c}_{seed}_{arm}.npz',positive=h2.positive,negative=h2.negative,region_mass=h2.region_mass,regions=h2.regions,lo=lo,hi=hi)
                tau=thresholds[c,seed,arm];ss=np.array([scores[r['image'],seed,arm]['score'] for r in rr]);full=ss>tau['image']
                if masked:assert np.array_equal(full,base_dec)
                for mode,pt in [('frozen',base_t['pixel']),('recalibrated',tau['pixel'])]:
                    selected=[];total_small=hit=joint=fjoint=0;normal_area=[]
                    for i,(r,m,g,cc,sm) in enumerate(zip(rr,maps,gts,ccs,small)):
                        above=m>pt;nh=0
                        for k in sm:
                            region=cc==k;cov=float(above[region].mean());h=cov>=.1;nh+=int(h)
                            selected.append(dict(image=r['image'],class_name=c,seed=seed,arm=arm,mode=mode,component=k,coverage=cov,peak=float(m[region].max()),mean=float(m[region].mean()),hit=bool(h),joint=bool(h and base_dec[i]),full_joint=bool(h and full[i])))
                        if not y[i]:normal_area.append(float(above.mean()))
                        total_small+=len(sm);hit+=nh;joint+=nh*int(base_dec[i]);fjoint+=nh*int(full[i])
                        observations.append(dict(image=r['image'],class_name=c,seed=seed,arm=arm,mode=mode,label=int(y[i]),pixel_threshold=pt,
                            normal_fp_fraction=float(above.mean()) if not y[i] else None,small_components=len(sm),small_hits=nh,small_joint_hits=nh*int(base_dec[i]),full_joint_hits=nh*int(full[i]),
                            fixed_image_decision=bool(base_dec[i]),full_image_decision=bool(full[i]),score=float(ss[i]),image_threshold=tau['image']))
                        if arm=='mask_s4':
                            o=olddec[r['image'],seed];assert nh==o['small_hits'] and nh*int(base_dec[i])==o['small_joint_hits']
                    save(out/f'components_{c}_{seed}_{arm}_{mode}.json',selected)
                    rec=dict(class_name=c,seed=seed,arm=arm,mode=mode,pixel_threshold=pt,normal_fp_area=float(np.mean(normal_area)),normal_fp_area_max=max(normal_area),
                        small_components=total_small,small_hits=hit,small_joint_hits=joint,full_joint_hits=fjoint,small_hit_rate=hit/total_small,small_joint_rate=joint/total_small,full_joint_rate=fjoint/total_small,
                        image_auroc=float(roc_auc_score(y,ss)),image_ap=float(average_precision_score(y,ss)),full_recall=float(full[y].mean()),full_fpr=float(full[~y].mean()),**{k:m2[k] for k in PIXEL})
                    metrics.append(rec)
                if arm=='mask_s4':
                    o=oldmetrics[c,seed];err=max(abs(m2[k]-o[k]) for k in PIXEL);assert err<=1e-12
                    assert tau['pixel']==o['pixel_threshold'];parity.append(dict(class_name=c,seed=seed,max_metric_error=err))
                print('EVALUATED',c,seed,arm,'seconds',round(time.monotonic()-t,1),flush=True)
                assert time.monotonic()-t<p['resources']['evaluate_seconds']
    summary=[]
    for arm,_,_ in ARMS:
        for mode in ['frozen','recalibrated']:
            rr=[r for r in metrics if r['arm']==arm and r['mode']==mode];assert len(rr)==12
            keys=PIXEL+['normal_fp_area','small_hit_rate','small_joint_rate','full_joint_rate','image_auroc','image_ap','full_recall','full_fpr']
            summary.append(dict(arm=arm,mode=mode,macro={k:float(np.mean([r[k] for r in rr])) for k in keys},normal_fp_area_max=max(r['normal_fp_area_max'] for r in rr),
                component_event_totals={k:sum(r[k] for r in rr) for k in ['small_components','small_hits','small_joint_hits','full_joint_hits']}))
    for name,obj in [('metrics.json',metrics),('observations.json',observations),('component_identity.json',components),('numeric.json',numeric),('gt_identity.json',gt_identity),('baseline_parity.json',parity),('summary.json',summary)]:save(out/name,obj)
    assert len(components)==78 and len(gt_identity)==48 and not torch.cuda.is_initialized()
    save(out/'receipt.json',dict(status='COMPLETE_DESCRIPTIVE_FACTORIAL',elapsed_seconds=time.monotonic()-t,model_forwards=0,gpu_used=False,gt_decodes=48,
        query_mask_monotonic_maps=query_mono,baseline_metric_groups=len(parity),numeric_uncertain_groups=sum(r['numeric_uncertain'] for r in numeric),
        prepare_seal_sha256=sha(prepared/'seal.json'),protocol_sha256=p['_protocol_sha'],runner_sha256=sha(__file__),
        output_sha256={f.name:sha(f) for f in out.iterdir() if f.is_file()}))


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('stage',choices=['preflight','prepare','evaluate']);ap.add_argument('--protocol',required=True,type=Path);ap.add_argument('--output',required=True,type=Path);ap.add_argument('--prepared',type=Path)
    a=ap.parse_args();p,old,source,raw,rows,sel=setup(a.protocol);p['_protocol_sha']=sha(a.protocol);a.output.mkdir(parents=True,exist_ok=False)
    try:
        if a.stage=='evaluate':evaluate(p,old,source,raw,rows,sel,a.output,a.prepared)
        else:globals()[a.stage](p,old,source,raw,rows,sel,a.output)
    except Exception as e:
        save(a.output/'failure.json',dict(status='ENGINEERING_FAILURE',error=repr(e),model_forwards=0,gpu_used=False));raise


if __name__=='__main__':main()
