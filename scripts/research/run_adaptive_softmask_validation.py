"""Bounded fresh-source adaptive versus fixed soft-mask validation.

Fresh stage directories and a normal-only seal separate GPU cache rebuilding,
normal fitting/calibration, and query evaluation. Historical sources are read-only.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
for _k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[_k]='2'
import numpy as np

ARMS=['region2_16','soft08_16','soft08_32','soft05_32','raw32','mask32','shifted_region2_16','frozen_region_16']
PIXEL=['pixel_ap','pixel_auroc','aupro_005','aupro_030']
AP_ARMS=['region2_16','soft08_16','frozen_region_16']
PREP_FILES={'scales.json','fit_loo.json','thresholds.json','cal_loo.json','normal_profiles.json'}


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(p,x):
    with Path(p).open('x') as f:json.dump(x,f,indent=2,sort_keys=True,allow_nan=False)
def module(p,name):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def check_time(start,seconds):assert time.monotonic()-start<seconds,'WALL_BUDGET'
def outputs(out):return {p.name:sha(p) for p in out.iterdir() if p.is_file()}


def setup(path):
    p=read(path);assert p['status']=='FROZEN' and sha(__file__)==p['runner_sha256']
    assert p['arms']==ARMS and p['seeds']==[17,29,43] and p['alpha']==.001
    cp=Path(path).parent/'cohort.json';assert sha(cp)==p['cohort_sha256'];c=read(cp)
    assert len(c['samples'])==80 and c['role_counts']=={'fit':16,'cal':16,'query':48}
    assert len(c['historical_exclusions'])==146 and len(c['reference_identities'])==11
    assert len({r['image'] for r in c['samples']})==80
    for f,h in p['bound_files'].items():assert sha(f)==h,f
    for rec in p['helper_sources'].values():assert sha(rec['path'])==rec['sha256'],rec['path']
    assert sha(p['old_cache_manifest'])==p['bound_files'][p['old_cache_manifest']]
    old={r['image']:r for r in read(p['old_cache_manifest']) if r['class_name']=='capsules'}
    sentinel=[sorted(r['image'] for r in old.values() if r['role']==role)[0] for role in ['fit','cal']]
    assert p['sentinel_ids']==sentinel
    assert sha(p['prior_scales'])==p['bound_files'][p['prior_scales']]
    assert sha(p['old_image_thresholds'])==p['bound_files'][p['old_image_thresholds']]
    p['_protocol_sha256']=sha(path)
    return p,c,old


def cpu_helpers(p):
    # Old frozen CPU modules disable CUDA on import; never load them in rebuild.
    mods={name:module(rec['path'],'bound_'+name) for name,rec in p['helper_sources'].items()}
    if not hasattr(np,'trapz'):
        from scipy.integrate import trapezoid
        np.trapz=trapezoid
    import torch
    torch.set_num_threads(2)
    assert not torch.cuda.is_initialized()
    return mods


def preflight(env,out):
    from PIL import Image
    p,c,old=env;start=time.monotonic();root=Path(p['raw_root'])
    records={r['image']:r for r in c['historical_exclusions']+c['samples']}
    actual=[]
    for image,r in sorted(records.items()):
        f=root/image;a=r['image_audit'];assert f.stat().st_size==a['bytes'] and sha(f)==a['sha256'],image
        with Image.open(f) as im:
            rgb=np.asarray(im.convert('RGB'));assert list(im.size)==a['size_wh']
        digest=hashlib.sha256(str(rgb.shape).encode()+rgb.tobytes()).hexdigest()
        actual.append(dict(image=image,file_sha256=a['sha256'],canonical_rgb_sha256=digest,native_wh=a['size_wh']))
        check_time(start,p['resources'].get('preflight_seconds',300))
    lookup={r['image']:r for r in actual};oldids={r['image'] for r in c['historical_exclusions']}
    blocked={lookup[i]['canonical_rgb_sha256'] for i in oldids};new=[lookup[r['image']]['canonical_rgb_sha256'] for r in c['samples']]
    assert len(set(new))==80 and not set(new)&blocked
    gt=[]
    for r in c['samples']:
        if r['mask']:
            f=root/r['mask'];a=r['mask_file_metadata'];assert f.stat().st_size==a['bytes'] and sha(f)==a['sha256']
            gt.append(dict(path=r['mask'],sha256=a['sha256'],bytes=a['bytes']))
    sentinels=[]
    for image in p['sentinel_ids']:
        r=old[image];f=Path(p['old_cache'])/r['file'];assert sha(f)==r['sha256']
        with np.load(f) as z:
            assert z['views'].shape[:2]==(3,4) and z['views'].shape[2:]==z['keep'].shape==tuple(z['grid_hw'])
            assert np.isfinite(z['views']).all() and z['views'].min()>=0
            sentinels.append(dict(image=image,file=r['file'],sha256=r['sha256'],original_hw=z['original_hw'].tolist(),grid_hw=z['grid_hw'].tolist()))
    save(out/'identities.json',actual)
    save(out/'receipt.json',dict(status='PREFLIGHT_PASS',protocol_sha256=p['_protocol_sha256'],cohort_sha256=p['cohort_sha256'],runner_sha256=sha(__file__),verified_rgb=len(actual),new_sources=80,references=11,canonical_convention='SHA256(str(np.asarray(PIL RGB).shape).encode()+RGB.tobytes())',canonical_identity_disjoint=True,gt_hashed_not_decoded=gt,sentinels=sentinels,gt_decodes=0,model_forwards=0,elapsed_seconds=time.monotonic()-start,output_sha256=outputs(out)))


def rebuild(env,out):
    p,c,old=env;start=time.monotonic();root=Path(p['source_root']);raw=Path(p['raw_root'])
    receipt=read(p['preflight_receipt']);assert receipt['status']=='PREFLIGHT_PASS' and receipt['protocol_sha256']==p['_protocol_sha256']
    assert receipt['cohort_sha256']==p['cohort_sha256'] and receipt['runner_sha256']==sha(__file__)
    sys.path.insert(0,str(root/'scripts/p1'))
    from run_rotref_minimal import load_frozen_model,nearest_gpu,verify_transferred_pins
    from trace_core import normalize_features,nearest
    import cv2,torch,faiss
    verify_transferred_pins();assert torch.cuda.is_available();os.environ['XFORMERS_DISABLED']='1'
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_num_threads(2);faiss.omp_set_num_threads(2)
    torch.cuda.reset_peak_memory_stats();model=load_frozen_model('cuda:0',read(root/'research/p1/configs/rotation_diagnostic.json'))
    from src.utils import rotate_image
    count=0;manifest=[];parity=[];sentinel_parity=[];refs={}
    def feature(t,reason):
        nonlocal count
        assert count<p['resources']['forward_cap'];check_time(start,p['resources']['gpu_seconds'])
        count+=1
        with (out/'forward_ledger.jsonl').open('a') as f:
            f.write(json.dumps(dict(forward=count,reason=reason,event='RESERVED_BEFORE_ENCODER'))+'\n');f.flush();os.fsync(f.fileno())
        x=model.extract_features(t)
        assert np.isfinite(x).all() and torch.cuda.max_memory_allocated()<=p['resources']['gpu_bytes']
        check_time(start,p['resources']['gpu_seconds']);return x
    def rgb(image):
        x=cv2.imread(str(raw/image));assert x is not None;return cv2.cvtColor(x,cv2.COLOR_BGR2RGB)
    try:
        for r in c['reference_identities']:
            assert sha(raw/r['image'])==r['image_audit']['sha256'];im=rgb(r['image'])
            for angle in range(0,360,45):
                t,_=model.prepare_image(rotate_image(im,angle) if angle else im)
                refs[r['image'],angle]=feature(t,f'reference|{r["image"]}|{angle}')
        banks={}
        for seed in p['seeds']:
            b=normalize_features(np.concatenate([refs[im,a] for im in c['references_by_seed'][str(seed)] for a in range(0,360,45)]))
            bt=torch.from_numpy(b).cuda();banks[seed]=(b,bt,(bt*bt).sum(1))
        sources=c['samples']+[dict(image=i,token=old[i]['token'],role='sentinel') for i in p['sentinel_ids']]
        for ri,row in enumerate(sources):
            expected=old[row['image']]['rgb_sha256'] if row['role']=='sentinel' else row['image_audit']['sha256']
            assert sha(raw/row['image'])==expected,row['image']
            im=rgb(row['image']);t,grid=model.prepare_image(im)
            if row['role']!='sentinel':assert list(im.shape[1::-1])==row['image_audit']['size_wh']
            fs=[feature(torch.rot90(t,k,(1,2)).contiguous(),f'{row["role"]}|{row["image"]}|{k}') for k in range(4)]
            np.random.seed(0);keep=np.asarray(model.compute_background_mask(fs[0],grid,threshold=10,masking_type=True),bool).reshape(grid);assert keep.sum()>=64
            xs=[normalize_features(x) for x in fs];views=[]
            for seed,(b,bt,bn) in banks.items():
                vv=[]
                for k,x in enumerate(xs):
                    qt=torch.from_numpy(x).cuda();dist,ix=nearest_gpu(bt,bn,qt,(qt*qt).sum(1,keepdim=True),torch)
                    if ri==0:
                        rd,rx=nearest(b,x);err=float(np.max(np.abs(rd-dist)));assert err<=2e-5
                        parity.append(dict(seed=seed,view=k,max_error=err,index_disagreements=int((rx!=ix).sum())))
                    shape=grid if k%2==0 else grid[::-1];vv.append(np.ascontiguousarray(np.rot90(dist.reshape(shape),-k)))
                views.append(vv)
            views=np.asarray(views)
            if row['role']=='sentinel':
                previous=old[row['image']]
                assert sha(Path(p['old_cache'])/previous['file'])==previous['sha256']
                with np.load(Path(p['old_cache'])/previous['file']) as z:
                    assert np.array_equal(keep,z['keep']) and np.array_equal(grid,z['grid_hw']) and np.array_equal(im.shape[:2],z['original_hw'])
                    err=float(np.max(np.abs(views.astype(np.float64)-z['views'].astype(np.float64))));assert err<=2e-5
                sentinel_parity.append(dict(image=row['image'],max_view_error=err,keep_and_geometry_equal=True))
            else:
                f=out/(row['token']+'.npz');np.savez_compressed(f,views=views,features=xs[0],keep=keep,original_hw=np.asarray(im.shape[:2]),grid_hw=np.asarray(grid))
                manifest.append(dict(image=row['image'],class_name='capsules',role=row['role'],label=row['label'],token=row['token'],file=f.name,sha256=sha(f),rgb_sha256=row['image_audit']['sha256']))
            print('REBUILT',ri+1,'forwards',count,'seconds',round(time.monotonic()-start,2),flush=True)
        assert count==416 and len(manifest)==80 and len(parity)==12 and len(sentinel_parity)==2
        save(out/'manifest.json',manifest)
        check_time(start,p['resources']['gpu_seconds'])
        save(out/'receipt.json',dict(status='CACHE_REBUILT',protocol_sha256=p['_protocol_sha256'],cohort_sha256=p['cohort_sha256'],runner_sha256=sha(__file__),preflight_receipt_sha256=sha(p['preflight_receipt']),manifest_sha256=sha(out/'manifest.json'),model_forwards=count,gt_decodes=0,peak_gpu_bytes=torch.cuda.max_memory_allocated(),elapsed_seconds=time.monotonic()-start,nearest_parity=parity,sentinel_parity=sentinel_parity))
    finally:
        if 'banks' in locals():del banks
        del refs,model
        torch.cuda.empty_cache()


def verify_cache(p,c,cache,render):
    receipt=read(cache/'receipt.json');assert receipt['status']=='CACHE_REBUILT' and receipt['model_forwards']==416 and receipt['gt_decodes']==0
    assert receipt['protocol_sha256']==p['_protocol_sha256'] and receipt['cohort_sha256']==p['cohort_sha256'] and receipt['runner_sha256']==sha(__file__)
    assert receipt['preflight_receipt_sha256']==sha(p['preflight_receipt'])
    assert sha(cache/'manifest.json')==receipt['manifest_sha256']
    rows=read(cache/'manifest.json');by={r['image']:r for r in rows};assert len(rows)==len(by)==80
    assert set(by)=={r['image'] for r in c['samples']}
    for r in c['samples']:
        q=by[r['image']];assert q['role']==r['role'] and q['rgb_sha256']==r['image_audit']['sha256']
        with np.load(cache/q['file']) as z:assert list(z['original_hw'][::-1])==r['image_audit']['size_wh']
    render.verify_arrays(cache,rows)
    return [by[r['image']] for r in c['samples']]


def transform(b,arm,scales):
    if arm=='mask32':m=b['masked']
    elif arm=='raw32':m=b['raw']
    elif arm.startswith('soft'):
        factor=.8 if arm.startswith('soft08') else .5
        m=(b['raw'].astype(np.float64)*np.where(b['zone'],1.,factor)).astype(np.float32)
    else:
        zone=b['shifted'] if arm=='shifted_region2_16' else b['zone']
        m=(b['raw'].astype(np.float64)*np.asarray(scales[arm]['factors'])[zone.astype(np.int8)]).astype(np.float32)
    assert m.dtype==np.float32 and np.isfinite(m).all() and m.min()>=0
    return m


def prepare(env,out,cache):
    p,c,_=env;start=time.monotonic();mods=cpu_helpers(p);reg=mods['regional'];legacy=mods['calibration'];render=mods['postprocess']
    rows=verify_cache(p,c,cache,render);fit=sorted([r for r in rows if r['role']=='fit'],key=lambda r:r['image']);cal=sorted([r for r in rows if r['role']=='cal'],key=lambda r:r['image'])
    prior={r['seed']:r for r in read(p['prior_scales']) if r['arm']=='region2_16'};assert set(prior)==set(p['seeds'])
    scales=[];fitloo=[];thresholds=[];calloo=[];profiles=[]
    for si,seed in enumerate(p['seeds']):
        fb=reg.base_maps(fit,cache,render,si);cb=reg.base_maps(cal,cache,render,si);sc={}
        for arm in ['region2_16','shifted_region2_16']:
            rec=reg.fit_scale(fb,[r['image'] for r in fit],arm.startswith('shifted'));sc[arm]=rec;scales.append(dict(seed=seed,arm=arm,**rec))
        sc['frozen_region_16']={k:v for k,v in prior[seed].items() if k not in ['seed','arm']}
        scales.append(dict(seed=seed,arm='frozen_region_16',prior_scales_sha256=sha(p['prior_scales']),**sc['frozen_region_16']))
        arrays={z:[np.sort(b['raw'][b['zone']==z]) for b in fb] for z in [0,1]};glob=[np.sort(b['raw'].ravel()) for b in fb]
        for i,r in enumerate(fit):
            red=reg.scale_from_sorted({z:[a for j,a in enumerate(arrays[z]) if j!=i] for z in [0,1]},[a for j,a in enumerate(glob) if j!=i],[x['image'] for j,x in enumerate(fit) if j!=i]);fitloo.append(dict(seed=seed,removed=r['image'],**red))
        for arm in ARMS:
            rr=cal+fit if arm.endswith('32') else cal;bb=cb+fb if arm.endswith('32') else cb
            mm=[transform(b,arm,sc) for b in bb];sorts=[np.sort(m.ravel()) for m in mm]
            sol=legacy.minimum_threshold(sorts,p['alpha']);thresholds.append(dict(seed=seed,arm=arm,cal_ids=[r['image'] for r in rr],fp_max=max(sol['fp_per_image']),**sol))
            for r,m in zip(rr,mm):profiles.append(dict(seed=seed,arm=arm,image=r['image'],fp_area=float((m>sol['threshold']).mean())))
            if arm in ['region2_16','soft08_16','soft08_32']:
                for i,r in enumerate(rr):
                    sol=legacy.minimum_threshold([a for j,a in enumerate(sorts) if j!=i],p['alpha']);calloo.append(dict(seed=seed,arm=arm,removed=r['image'],heldout_fp=legacy.fp([sorts[i]],sol['threshold'])[0],**sol))
            print('PREPARED',seed,arm,round(time.monotonic()-start,2),flush=True);check_time(start,p['resources']['prepare_seconds'])
    assert len(scales)==9 and len(fitloo)==48 and len(thresholds)==24 and len(calloo)==192 and len(profiles)==576
    for name,x in [('scales.json',scales),('fit_loo.json',fitloo),('thresholds.json',thresholds),('cal_loo.json',calloo),('normal_profiles.json',profiles)]:save(out/name,x)
    check_time(start,p['resources']['prepare_seconds']);assert time.monotonic()-start+read(cache/'receipt.json')['elapsed_seconds']<p['resources']['production_seconds']
    save(out/'seal.json',dict(status='NORMAL_ONLY_FIT_AND_CAL_SEALED',protocol_sha256=p['_protocol_sha256'],runner_sha256=sha(__file__),cohort_sha256=p['cohort_sha256'],cache_manifest_sha256=sha(cache/'manifest.json'),fit_ids=[r['image'] for r in fit],cal_ids=[r['image'] for r in cal],fallback_scales=[dict(seed=r['seed'],arm=r['arm']) for r in scales if r['fallback']],gt_decodes=0,query_maps_rendered=0,model_forwards=0,elapsed_seconds=time.monotonic()-start,output_sha256=outputs(out)))


def hist_ap(pos,neg):
    tp=np.cumsum(pos[...,::-1],axis=-1,dtype=np.float64);fp=np.cumsum(neg[...,::-1],axis=-1,dtype=np.float64)
    return np.sum(pos[...,::-1]/np.maximum(pos.sum(-1,keepdims=True),1)*np.divide(tp,tp+fp,out=np.zeros_like(tp),where=tp+fp>0),axis=-1)


def source_hist(m,g,lo,hi,bins):
    scale=(bins-1)/(hi-lo) if hi>lo else 0
    ix=np.clip(((m.astype(np.float64)-lo)*scale).astype(np.int64),0,bins-1)
    return np.bincount(ix[g],minlength=bins),np.bincount(ix[~g],minlength=bins)


def ap_bootstrap(out,p,query,start):
    ids=[r['image'] for r in query];normal=np.array([i for i,r in enumerate(query) if not r['label']]);anomaly=np.array([i for i,r in enumerate(query) if r['label']]);assert len(normal)==len(anomaly)==24
    rng=np.random.default_rng(p['bootstrap_seed']);draws=np.concatenate([rng.choice(normal,(p['bootstrap_draws'],24)),rng.choice(anomaly,(p['bootstrap_draws'],24))],axis=1)
    counts=np.stack([np.bincount(d,minlength=48) for d in draws]).astype(np.float64)
    values={};fine={};points={};coarse_points={};loo={}
    for arm in AP_ARMS:
        vals=[];high=[];pt=[];coarse=[];leave=[]
        for seed in p['seeds']:
            answers={}
            for bins,n in [(8192,p['bootstrap_draws']),(131072,64)]:
                with np.load(out/f'source_hist_{seed}_{arm}_{bins}.npz') as z:pos=z['positive'];neg=z['negative']
                ans=[]
                for begin in range(0,n,32):
                    w=counts[begin:min(n,begin+32)];ans.extend(hist_ap(w@pos,w@neg).tolist())
                    check_time(start,p['resources']['evaluate_seconds'])
                answers[bins]=np.asarray(ans)
                if bins==8192:coarse.append(float(hist_ap(pos.sum(0),neg.sum(0))))
                if bins==131072:
                    ps=pos.sum(0);ns=neg.sum(0);pt.append(float(hist_ap(ps,ns)));leave.append(np.array([float(hist_ap(ps-pos[i],ns-neg[i])) for i in range(48)]))
            vals.append(answers[8192]);high.append(answers[131072])
        values[arm]=np.mean(vals,0);fine[arm]=np.mean(high,0);points[arm]=float(np.mean(pt));coarse_points[arm]=float(np.mean(coarse));loo[arm]=np.mean(leave,0)
    records=[]
    for control in ['soft08_16','frozen_region_16']:
        delta=values['region2_16']-values[control];dhi=fine['region2_16']-fine[control];err=np.abs(delta[:64]-dhi)
        pd=points['region2_16']-points[control];cd=coarse_points['region2_16']-coarse_points[control];sensitivity=max(abs(pd-cd),float(err.max()))
        records.append(dict(candidate='region2_16',control=control,point_difference_131072=pd,point_difference_8192=cd,fullsample_numeric_difference=abs(pd-cd),conditional_interval_8192=np.quantile(delta,[.025,.975]).tolist(),bootstrap_mean=float(delta.mean()),draws=p['bootstrap_draws'],high_resolution_draws=64,matched_draw_numeric_errors=err.tolist(),max_matched_draw_numeric_error=float(err.max()),mean_matched_draw_numeric_error=float(err.mean()),empirical_numeric_sensitivity=sensitivity,numeric_uncertain=bool(sensitivity>.001),source_leave_one_out=[dict(image=im,anomaly=bool(query[i]['label']),delta=float(x)) for i,(im,x) in enumerate(zip(ids,loo['region2_16']-loo[control]))],scope='Source-stratified24N/24A draws shared across all3 reference seeds; conditional on fixed fit/cal/reference. Historical development sources; no independent-test CI.'))
    save(out/'ap_bootstrap.json',records);np.savez_compressed(out/'ap_bootstrap_draws.npz',indices=draws,source_ids=np.asarray(ids),**{'ap_'+a:values[a] for a in AP_ARMS},**{'ap_high_'+a:fine[a] for a in AP_ARMS})
    return records


def summarize(obs,components,metrics):
    result=[]
    for arm in ARMS:
        for mode in ['native','oracle_00025','oracle_001']:
            oo=[r for r in obs if r['arm']==arm and r['mode']==mode];cc=[r for r in components if r['arm']==arm and r['mode']==mode];ss=[r for r in cc if r['small']]
            normal=[r['fp_area'] for r in oo if not r['anomaly']];anomaly=[r['gt_pixel_recall'] for r in oo if r['anomaly']];mm=[r for r in metrics if r['arm']==arm]
            assert len(oo)==144
            result.append(dict(arm=arm,mode=mode,normal_fp_mean=float(np.mean(normal)),normal_fp_max=max(normal),gt_pixel_recall=float(np.mean(anomaly)),all_region_coverage=float(np.mean([r['coverage'] for r in cc])),small_hits=sum(r['hit'] for r in ss),small_joint_hits=sum(r['joint'] for r in ss),small_events=len(ss),**{k:float(np.mean([r[k] for r in mm])) for k in PIXEL}))
    return result


def paired(obs,components,p):
    result=[];rng=np.random.default_rng(p['bootstrap_seed']);ndraw=rng.integers(24,size=(p['bootstrap_draws'],24));adraw=rng.integers(24,size=(p['bootstrap_draws'],24))
    for control in [a for a in ARMS if a!='region2_16']:
        for mode in ['native','oracle_00025','oracle_001']:
            l={(r['image'],r['seed']):r for r in obs if r['arm']=='region2_16' and r['mode']==mode};r={(r['image'],r['seed']):r for r in obs if r['arm']==control and r['mode']==mode};assert l.keys()==r.keys()
            source=[]
            for im in sorted({k[0] for k in l}):
                y=l[im,p['seeds'][0]]['anomaly'];key='gt_pixel_recall' if y else 'fp_area'
                source.append(dict(image=im,anomaly=y,delta=float(np.mean([l[im,s][key]-r[im,s][key] for s in p['seeds']]))))
            record=dict(candidate='region2_16',control=control,mode=mode,source_deltas=source)
            for y,key in [(False,'normal_fp'),(True,'gt_pixel_recall')]:
                vv=[x for x in source if x['anomaly']==y];v=np.array([x['delta'] for x in vv]);record[key+'_difference']=float(v.mean());record[key+'_leave_one_source_out']=[dict(image=x['image'],delta=float(np.delete(v,i).mean())) for i,x in enumerate(vv)]
                if mode=='native':record[key+'_conditional_interval']=np.quantile(v[adraw if y else ndraw].mean(1),[.025,.975]).tolist()
            lc={(x['image'],x['seed'],x['component']):x for x in components if x['arm']=='region2_16' and x['mode']==mode and x['small']};rc={(x['image'],x['seed'],x['component']):x for x in components if x['arm']==control and x['mode']==mode and x['small']};assert lc.keys()==rc.keys()
            record['small_gained']=[list(k) for k in sorted(lc) if lc[k]['hit'] and not rc[k]['hit']];record['small_lost']=[list(k) for k in sorted(lc) if rc[k]['hit'] and not lc[k]['hit']]
            if mode=='native':
                images=sorted(x['image'] for x in source if x['anomaly']);num=np.array([sum(int(lc[k]['hit'])-int(rc[k]['hit']) for k in lc if k[0]==im)/3 for im in images]);den=np.array([sum(k[0]==im for k in lc)/3 for im in images])
                dd=den[adraw].sum(1);nn=num[adraw].sum(1);valid=dd>0
                record['small_hit_rate_difference']=float(num.sum()/den.sum()) if den.sum() else None
                record['small_hit_conditional_interval']=np.quantile(nn[valid]/dd[valid],[.025,.975]).tolist() if valid.any() else None
                record['small_hit_bootstrap_nonempty_draws']=int(valid.sum());record['interval_scope']='Conditional on fixed fit/cal/reference; entire source seeds/components resampled together.'
            else:record['interval_scope']='QUERY_NORMAL_ORACLE_NO_EXTERNAL_GENERALIZATION_CI'
            result.append(record)
    return result


def evaluate(env,out,cache,prepared_dir):
    import cv2
    from scipy.ndimage import label,find_objects
    p,c,_=env;start=time.monotonic();mods=cpu_helpers(p);reg=mods['regional'];legacy=mods['calibration'];render=mods['postprocess'];kernel=mods['metrics'];exact=mods['fusion'].exact_metrics
    rows=verify_cache(p,c,cache,render);seal=read(prepared_dir/'seal.json')
    assert seal['status']=='NORMAL_ONLY_FIT_AND_CAL_SEALED' and seal['gt_decodes']==seal['query_maps_rendered']==0
    assert seal['protocol_sha256']==p['_protocol_sha256'] and seal['runner_sha256']==sha(__file__) and seal['cohort_sha256']==p['cohort_sha256'] and seal['cache_manifest_sha256']==sha(cache/'manifest.json')
    assert set(seal['output_sha256'])==PREP_FILES
    for f,h in seal['output_sha256'].items():assert sha(prepared_dir/f)==h
    fitids=sorted(r['image'] for r in rows if r['role']=='fit');calids=sorted(r['image'] for r in rows if r['role']=='cal');assert seal['fit_ids']==fitids and seal['cal_ids']==calids
    sr=read(prepared_dir/'scales.json');tr=read(prepared_dir/'thresholds.json');scales={(r['seed'],r['arm']):r for r in sr};thresholds={(r['seed'],r['arm']):r for r in tr}
    assert len(sr)==len(scales)==9 and set(scales)=={(s,a) for s in p['seeds'] for a in ['region2_16','shifted_region2_16','frozen_region_16']}
    assert len(tr)==len(thresholds)==24 and set(thresholds)=={(s,a) for s in p['seeds'] for a in ARMS}
    for f,n,keys in [('fit_loo.json',48,['seed','removed']),('cal_loo.json',192,['seed','arm','removed']),('normal_profiles.json',576,['seed','arm','image'])]:
        rr=read(prepared_dir/f);assert len(rr)==len({tuple(r[k] for k in keys) for r in rr})==n
    for (seed,arm),r in thresholds.items():assert r['cal_ids']==(calids+fitids if arm.endswith('32') else calids)
    query=[r for r in rows if r['role']=='query'];source={r['image']:r for r in c['samples']};assert sum(r['label'] for r in query)==24
    exactids=p.get('exact_subset_ids',sum([sorted(r['image'] for r in query if bool(r['label'])==y)[:2] for y in [False,True]],[]));assert len(exactids)==4
    subidx=[i for i,r in enumerate(query) if r['image'] in exactids];assert len(subidx)==4
    gate_rows=[r for r in read(p['old_image_thresholds']) if r['class_name']=='capsules' and r['arm']=='mask_s4'];gates={r['seed']:r['image'] for r in gate_rows};assert set(gates)==set(p['seeds'])
    gt=[];regions=[];identity=[];labels=[]
    for row in query:
        s=source[row['image']];shape=tuple(s['image_audit']['size_wh'][::-1]);labels.append(bool(s['label']))
        if s['mask']:
            f=Path(p['raw_root'])/s['mask'];assert sha(f)==s['mask_file_metadata']['sha256'];g=cv2.imread(str(f),0);assert g is not None;g=g>0
        else:g=np.zeros(shape,bool)
        assert g.shape==shape and bool(g.any())==bool(s['label']);gt.append(g);cc,n=label(g,np.ones((3,3)));areas=np.bincount(cc.ravel());boxes=find_objects(cc);rr=[]
        for k in range(1,n+1):
            box=boxes[k-1];rec=dict(image=row['image'],component=k,area=int(areas[k]),small=bool(areas[k]*(448/min(shape))**2<=196),bbox_yx=[box[0].start,box[1].start,box[0].stop,box[1].stop]);identity.append(rec);rr.append((rec,box,cc[box]==k))
        regions.append(rr)
    obs=[];components=[];oracle=[];metrics=[];numeric=[];soft_parity=[]
    for si,seed in enumerate(p['seeds']):
        base=reg.base_maps(query,cache,render,si);sc={a:scales[seed,a] for a in ['region2_16','shifted_region2_16','frozen_region_16']};gate={}
        for row in query:
            with np.load(cache/row['file']) as z:score=render.image_score(render.grid_from(z,si,True))
            gate[row['image']]=dict(score=score,threshold=gates[seed],decision=bool(score>gates[seed]))
        saved_soft=None
        for arm in ARMS:
            maps=[transform(b,arm,sc) for b in base];lo=min(float(m.min()) for m in maps);hi=max(float(m.max()) for m in maps)
            h1=kernel.PixelHistogram(lo,hi,65536);h2=kernel.PixelHistogram(lo,hi,131072);sub=kernel.PixelHistogram(lo,hi,131072)
            sh={bins:[[],[]] for bins in [8192,131072]} if arm in AP_ARMS else {}
            for i,(m,g) in enumerate(zip(maps,gt)):
                h1.add(m,g);h2.add(m,g)
                if i in subidx:sub.add(m,g)
                for bins,(pos,neg) in sh.items():
                    a,b=source_hist(m,g,lo,hi,bins);pos.append(a);neg.append(b)
            a=h1.result();b=h2.result();ex=exact([maps[i] for i in subidx],[gt[i] for i in subidx]);result={k:b[k] for k in PIXEL}
            metrics.append(dict(seed=seed,arm=arm,**result));errs={k:dict(hist_delta=abs(a[k]-b[k]),subset_exact_delta=abs(sub.result()[k]-ex[k])) for k in PIXEL}
            numeric.append(dict(seed=seed,arm=arm,per_metric=errs,uncertain_metrics=[k for k in PIXEL if max(errs[k].values())>.001],exact_subset_ids=exactids))
            np.savez_compressed(out/f'hist_{seed}_{arm}.npz',positive=h2.positive,negative=h2.negative,region_mass=h2.region_mass,regions=h2.regions,lo=lo,hi=hi)
            for bins,(pos,neg) in sh.items():
                pos=np.asarray(pos);neg=np.asarray(neg)
                if bins==131072:
                    assert np.array_equal(pos.sum(0),h2.positive) and np.array_equal(neg.sum(0),h2.negative)
                    assert abs(float(hist_ap(pos.sum(0),neg.sum(0)))-result['pixel_ap'])<=1e-12
                np.savez_compressed(out/f'source_hist_{seed}_{arm}_{bins}.npz',positive=pos,negative=neg,lo=lo,hi=hi,source_ids=np.asarray([r['image'] for r in query]))
            if arm=='soft08_16':saved_soft=([hashlib.sha256(m.tobytes()).hexdigest() for m in maps],result)
            if arm=='soft08_32':
                assert saved_soft[0]==[hashlib.sha256(m.tobytes()).hexdigest() for m in maps] and saved_soft[1]==result
                soft_parity.append(dict(seed=seed,identical_maps=48,rank_metrics_exact_equal=True))
            sorts=[np.sort(m.ravel()) for m,y in zip(maps,labels) if not y];settings=[('native',thresholds[seed,arm]['threshold'])]
            for mode,alpha in p['oracle_alphas'].items():
                cert=legacy.minimum_threshold(sorts,alpha);oracle.append(dict(seed=seed,arm=arm,mode=mode,fp_max=max(cert['fp_per_image']),role='QUERY_NORMAL_ORACLE_NOT_DEPLOYABLE',**cert));settings.append((mode,cert['threshold']))
            for mode,tau in settings:
                for row,m,y,g,rr,bas in zip(query,maps,labels,gt,regions,base):
                    pred=m>tau;hits=0
                    for rec,box,region in rr:
                        coverage=float(pred[box][region].mean());hit=coverage>=.1;hits+=int(hit and rec['small'])
                        components.append(dict(**rec,seed=seed,arm=arm,mode=mode,coverage=coverage,hit=bool(hit),joint=bool(hit and gate[row['image']]['decision']),retained_fraction=float(bas['zone'][box][region].mean())))
                    zs=[]
                    for z in [0,1]:
                        zz=bas['zone']==z;gg=g&zz;zs.append(dict(zone=z,pixels=int(zz.sum()),gt_pixels=int(gg.sum()),predicted_pixels=int((pred&zz).sum()),gt_recalled_pixels=int((pred&gg).sum())))
                    obs.append(dict(image=row['image'],seed=seed,arm=arm,mode=mode,threshold=tau,anomaly=y,fp_area=None if y else float(pred.mean()),gt_pixel_recall=float(pred[g].mean()) if y else None,small_hits=hits,fixed_image_gate=gate[row['image']]['decision'],fixed_image_score=gate[row['image']]['score'],fixed_image_threshold=gate[row['image']]['threshold'],zone_stats=zs))
            print('EVALUATED',seed,arm,round(time.monotonic()-start,2),flush=True);check_time(start,p['resources']['evaluate_seconds'])
    for name,x in [('component_identity.json',identity),('observations.json',obs),('components.json',components),('oracle_thresholds.json',oracle),('metrics.json',metrics),('numeric.json',numeric),('soft08_parity.json',soft_parity),('summary.json',summarize(obs,components,metrics)),('paired.json',paired(obs,components,p))]:save(out/name,x)
    assert len(metrics)==24 and len(oracle)==48 and len(obs)==3456 and len(soft_parity)==3
    ap_bootstrap(out,p,query,start);check_time(start,p['resources']['evaluate_seconds']);total=read(cache/'receipt.json')['elapsed_seconds']+seal['elapsed_seconds']+time.monotonic()-start;assert total<p['resources']['production_seconds']
    save(out/'receipt.json',dict(status='COMPLETE_SERIES_NEW_HISTORICALLY_EXPOSED_DEVELOPMENT',protocol_sha256=p['_protocol_sha256'],cohort_sha256=p['cohort_sha256'],runner_sha256=sha(__file__),prepare_seal_sha256=sha(prepared_dir/'seal.json'),mechanism_status='MECHANISM_UNTESTED_FALLBACK' if any(r['arm']=='region2_16' for r in seal['fallback_scales']) else 'REAL_REGION_ESTIMATE_AVAILABLE',gt_decodes=24,model_forwards=0,gpu_used=False,elapsed_seconds=time.monotonic()-start,production_seconds=total,output_sha256=outputs(out)))


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('stage',choices=['preflight','rebuild','prepare','evaluate']);ap.add_argument('--protocol',required=True,type=Path);ap.add_argument('--output',required=True,type=Path);ap.add_argument('--cache',type=Path);ap.add_argument('--prepared',type=Path);a=ap.parse_args()
    if a.stage!='rebuild':os.environ['CUDA_VISIBLE_DEVICES']=''
    env=setup(a.protocol);a.output.mkdir(parents=True,exist_ok=False)
    try:
        if a.stage=='preflight':preflight(env,a.output)
        elif a.stage=='rebuild':rebuild(env,a.output)
        elif a.stage=='prepare':assert a.cache is not None;prepare(env,a.output,a.cache)
        else:assert a.cache is not None and a.prepared is not None;evaluate(env,a.output,a.cache,a.prepared)
    except Exception as e:save(a.output/'failure.json',dict(status='ENGINEERING_FAILURE',stage=a.stage,error=repr(e)));raise
if __name__=='__main__':main()
