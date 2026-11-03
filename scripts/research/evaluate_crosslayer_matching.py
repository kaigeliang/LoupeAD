"""Frozen native-resolution evaluation of the bounded cross-layer matching study.

No encoder is imported or called. Normal-only fitting/calibration must be sealed
before any query mask is decoded. Source resampling binds reference seeds.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import time
from pathlib import Path

for _k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[_k] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np

ARMS = ['deep_hard','deep_soft05','deep_soft08','mid_hard','independent_mean',
        'concat','deep_to_mid','mid_to_deep','shuffled']
AP_ARMS = ['deep_to_mid','independent_mean','concat']
PIXEL = ['pixel_ap','pixel_auroc','aupro_005','aupro_030']
MODES = ['native','oracle_00025','oracle_001']


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return json.loads(Path(path).read_text())
def save(path, obj):
    with Path(path).open('x') as f: json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False)
def module(path, name):
    s=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
def check_time(start,p):
    assert time.monotonic()-start < p['resources']['evaluate_seconds'], 'EVALUATION_TIME_BUDGET'
def output_hashes(out): return {f.name:sha(f) for f in out.iterdir() if f.is_file()}


def hist_ap(pos,neg):
    tp=np.cumsum(pos[...,::-1],axis=-1,dtype=np.float64)
    fp=np.cumsum(neg[...,::-1],axis=-1,dtype=np.float64)
    return np.sum(pos[...,::-1]/np.maximum(pos.sum(-1,keepdims=True),1)*
                  np.divide(tp,tp+fp,out=np.zeros_like(tp),where=tp+fp>0),axis=-1)


def source_hist(m,g,lo,hi,bins):
    scale=(bins-1)/(hi-lo) if hi>lo else 0
    index=np.clip(((m.astype(np.float64)-lo)*scale).astype(np.int64),0,bins-1)
    return np.bincount(index[g],minlength=bins),np.bincount(index[~g],minlength=bins)


def ap_bootstrap(out,p,queries,start):
    """Equal class/seed macro AP with within-class stratified source draws."""
    rng=np.random.default_rng(p['bootstrap_seed']); draws={}; counts={}
    for cls in p['classes']:
        rows=queries[cls]
        normal=np.array([i for i,r in enumerate(rows) if not r['label']])
        anomaly=np.array([i for i,r in enumerate(rows) if r['label']])
        assert len(normal)==len(anomaly)==24
        d=np.concatenate([rng.choice(normal,(p['bootstrap_draws'],24)),
                          rng.choice(anomaly,(p['bootstrap_draws'],24))],axis=1)
        draws[cls]=d
        counts[cls]=np.stack([np.bincount(x,minlength=48) for x in d]).astype(np.float64)
    values={}; fine={}; points={}; coarse_points={}; loo={}; class_values={}
    for arm in AP_ARMS:
        aa=[]; hh=[]; pp=[]; cp=[]; leave={}; byclass={}
        for cls in p['classes']:
            vals=[]; high=[]; pt=[]; coarse=[]; ll=[]
            for seed in p['seeds']:
                answers={}
                for bins,n in [(8192,p['bootstrap_draws']),(131072,64)]:
                    with np.load(out/f'source_hist_{cls}_{seed}_{arm}_{bins}.npz') as z:
                        pos=z['positive'];neg=z['negative']
                        assert z['source_ids'].tolist()==[r['image'] for r in queries[cls]]
                    ans=[]
                    for begin in range(0,n,32):
                        w=counts[cls][begin:min(n,begin+32)]
                        ans.extend(hist_ap(w@pos,w@neg).tolist());check_time(start,p)
                    answers[bins]=np.asarray(ans)
                    if bins==8192: coarse.append(float(hist_ap(pos.sum(0),neg.sum(0))))
                    else:
                        ps=pos.sum(0);ns=neg.sum(0)
                        pt.append(float(hist_ap(ps,ns)))
                        ll.append(np.array([float(hist_ap(ps-pos[i],ns-neg[i])) for i in range(48)]))
                vals.append(answers[8192]);high.append(answers[131072])
            byclass[cls]=dict(draws=np.mean(vals,0),fine=np.mean(high,0),point=float(np.mean(pt)),
                              coarse=float(np.mean(coarse)),loo=np.mean(ll,0))
            aa.append(byclass[cls]['draws']);hh.append(byclass[cls]['fine'])
            pp.append(byclass[cls]['point']);cp.append(byclass[cls]['coarse'])
        values[arm]=np.mean(aa,0);fine[arm]=np.mean(hh,0)
        points[arm]=float(np.mean(pp));coarse_points[arm]=float(np.mean(cp))
        class_values[arm]=byclass
        for cls in p['classes']:
            others=sum(byclass[k]['point'] for k in p['classes'] if k!=cls)
            for i,r in enumerate(queries[cls]):
                leave[r['image']]=(byclass[cls]['loo'][i]+others)/len(p['classes'])
        loo[arm]=leave
    records=[]
    for control in AP_ARMS[1:]:
        delta=values['deep_to_mid']-values[control]
        dhi=fine['deep_to_mid']-fine[control];errs=np.abs(delta[:64]-dhi)
        point=points['deep_to_mid']-points[control]
        coarse=coarse_points['deep_to_mid']-coarse_points[control]
        sensitivity=max(abs(point-coarse),float(errs.max()))
        perclass=[]
        for cls in p['classes']:
            a=class_values['deep_to_mid'][cls];b=class_values[control][cls]
            perclass.append(dict(class_name=cls,point_difference_131072=a['point']-b['point'],
                                 conditional_interval_8192=np.quantile(a['draws']-b['draws'],[.025,.975]).tolist()))
        records.append(dict(candidate='deep_to_mid',control=control,
            point_difference_131072=point,point_difference_8192=coarse,
            fullsample_numeric_difference=abs(point-coarse),
            conditional_interval_8192=np.quantile(delta,[.025,.975]).tolist(),
            bootstrap_mean=float(delta.mean()),draws=p['bootstrap_draws'],high_resolution_draws=64,
            matched_draw_numeric_errors=errs.tolist(),empirical_numeric_sensitivity=sensitivity,
            numeric_uncertain=bool(sensitivity>.001),per_class=perclass,
            source_leave_one_out=[dict(image=r['image'],class_name=cls,anomaly=bool(r['label']),
                delta=float(loo['deep_to_mid'][r['image']]-loo[control][r['image']]))
                for cls in p['classes'] for r in queries[cls]],
            scope='Equal class/seed macro; 24N/24A source-stratified draws per class; shared seeds/arms; conditional on fixed fit/cal/reference. Development, unknown acquisition groups.'))
    save(out/'ap_bootstrap.json',records)
    np.savez_compressed(out/'ap_bootstrap_draws.npz',
        **{'indices_'+c:draws[c] for c in p['classes']},
        **{'source_ids_'+c:np.asarray([r['image'] for r in queries[c]]) for c in p['classes']},
        **{'ap_'+a:values[a] for a in AP_ARMS},**{'ap_high_'+a:fine[a] for a in AP_ARMS})
    return records


def summarize(obs,components,metrics,p):
    result=[]
    for cls in p['classes']+['macro']:
        for arm in ARMS:
            for mode in MODES:
                oo=[r for r in obs if r['arm']==arm and r['mode']==mode and (cls=='macro' or r['class_name']==cls)]
                cc=[r for r in components if r['arm']==arm and r['mode']==mode and (cls=='macro' or r['class_name']==cls)]
                ss=[r for r in cc if r['small']]
                mm=[r for r in metrics if r['arm']==arm and (cls=='macro' or r['class_name']==cls)]
                normal=[r['fp_area'] for r in oo if not r['anomaly']]
                anomaly=[r['gt_pixel_recall'] for r in oo if r['anomaly']]
                expected=144*(len(p['classes']) if cls=='macro' else 1);assert len(oo)==expected
                coverage=[]
                for c in p['classes'] if cls=='macro' else [cls]:
                    v=[r['coverage'] for r in cc if r['class_name']==c]
                    if v:coverage.append(float(np.mean(v)))
                result.append(dict(class_name=cls,arm=arm,mode=mode,
                    normal_fp_mean=float(np.mean(normal)),normal_fp_max=max(normal),
                    gt_pixel_recall=float(np.mean(anomaly)),
                    all_region_coverage=float(np.mean(coverage)) if coverage else None,
                    small_hits=sum(r['hit'] for r in ss),small_joint_hits=sum(r['joint'] for r in ss),
                    small_events=len(ss),small_count_scope='Pooled component x seed events; not independent samples.',
                    **{k:float(np.mean([r[k] for r in mm])) for k in PIXEL}))
    return result


def paired(obs,components,p):
    result=[];rng=np.random.default_rng(p['bootstrap_seed'])
    draws={(c,y):rng.integers(24,size=(p['bootstrap_draws'],24)) for c in p['classes'] for y in [False,True]}
    for control in [a for a in ARMS if a!='deep_to_mid']:
        for mode in MODES:
            left={(r['image'],r['seed']):r for r in obs if r['arm']=='deep_to_mid' and r['mode']==mode}
            right={(r['image'],r['seed']):r for r in obs if r['arm']==control and r['mode']==mode}
            assert left.keys()==right.keys();source=[]
            for image in sorted({k[0] for k in left}):
                ref=left[image,p['seeds'][0]];y=ref['anomaly']
                key='gt_pixel_recall' if y else 'fp_area'
                source.append(dict(image=image,class_name=ref['class_name'],anomaly=y,
                    delta=float(np.mean([left[image,s][key]-right[image,s][key] for s in p['seeds']]))))
            lc={(r['image'],r['seed'],r['component']):r for r in components if r['arm']=='deep_to_mid' and r['mode']==mode and r['small']}
            rc={(r['image'],r['seed'],r['component']):r for r in components if r['arm']==control and r['mode']==mode and r['small']}
            assert lc.keys()==rc.keys()
            for cls in p['classes']+['macro']:
                src=[r for r in source if cls=='macro' or r['class_name']==cls]
                rec=dict(class_name=cls,candidate='deep_to_mid',control=control,mode=mode,source_deltas=src)
                classes=p['classes'] if cls=='macro' else [cls]
                for y,key in [(False,'normal_fp'),(True,'gt_pixel_recall')]:
                    vv=[x for x in src if x['anomaly']==y];v=np.array([x['delta'] for x in vv])
                    rec[key+'_difference']=float(v.mean());bs=[]
                    for c in classes:
                        cv=np.array([x['delta'] for x in vv if x['class_name']==c]);assert len(cv)==24
                        bs.append(cv[draws[c,y]].mean(1))
                    if mode=='native':rec[key+'_conditional_interval']=np.quantile(np.mean(bs,0),[.025,.975]).tolist()
                keys=[k for k in sorted(lc) if cls=='macro' or lc[k]['class_name']==cls]
                rec['small_gained']=[list(k) for k in keys if lc[k]['hit'] and not rc[k]['hit']]
                rec['small_lost']=[list(k) for k in keys if rc[k]['hit'] and not lc[k]['hit']]
                rec['small_events']=len(keys)
                rec['small_hit_rate_difference']=(len(rec['small_gained'])-len(rec['small_lost']))/len(keys) if keys else None
                if mode=='native':
                    nums=[];dens=[]
                    for c in classes:
                        images=sorted(r['image'] for r in src if r['anomaly'] and r['class_name']==c)
                        nn=np.array([sum(int(lc[k]['hit'])-int(rc[k]['hit']) for k in keys if k[0]==im)/3 for im in images])
                        dd=np.array([sum(k[0]==im for k in keys)/3 for im in images])
                        nums.append(nn[draws[c,True]].sum(1));dens.append(dd[draws[c,True]].sum(1))
                    num=np.sum(nums,0);den=np.sum(dens,0);valid=den>0
                    rec['small_hit_conditional_interval']=np.quantile(num[valid]/den[valid],[.025,.975]).tolist() if valid.any() else None
                    rec['small_hit_bootstrap_nonempty_draws']=int(valid.sum())
                rec['interval_scope']='Conditional source-clustered fit/cal/reference-fixed development' if mode=='native' else 'QUERY_NORMAL_ORACLE_DESCRIPTIVE_ONLY'
                result.append(rec)
    return result


def evaluate(args):
    import cv2
    from scipy.ndimage import label,find_objects
    start=time.monotonic();p=read(args.protocol)
    assert p['status']=='FROZEN' and sha(__file__)==p['evaluator_sha256']
    producer_path=Path(__file__).with_name('run_crosslayer_matching.py')
    assert sha(producer_path)==p['runner_sha256']
    prod=module(producer_path,'crosslayer_producer_eval')
    env=prod.setup(args.protocol);p,c,_=env
    assert p['arms']==ARMS and p['classes']==['cashew','pcb1']
    mods={name:module(r['path'],'eval_bound_'+name) for name,r in p['helper_sources'].items()}
    legacy=mods['calibration'];render=mods['postprocess'];kernel=mods['metrics'];exact=mods['fusion'].exact_metrics
    import torch
    torch.set_num_threads(2);assert not torch.cuda.is_initialized()
    if not hasattr(np,'trapz'):
        from scipy.integrate import trapezoid
        np.trapz=trapezoid
    cache=args.cache;prepared=args.prepared;out=args.output
    receipt=read(cache/'receipt.json');seal=read(prepared/'seal.json')
    assert seal['status']=='NORMAL_ONLY_FIT_AND_CAL_SEALED'
    assert seal['runner_sha256']==p['runner_sha256']
    assert receipt['protocol_sha256']==sha(args.protocol)==seal['protocol_sha256']
    assert receipt['cohort_sha256']==p['cohort_sha256']==seal['cohort_sha256']
    assert receipt['model_forwards']<=p['resources']['forward_cap']<=1000 and receipt['gt_decodes']==0
    assert seal['gt_decodes']==0 and seal['query_maps_rendered']==0
    assert seal['cache_manifest_sha256']==sha(cache/'manifest.json')==receipt['manifest_sha256']
    assert seal['fit_scales_sha256']==sha(cache/'fit_scales.json')
    assert set(seal['output_sha256'])==prod.PREP_FILES
    for f,h in seal['output_sha256'].items():assert sha(prepared/f)==h,f
    rows=prod.verify_cache(p,c,cache);source={r['image']:r for r in c['samples']}
    assert len(rows)==len(source)==160 and {r['image'] for r in rows}==set(source)
    assert seal['fit_ids']==sorted(r['image'] for r in rows if r['role']=='fit')
    assert seal['cal_ids']==sorted(r['image'] for r in rows if r['role']=='cal')
    tr=read(prepared/'thresholds.json');thresholds={(r['class_name'],r['seed'],r['arm']):r for r in tr}
    assert len(tr)==len(thresholds)==54
    assert set(thresholds)=={(cls,s,a) for cls in p['classes'] for s in p['seeds'] for a in ARMS}
    gr=read(prepared/'image_gates.json');gates={(r['class_name'],r['seed']):r for r in gr};assert len(gates)==6
    assert set(gates)=={(cls,s) for cls in p['classes'] for s in p['seeds']}
    for r in tr+gr:
        assert r['cal_ids']==sorted(x['image'] for x in rows if x['role']=='cal' and x['class_name']==r['class_name'])
    queries={cls:sorted([r for r in rows if r['role']=='query' and r['class_name']==cls],key=lambda r:r['image']) for cls in p['classes']}
    obs=[];components=[];identity=[];oracle=[];metrics=[];numeric=[];gt_decodes=0
    for cls in p['classes']:
        query=queries[cls];assert len(query)==48 and sum(r['label'] for r in query)==24
        exactids=sum([sorted(r['image'] for r in query if bool(r['label'])==y)[:2] for y in [False,True]],[])
        assert p['exact_subset_ids'][cls]==exactids
        subidx=[i for i,r in enumerate(query) if r['image'] in exactids]
        gt=[];regions=[];labels=[]
        for row in query:
            r=source[row['image']];shape=tuple(r['image_audit']['size_wh'][::-1]);labels.append(bool(r['label']))
            if r['mask']:
                f=Path(p['raw_root'])/r['mask'];assert sha(f)==r['mask_file_metadata']['sha256']
                g=cv2.imread(str(f),0);assert g is not None;g=g>0;gt_decodes+=1
            else:g=np.zeros(shape,bool)
            assert g.shape==shape and bool(g.any())==bool(r['label']);gt.append(g)
            cc,n=label(g,np.ones((3,3)));areas=np.bincount(cc.ravel());boxes=find_objects(cc);rr=[]
            for k in range(1,n+1):
                box=boxes[k-1];rec=dict(class_name=cls,image=row['image'],component=k,area=int(areas[k]),
                    small=bool(areas[k]*(448/min(shape))**2<=196),bbox_yx=[box[0].start,box[1].start,box[0].stop,box[1].stop])
                identity.append(rec);rr.append((rec,box,cc[box]==k))
            regions.append(rr)
        for si,seed in enumerate(p['seeds']):
            gate={}
            for row in query:
                with np.load(cache/row['file']) as z:score=render.image_score(prod.arm_grid(z,si,'deep_hard'))
                tau=gates[cls,seed]['threshold'];gate[row['image']]=dict(score=score,threshold=tau,decision=score>tau)
            for arm in ARMS:
                maps=[]
                for row in query:
                    with np.load(cache/row['file']) as z:
                        m=prod.native_map(z,si,arm,render)
                        assert m.dtype==np.float32 and m.shape==tuple(z['original_hw']) and np.isfinite(m).all() and m.min()>=0
                        maps.append(m)
                lo=min(float(m.min()) for m in maps);hi=max(float(m.max()) for m in maps)
                h1=kernel.PixelHistogram(lo,hi,65536);h2=kernel.PixelHistogram(lo,hi,131072);sub=kernel.PixelHistogram(lo,hi,131072)
                sh={bins:[[],[]] for bins in [8192,131072]} if arm in AP_ARMS else {}
                for i,(m,g) in enumerate(zip(maps,gt)):
                    h1.add(m,g);h2.add(m,g)
                    if i in subidx:sub.add(m,g)
                    for bins,(pos,neg) in sh.items():
                        a,b=source_hist(m,g,lo,hi,bins);pos.append(a);neg.append(b)
                a=h1.result();b=h2.result();ex=exact([maps[i] for i in subidx],[gt[i] for i in subidx]);result={k:b[k] for k in PIXEL}
                metrics.append(dict(class_name=cls,seed=seed,arm=arm,**result))
                errs={k:dict(hist_delta=abs(a[k]-b[k]),subset_exact_delta=abs(sub.result()[k]-ex[k])) for k in PIXEL}
                numeric.append(dict(class_name=cls,seed=seed,arm=arm,per_metric=errs,
                    uncertain_metrics=[k for k in PIXEL if max(errs[k].values())>.001],exact_subset_ids=exactids))
                np.savez_compressed(out/f'hist_{cls}_{seed}_{arm}.npz',positive=h2.positive,negative=h2.negative,
                                    region_mass=h2.region_mass,regions=h2.regions,lo=lo,hi=hi)
                for bins,(pos,neg) in sh.items():
                    pos=np.asarray(pos);neg=np.asarray(neg)
                    if bins==131072:
                        assert np.array_equal(pos.sum(0),h2.positive) and np.array_equal(neg.sum(0),h2.negative)
                        assert abs(float(hist_ap(pos.sum(0),neg.sum(0)))-result['pixel_ap'])<=1e-12
                    np.savez_compressed(out/f'source_hist_{cls}_{seed}_{arm}_{bins}.npz',positive=pos,negative=neg,
                        lo=lo,hi=hi,source_ids=np.asarray([r['image'] for r in query]))
                sorts=[np.sort(m.ravel()) for m,y in zip(maps,labels) if not y]
                settings=[('native',thresholds[cls,seed,arm]['threshold'])]
                for mode,alpha in p['oracle_alphas'].items():
                    cert=legacy.minimum_threshold(sorts,alpha)
                    oracle.append(dict(class_name=cls,seed=seed,arm=arm,mode=mode,fp_max=max(cert['fp_per_image']),
                                       role='QUERY_NORMAL_ORACLE_NOT_DEPLOYABLE',**cert));settings.append((mode,cert['threshold']))
                for mode,tau in settings:
                    for row,m,y,g,rr in zip(query,maps,labels,gt,regions):
                        pred=m>tau;hits=0
                        for rec,box,region in rr:
                            coverage=float(pred[box][region].mean());hit=coverage>=.1;hits+=int(hit and rec['small'])
                            components.append(dict(**rec,seed=seed,arm=arm,mode=mode,coverage=coverage,
                                                   hit=bool(hit),joint=bool(hit and gate[row['image']]['decision'])))
                        obs.append(dict(class_name=cls,image=row['image'],seed=seed,arm=arm,mode=mode,threshold=tau,
                            anomaly=y,fp_area=None if y else float(pred.mean()),gt_pixel_recall=float(pred[g].mean()) if y else None,
                            small_hits=hits,fixed_image_gate=bool(gate[row['image']]['decision']),
                            fixed_image_score=gate[row['image']]['score'],fixed_image_threshold=gate[row['image']]['threshold']))
                print('EVALUATED',cls,seed,arm,round(time.monotonic()-start,2),flush=True);check_time(start,p)
    assert len(metrics)==54 and len(oracle)==108 and len(obs)==7776 and gt_decodes==48
    for name,obj in [('component_identity.json',identity),('observations.json',obs),('components.json',components),
                     ('oracle_thresholds.json',oracle),('metrics.json',metrics),('numeric.json',numeric),
                     ('summary.json',summarize(obs,components,metrics,p)),('paired.json',paired(obs,components,p))]:
        save(out/name,obj)
    ap_bootstrap(out,p,queries,start);check_time(start,p)
    total=receipt['elapsed_seconds']+seal['elapsed_seconds']+time.monotonic()-start
    assert total<p['resources']['production_seconds']
    save(out/'receipt.json',dict(status='COMPLETE_DEVELOPMENT_NOT_BASELINE_REPLACEMENT',protocol_sha256=sha(args.protocol),
        cohort_sha256=p['cohort_sha256'],runner_sha256=p['runner_sha256'],evaluator_sha256=sha(__file__),
        cache_manifest_sha256=sha(cache/'manifest.json'),prepare_seal_sha256=sha(prepared/'seal.json'),
        gt_decodes=gt_decodes,model_forwards=0,gpu_used=False,elapsed_seconds=time.monotonic()-start,
        production_seconds=total,output_sha256=output_hashes(out)))


def selftest():
    p=np.array([0,1,2]);n=np.array([2,1,0])
    assert abs(float(hist_ap(p,n))-(2/3+1/3*3/4))<1e-12
    m=np.array([[0.,.5],[1.,.5]],np.float32);g=np.array([[False,True],[True,False]])
    a,b=source_hist(m,g,0,1,3);assert a.tolist()==[0,1,1] and b.tolist()==[1,1,0]
    # Different class sizes and prevalences distinguish macro from pooled AP.
    p1,n1=np.array([0,1]),np.array([9,0])
    p2,n2=np.array([1,0]),np.array([0,1])
    macro=float(np.mean([hist_ap(p1,n1),hist_ap(p2,n2)]))
    pooled=float(hist_ap(p1+p2,n1+n2))
    assert abs(macro-.75)<1e-12 and abs(pooled-1/3)<1e-12
    # Resampling sources must move their entire three-seed vector together.
    source_seed=np.array([[.2,.4,.6],[.8,.6,.4]])
    draws=np.array([[0,0],[0,1],[1,1]])
    direct=source_seed[draws].mean(axis=(1,2))
    shared=np.mean([source_seed[:,s][draws].mean(1) for s in range(3)],axis=0)
    assert np.allclose(direct,[.4,.5,.6],rtol=0,atol=1e-15)
    assert np.allclose(direct,shared,rtol=0,atol=1e-15)
    return dict(status='PASS',tests=['tied_hist_ap','source_histogram','class_macro_not_pooled','source_draws_bind_seeds'])


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--selftest',action='store_true')
    for k in ['protocol','cache','prepared','output']:ap.add_argument('--'+k,type=Path)
    args=ap.parse_args()
    if args.selftest:print(json.dumps(selftest()));return
    assert all(getattr(args,k) is not None for k in ['protocol','cache','prepared','output'])
    args.output.mkdir(parents=True,exist_ok=False)
    try:evaluate(args)
    except Exception as e:save(args.output/'failure.json',dict(status='ENGINEERING_FAILURE',error=repr(e)));raise


if __name__=='__main__':main()
