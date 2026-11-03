"""Bounded normal-only calibration check on frozen capsules maps (CPU only).

prepare seals four systems before query/GT evaluation; evaluate additionally
computes explicitly non-deployable query-normal matched-cost diagnostics.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import time
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[key] = '2'
import numpy as np
import torch
from scipy.ndimage import label, find_objects
torch.set_num_threads(2)


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text())
def save(p, x):
    with Path(p).open('x') as f:
        json.dump(x, f, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)


def load_module(p):
    spec = importlib.util.spec_from_file_location('frozen_postprocess', p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def fp(sorted_maps, tau):
    # Explicit float32 threshold agrees with native float32-map comparison.
    t = np.float32(tau)
    return [float((a.size - np.searchsorted(a, t, side='right')) / a.size) for a in sorted_maps]


def minimum_threshold(sorted_maps, alpha):
    """Smallest nonnegative float32 threshold with equal-image mean FP<=alpha."""
    def value(bits): return np.asarray(bits, dtype=np.uint32).view(np.float32).item()
    lo = 0
    hi = int(np.asarray(max(float(a[-1]) for a in sorted_maps), dtype=np.float32).view(np.uint32))
    while lo < hi:
        mid = (lo + hi) // 2
        if float(np.mean(fp(sorted_maps, value(mid)))) <= alpha:
            hi = mid
        else:
            lo = mid + 1
    tau = value(lo)
    achieved = fp(sorted_maps, tau)
    prev = None if lo == 0 else value(lo - 1)
    prev_mean = None if prev is None else float(np.mean(fp(sorted_maps, prev)))
    assert float(np.mean(achieved)) <= alpha
    assert prev_mean is None or prev_mean > alpha
    return dict(threshold=tau, alpha=alpha, fp_per_image=achieved,
                achieved=float(np.mean(achieved)), previous_float32=prev,
                previous_fp_mean=prev_mean, discrete_slack=alpha-float(np.mean(achieved)))


def setup(protocol):
    p = read(protocol)
    assert p['status'] == 'FROZEN' and sha(__file__) == p['runner_sha256']
    assert sha(Path(protocol).parent/'diagnosis.json') == p['diagnosis_sha256']
    parent = Path(p['parent_run'])
    for rel, h in p['parent_inputs'].items():
        assert sha(parent / rel) == h, rel
    mod = load_module(parent / 'source/run_postprocess_factorial.py')
    _, old, source, cache, allrows, selection = mod.setup(parent / 'source/protocol.json')
    rows = [r for r in allrows if r['class_name'] == 'capsules' and r['role'] in ['cal', 'query']]
    assert len(rows) == 40 and sum(r['role'] == 'cal' for r in rows) == 16
    mod.verify_arrays(cache, rows)
    prepared = {r['source_path']: r for r in read(source/'research/outputs/p1_cpu_prep/prepared_files.json')['files']}
    for r in rows:
        assert sha(source / prepared[r['image']]['local_path']) == r['rgb_sha256'] == prepared[r['image']]['sha256']
    p['_protocol_sha256'] = sha(protocol)
    return p, parent, mod, old, source, cache, rows, selection, prepared


def maps_for(rows, cache, mod, seed_index, arm):
    result = []
    for r in rows:
        with np.load(cache/r['file']) as z:
            m = mod.render(mod.grid_from(z, seed_index, arm == 'mask_s4'), z['original_hw'], 4)
        assert m.dtype == np.float32 and np.isfinite(m).all() and m.min() >= 0
        result.append(m)
    return result


def prepare(env, out):
    start = time.monotonic()
    p, parent, mod, old, source, cache, rows, selection, prepared = env
    cal = sorted([r for r in rows if r['role'] == 'cal'], key=lambda r: r['image'])
    oldscores = {(r['image'],r['seed'],r['arm']):r for r in read(parent/'prepare01/scores.json')}
    oldthresholds = {(r['class_name'],r['seed'],r['arm']):r for r in read(parent/'prepare01/thresholds.json')}
    thresholds, normal_rows, loo = [], [], []
    for si, seed in enumerate(p['seeds']):
        for arm in p['maps']:
            maps = maps_for(cal, cache, mod, si, arm)
            sorts = [np.sort(m.ravel()) for m in maps]
            q999 = [float(np.quantile(m, .999)) for m in maps]
            for r, q in zip(cal,q999):
                assert q == oldscores[r['image'],seed,arm]['pixel_q999']
            original = max(q999)
            assert original == oldthresholds['capsules',seed,arm]['pixel']
            solved = minimum_threshold(sorts, p['alpha'])
            thresholds.append(dict(seed=seed,arm=arm,policy='maxq999',threshold=original))
            thresholds.append(dict(seed=seed,arm=arm,policy='meanfp',**solved))
            for i, (r,m,q) in enumerate(zip(cal,maps,q999)):
                normal_rows.append(dict(image=r['image'],seed=seed,arm=arm,q999=q,
                    original_fp=float((m>original).mean()), meanfp_fp=float((m>solved['threshold']).mean())))
                keep = [x for j,x in enumerate(sorts) if j != i]
                sol = minimum_threshold(keep,p['alpha'])
                old_loo = max(x for j,x in enumerate(q999) if j != i)
                loo.append(dict(seed=seed,arm=arm,removed=r['image'],meanfp=sol,
                    meanfp_heldout_fp=fp([sorts[i]],sol['threshold'])[0],
                    maxq999_threshold=old_loo,maxq999_heldout_fp=fp([sorts[i]],old_loo)[0]))
            print('CALIBRATED',seed,arm,round(time.monotonic()-start,2),flush=True)
            assert time.monotonic()-start < p['resources']['prepare_seconds']
    save(out/'thresholds.json',thresholds)
    save(out/'normal_calibration.json',normal_rows)
    save(out/'loo.json',loo)
    assert not torch.cuda.is_initialized()
    save(out/'seal.json',dict(status='NORMAL_ONLY_THRESHOLDS_SEALED',protocol_sha256=p['_protocol_sha256'],
        runner_sha256=sha(__file__),input_manifest_sha256=sha(cache/'manifest.json'),cal_ids=[r['image'] for r in cal],
        verified_arrays=40,verified_rgb=40,old_q999_parity=96,gt_decodes=0,query_maps_rendered=0,
        output_sha256={f.name:sha(f) for f in out.iterdir()},model_forwards=0,gpu_used=False,
        elapsed_seconds=time.monotonic()-start))


def summarize(observations, components):
    summary=[]
    keys=sorted({(r['arm'],r['policy']) for r in observations})
    for arm,policy in keys:
        obs=[r for r in observations if (r['arm'],r['policy'])==(arm,policy)]
        cc=[r for r in components if (r['arm'],r['policy'])==(arm,policy) and r['small']]
        normal=[r['fp_area'] for r in obs if not r['anomaly']]
        anomaly=[r['gt_pixel_recall'] for r in obs if r['anomaly']]
        assert len(obs)==72 and len(cc)==45
        summary.append(dict(arm=arm,policy=policy,normal_fp_mean=float(np.mean(normal)),normal_fp_max=max(normal),
            anomaly_pixel_recall_mean=float(np.mean(anomaly)),small_hits=sum(r['hit'] for r in cc),
            small_joint_hits=sum(r['joint'] for r in cc),small_events=len(cc),
            all_region_coverage_mean=float(np.mean([r['coverage'] for r in components if (r['arm'],r['policy'])==(arm,policy)]))))
    return summary


def compare_sources(obs,cc,p):
    # Same source draws across seeds and arms; thresholds held fixed in this CI.
    rng=np.random.default_rng(p['bootstrap_seed'])
    pairs=[('raw_s4','meanfp','mask_s4','meanfp'),('mask_s4','meanfp','mask_s4','maxq999'),
           ('raw_s4','meanfp','mask_s4','maxq999'),
           ('raw_s4','oracle_maxq999','mask_s4','maxq999'),('raw_s4','oracle_meanfp','mask_s4','meanfp')]
    result=[]
    for a,ap,b,bp in pairs:
        left={(r['image'],r['seed']):r for r in obs if r['arm']==a and r['policy']==ap}
        right={(r['image'],r['seed']):r for r in obs if r['arm']==b and r['policy']==bp}
        normal_ids=sorted({im for im,s in left if not left[im,s]['anomaly']})
        nf=np.array([np.mean([left[im,s]['fp_area']-right[im,s]['fp_area'] for s in p['seeds']]) for im in normal_ids])
        lcc={(r['image'],r['seed'],r['component']):r for r in cc if r['arm']==a and r['policy']==ap and r['small']}
        rcc={(r['image'],r['seed'],r['component']):r for r in cc if r['arm']==b and r['policy']==bp and r['small']}
        assert lcc.keys()==rcc.keys()
        component_ids=sorted({im for im,s,k in lcc})
        numerator=np.array([sum(int(lcc[key]['hit'])-int(rcc[key]['hit']) for key in lcc if key[0]==im)/3 for im in component_ids])
        denom=np.array([sum(key[0]==im for key in lcc)/3 for im in component_ids])
        gains=[list(k) for k in sorted(lcc) if lcc[k]['hit'] and not rcc[k]['hit']]
        losses=[list(k) for k in sorted(lcc) if rcc[k]['hit'] and not lcc[k]['hit']]
        if ap.startswith('oracle_'):
            result.append(dict(left=[a,ap],right=[b,bp],role='QUERY_NORMAL_ORACLE_NO_GENERALIZATION_CI',
                normal_fp_difference=float(nf.mean()),small_hit_rate_difference=float(numerator.sum()/denom.sum()),
                gained=gains,lost=losses))
            continue
        nd=rng.integers(len(nf),size=(p['bootstrap_draws'],len(nf)))
        cd=rng.integers(len(denom),size=(p['bootstrap_draws'],len(denom)))
        nboot=nf[nd].mean(1);cboot=numerator[cd].sum(1)/denom[cd].sum(1)
        result.append(dict(left=[a,ap],right=[b,bp],normal_sources=len(nf),component_bearing_sources=len(denom),
            normal_fp_difference=float(nf.mean()),normal_fp_conditional_interval=np.quantile(nboot,[.025,.975]).tolist(),
            small_hit_rate_difference=float(numerator.sum()/denom.sum()),small_hit_conditional_interval=np.quantile(cboot,[.025,.975]).tolist(),
            gained=gains,lost=losses))
    return result


def evaluate(env,out,prepared_dir):
    import cv2
    start=time.monotonic()
    p,parent,mod,old,source,cache,rows,selection,prepared=env
    seal=read(prepared_dir/'seal.json')
    assert seal['status']=='NORMAL_ONLY_THRESHOLDS_SEALED' and seal['gt_decodes']==0 and seal['query_maps_rendered']==0
    assert seal['input_manifest_sha256']==sha(cache/'manifest.json')
    assert seal['cal_ids']==sorted(r['image'] for r in rows if r['role']=='cal')
    assert seal['protocol_sha256']==p['_protocol_sha256'] and seal['runner_sha256']==sha(__file__)
    assert set(seal['output_sha256'])=={'thresholds.json','normal_calibration.json','loo.json'}
    for name,h in seal['output_sha256'].items(): assert sha(prepared_dir/name)==h
    threshold_rows=read(prepared_dir/'thresholds.json')
    ts={(r['seed'],r['arm'],r['policy']):r for r in threshold_rows}
    assert len(threshold_rows)==len(ts)==12
    assert set(ts)=={(s,a,c) for s in p['seeds'] for a in p['maps'] for c in ['maxq999','meanfp']}
    assert len(read(prepared_dir/'normal_calibration.json'))==len(read(prepared_dir/'loo.json'))==96
    query=sorted([r for r in rows if r['role']=='query'],key=lambda r:r['image'])
    samples={r['image']:r for r in selection['samples']}
    olddec={(r['image'],r['seed']):r for r in read(old/'evaluate01/decisions.json') if r['arm']=='map_mean'}
    previous_obs={(r['image'],r['seed'],r['arm']):r for r in read(parent/'evaluate01/observations.json') if r['mode']=='recalibrated'}
    labels=[];gts=[];regions=[];identity=[]
    for r in query:
        mask=samples[r['image']]['mask'];labels.append(bool(mask))
        with np.load(cache/r['file']) as z:shape=tuple(z['original_hw'])
        if mask:
            path=source/'data/visa_p1/raw'/mask
            assert sha(path)==prepared[mask]['sha256']
            g=cv2.imread(str(path),0)>0
        else:g=np.zeros(shape,bool)
        assert g.shape==shape
        gts.append(g);lab,n=label(g,np.ones((3,3)));areas=np.bincount(lab.ravel());boxes=find_objects(lab)
        rr=[]
        for k in range(1,n+1):
            box=boxes[k-1]
            rec=dict(image=r['image'],component=k,area=int(areas[k]),small=bool(areas[k]*(448/min(shape))**2<=196),
                     bbox_yx=[box[0].start,box[1].start,box[0].stop,box[1].stop])
            identity.append(rec);rr.append((rec,lab[box]==k,box))
        regions.append(rr)
    assert sum(labels)==12 and sum(r['small'] for r in identity)==15
    obs=[];components=[];oracle=[];parity=0
    for si,seed in enumerate(p['seeds']):
        both={arm:maps_for(query,cache,mod,si,arm) for arm in p['maps']}
        sorts={arm:[np.sort(m.ravel()) for m,y in zip(both[arm],labels) if not y] for arm in p['maps']}
        for anchor in ['maxq999','meanfp']:
            anchor_tau=ts[seed,'mask_s4',anchor]['threshold']
            alpha=float(np.mean(fp(sorts['mask_s4'],anchor_tau)))
            sol=minimum_threshold(sorts['raw_s4'],alpha)
            oracle.append(dict(seed=seed,anchor=anchor,normal_ids=[r['image'] for r,y in zip(query,labels) if not y],
                target_mask_threshold=anchor_tau,role='QUERY_NORMAL_MECHANISM_ORACLE_NOT_DEPLOYABLE',**sol))
        for arm in p['maps']:
            settings=[(x,ts[seed,arm,x]['threshold']) for x in ['maxq999','meanfp']]
            if arm=='raw_s4':
                settings += [('oracle_'+x,next(r['threshold'] for r in oracle if r['seed']==seed and r['anchor']==x)) for x in ['maxq999','meanfp']]
            for policy,tau in settings:
                for r,m,y,g,rr in zip(query,both[arm],labels,gts,regions):
                    above=m>tau;hits=0
                    for rec,region,box in rr:
                        vals=m[box][region];cov=float(above[box][region].mean());h=cov>=.1
                        if rec['small']:hits+=int(h)
                        components.append(dict(**rec,seed=seed,arm=arm,policy=policy,coverage=cov,hit=bool(h),
                            joint=bool(h and olddec[r['image'],seed]['decision']),peak=float(vals.max())))
                    o=dict(image=r['image'],seed=seed,arm=arm,policy=policy,anomaly=y,threshold=tau,
                           fp_area=None if y else float(above.mean()),gt_pixel_recall=float(above[g].mean()) if y else None,
                           small_hits=hits,fixed_image_gate=olddec[r['image'],seed]['decision'])
                    obs.append(o)
                    if policy=='maxq999':
                        oldo=previous_obs[r['image'],seed,arm]
                        assert o['small_hits']==oldo['small_hits']
                        assert y or o['fp_area']==oldo['normal_fp_fraction']
                        parity+=1
            print('EVALUATED',seed,arm,round(time.monotonic()-start,2),flush=True)
        assert time.monotonic()-start<p['resources']['evaluate_seconds']
    save(out/'component_identity.json',identity)
    save(out/'observations.json',obs);save(out/'components.json',components)
    save(out/'oracle_thresholds.json',oracle)
    save(out/'summary.json',summarize(obs,components))
    save(out/'paired.json',compare_sources(obs,components,p))
    assert not torch.cuda.is_initialized()
    save(out/'receipt.json',dict(status='COMPLETE_EXPOSED_DEVELOPMENT',protocol_sha256=p['_protocol_sha256'],runner_sha256=sha(__file__),
        prepare_seal_sha256=sha(prepared_dir/'seal.json'),baseline_observation_parity=parity,distinct_small_components=15,
        component_bearing_sources=5,gt_decodes=12,model_forwards=0,gpu_used=False,elapsed_seconds=time.monotonic()-start,
        output_sha256={f.name:sha(f) for f in out.iterdir()}))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=['prepare','evaluate'])
    ap.add_argument('--protocol',required=True,type=Path)
    ap.add_argument('--output',required=True,type=Path)
    ap.add_argument('--prepared',type=Path)
    args=ap.parse_args();env=setup(args.protocol);args.output.mkdir(parents=True,exist_ok=False)
    try:
        if args.stage=='prepare':prepare(env,args.output)
        else:evaluate(env,args.output,args.prepared)
    except Exception as exc:
        save(args.output/'failure.json',dict(status='ENGINEERING_FAILURE',error=repr(exc)));raise


if __name__=='__main__':main()
