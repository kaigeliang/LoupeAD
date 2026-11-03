"""Independent native audit of the new-to-series adaptive soft-mask pilot.
No producer imports. Independent certificate/metric helpers originate in the
previous audit f998aa0a3b711a8b2826f4de48ff36d3f95134fc64a904d74cd2c88a27b70f1b.
Shared torch/scipy rendering primitives and exact-subset limitations are explicit.
"""
import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='2'
import cv2
import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from scipy.integrate import trapezoid
torch.set_num_threads(2)
cv2.setNumThreads(2)
ARMS=['region2_16','soft08_16','soft08_32','soft05_32','raw32','mask32','shifted_region2_16','frozen_region_16']
AP_ARMS=['region2_16','soft08_16','frozen_region_16']
PIXEL=['pixel_ap','pixel_auroc','aupro_005','aupro_030']
MODES=['native','oracle_00025','oracle_001']


def read(p): return json.loads(Path(p).read_text())


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class Checks:
    def __init__(self):
        self.count = 0
        self.error = 0.
        self.hashes = {}

    def hash(self, path, expected=None):
        got = sha(path)
        if expected is not None:
            assert got == expected, ('SHA', str(path))
        self.hashes[str(path)] = got
        return got

    def equal(self, a, b, label=''):
        self.count += 1
        if isinstance(a, dict):
            assert a.keys() == b.keys(), ('KEYS', label, a.keys(), b.keys())
            for k in a: self.equal(a[k], b[k], label + '/' + str(k))
        elif isinstance(a, (tuple, list)):
            assert len(a) == len(b), ('LENGTH', label)
            for i, (x, y) in enumerate(zip(a, b)): self.equal(x, y, label + '/' + str(i))
        elif isinstance(a, (float, np.floating)):
            delta = abs(float(a) - float(b))
            assert math.isfinite(delta) and delta <= 1e-12, ('NUMBER', label, a, b)
            self.error = max(self.error, delta)
        else:
            assert a == b, ('VALUE', label, a, b)


def indexed(rows, keys):
    out = {tuple(r[k] for k in keys): r for r in rows}
    assert len(out) == len(rows), ('DUPLICATE', keys)
    return out


def render(z, si, masked):
    grid = np.add.reduce(z['views'][si].astype(np.float64), axis=0) / 4.
    if masked: grid = np.where(z['keep'], grid, 0.)
    x = torch.tensor(grid.astype(np.float32)).reshape(1, 1, *grid.shape)
    m = torch.nn.functional.interpolate(x, tuple(map(int, z['original_hw'])), mode='bilinear', align_corners=False).numpy()[0, 0]
    return gaussian_filter(m, 4., mode='reflect', truncate=4.)


def fractions(sorts, threshold):
    # Search a sorted map for each scalar; equal weights attach to images.
    t = np.float32(threshold)
    return [(len(x) - int(np.searchsorted(x, t, side='right'))) / len(x) for x in sorts]


def certificate(sorts, record, checker):
    tau, alpha = record['threshold'], record['alpha']
    assert tau >= 0 and np.isfinite(tau) and float(np.float32(tau)) == tau
    per_image = fractions(sorts, tau)
    actual = float(np.mean(per_image))
    before = None if tau == 0 else float(np.nextafter(np.float32(tau), np.float32(-np.inf)))
    previous = None if before is None else float(np.mean(fractions(sorts, before)))
    assert actual <= alpha, ('FEASIBILITY', actual, alpha)
    assert previous is None or previous > alpha, ('MINIMALITY', previous, alpha)
    checker.equal(dict(threshold=tau, alpha=alpha, fp_per_image=per_image,
                       achieved=actual, previous_float32=before,
                       previous_fp_mean=previous, discrete_slack=alpha-actual),
                  {k: record[k] for k in ['threshold', 'alpha', 'fp_per_image', 'achieved', 'previous_float32', 'previous_fp_mean', 'discrete_slack']}, 'threshold_certificate')


def hist_metrics(pos, neg, mass, regions):
    # Keep all bins; empty bins make zero-width segments and change no integral.
    p = pos[::-1].astype(np.float64)
    tp = np.cumsum(p)
    fp = np.cumsum(neg[::-1], dtype=np.float64)
    valid = tp + fp > 0
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=valid)
    x = np.r_[0., fp / fp[-1]]
    recall = np.r_[0., tp / tp[-1]]
    pro = np.r_[0., np.cumsum(mass[::-1], dtype=np.float64) / regions]

    def partial_area(limit):
        # Preserve vertical jumps, terminate the polyline at interpolated limit.
        right = np.searchsorted(x, limit, side='right')
        xx, yy = x[:right], pro[:right]
        if xx[-1] < limit:
            endpoint = yy[-1] + (pro[right] - yy[-1]) * (limit - xx[-1]) / (x[right] - xx[-1])
            xx = np.r_[xx, limit]
            yy = np.r_[yy, endpoint]
        return float(trapezoid(yy, xx) / limit)

    return dict(pixel_ap=float(np.dot(p, precision) / tp[-1]), pixel_auroc=float(trapezoid(recall, x)),
                aupro_005=partial_area(.05), aupro_030=partial_area(.30))


def histogram(maps, gtdata, bins, lo, hi):
    pos = np.zeros(bins, np.int64)
    neg = np.zeros(bins, np.int64)
    mass = np.zeros(bins)
    regions = 0
    scale = (bins - 1) / (hi - lo) if hi > lo else 0.
    for m, (g, cc, areas, _, _, n) in zip(maps, gtdata):
        quantized = np.clip(((m.astype(np.float64) - lo) * scale).astype(np.int64), 0, bins - 1)
        pos += np.bincount(quantized[g], minlength=bins)
        neg += np.bincount(quantized[~g], minlength=bins)
        if n:
            mass += np.bincount(quantized[g], weights=1 / areas[cc[g]], minlength=bins)
        regions += n
    return pos, neg, mass, regions


def native_pair(z, si):
    raw = render(z, si, False)
    masked = render(z, si, True)
    tensor = torch.tensor(z['keep'].astype(np.float32)).reshape(1,1,*z['keep'].shape)
    zone = torch.nn.functional.interpolate(tensor, tuple(map(int,z['original_hw'])),mode='nearest').numpy()[0,0] > .5
    shifted = np.roll(zone, (zone.shape[0]//2,zone.shape[1]//2), axis=(0,1))
    assert np.count_nonzero(shifted)==np.count_nonzero(zone)
    return raw,masked,zone,shifted


def gt_components(g):
    n, labels, stats, _ = cv2.connectedComponentsWithStatsWithAlgorithm(g.astype(np.uint8),8,cv2.CV_32S,cv2.CCL_WU)
    areas=stats[:,cv2.CC_STAT_AREA]
    boxes=[[int(s[1]),int(s[0]),int(s[1]+s[3]),int(s[0]+s[2])] for s in stats]
    small=[k for k in range(1,n) if areas[k]*(448/min(g.shape))**2<=196]
    return (g,labels,areas,boxes,small,n-1)


def check_quantile(sorts, record, C):
    valid=[x for x in sorts if len(x)]
    # Schema adapter below is intentionally explicit; no producer search is used.
    q=record['value']
    assert np.isfinite(q) and q>=0 and float(np.float32(q))==q
    f=float(np.mean([int(np.searchsorted(a,np.float32(q),side='right'))/len(a) for a in valid]))
    before=None if q==0 else float(np.nextafter(np.float32(q),np.float32(-np.inf)))
    prev=0. if before is None else float(np.mean([int(np.searchsorted(a,np.float32(before),side='right'))/len(a) for a in valid]))
    assert f>=.99 and prev<.99,('QUANTILE',q,f,prev)
    return f,before,prev,len(valid)


def scale_check(base,ids,saved,C,shifted=False,sorted_data=None):
    zone_idx=3 if shifted else 2
    if sorted_data is None:
        arrays={z:[np.sort(b[0][b[zone_idx]==z]) for b in base] for z in [0,1]}
        glob=[np.sort(b[0].ravel()) for b in base]
    else: arrays,glob=sorted_data
    def quantile(arrays,rec):
        vv=[a for a in arrays if len(a)]
        if not vv:
            assert rec is None
            return
        f,before,prev,count=check_quantile(arrays,rec,C)
        expected=dict(value=rec['value'],cdf=f,previous_float32=before,previous_cdf=None if before is None else prev,sources=count,pixels=[len(a) for a in vv])
        C.equal(expected,rec,'q99_certificate')
    for z in [0,1]:quantile(arrays[z],saved['q'][str(z)])
    quantile(glob,saved['global_q'])
    q=saved['q'];g=saved['global_q']
    valid=g is not None and g['value']>0 and all(q[str(z)] is not None and q[str(z)]['sources']>=8 and q[str(z)]['value']>0 for z in [0,1])
    C.equal(saved['support'],{str(z):[dict(image=im,pixels=len(a)) for im,a in zip(ids,arrays[z])] for z in [0,1]},'support')
    C.equal(saved['fallback'],not valid,'fallback')
    C.equal(saved['relative_q1_over_q0'],q['1']['value']/q['0']['value'] if valid else None,'relative_scale')
    factors=[g['value']/q[str(z)]['value'] for z in [0,1]] if valid else [1.,1.]
    C.equal(saved['factors'],factors,'factors')
    return factors


def selftest():
    C=Checks();rng=np.random.default_rng(17029)
    for _ in range(32):
        arrays=[np.sort(rng.integers(0,25,size=n).astype(np.float32)/32) for n in [17,43,97]]
        values=sorted(set(np.concatenate(arrays).tolist()+[0.]))
        q=next(v for v in values if np.mean([np.count_nonzero(a<=v)/len(a) for a in arrays])>=.99)
        f,before,prev,count=check_quantile(arrays,dict(value=q),C)
        assert f>=.99 and prev<.99 and count==3
        alpha=.17;t=next(v for v in values if np.mean([np.count_nonzero(a>v)/len(a) for a in arrays])<=alpha)
        before=None if t==0 else float(np.nextafter(np.float32(t),np.float32(-np.inf)));per=fractions(arrays,t);beforemean=None if before is None else float(np.mean(fractions(arrays,before)))
        certificate(arrays,dict(threshold=t,alpha=alpha,fp_per_image=per,achieved=float(np.mean(per)),previous_float32=before,previous_fp_mean=beforemean,discrete_slack=alpha-float(np.mean(per))),C)
    # One row-major8-connected identity check and histogram integration oracle.
    g=np.zeros((9,11),bool);g[1:3,2:4]=True;g[6:8,7:10]=True
    data=gt_components(g);m=np.where(g,.8,.2).astype(np.float32)
    met=hist_metrics(*histogram([m],[data],32,0.,1.))
    assert all(abs(v-1.)<1e-12 for v in met.values()) and data[-1]==2
    print(json.dumps(dict(status='SELFTEST_PASS',q_threshold_cases=32,component_histogram_cases=1,compared_fields=C.count,auditor_sha256=sha(__file__))))


def apply_map(base, arm, factors):
    if arm=='mask32': return base[1]
    if arm=='raw32': return base[0]
    zone=base[3] if arm=='shifted_region2_16' else base[2]
    pair=[.8,1.] if arm.startswith('soft08') else [.5,1.] if arm=='soft05_32' else factors[arm]
    out=np.empty(base[0].shape,np.float64)
    out[zone]=base[0][zone].astype(np.float64)*pair[1]
    out[~zone]=base[0][~zone].astype(np.float64)*pair[0]
    out=out.astype(np.float32)
    assert np.isfinite(out).all() and out.min()>=0
    return out


def ap_count(positive,negative):
    positive=np.asarray(positive)[...,::-1].astype(np.float64)
    all_count=positive+np.asarray(negative)[...,::-1]
    cumulative_positive=np.cumsum(positive,axis=-1)
    cumulative_all=np.cumsum(all_count,axis=-1)
    precision=np.divide(cumulative_positive,cumulative_all,out=np.zeros_like(cumulative_all),where=cumulative_all!=0)
    return np.sum(positive*precision,axis=-1)/positive.sum(axis=-1)


def per_source_hist(maps,gtdata,bins,lo,hi):
    result=[]
    for m,data in zip(maps,gtdata):
        h=histogram([m],[data],bins,lo,hi)
        result.append((h[0],h[1]))
    return np.stack([x[0] for x in result]),np.stack([x[1] for x in result])


def audit(args):
    started=time.monotonic();C=Checks();p=read(args.protocol)
    assert p['status']=='FROZEN' and p['arms']==ARMS and p['seeds']==[17,29,43]
    assert p['alpha']==.001 and p['q']==.99 and p['minimum_region_sources']==8
    assert p['oracle_alphas']=={'oracle_00025':.00025,'oracle_001':.001}
    assert p['bootstrap_draws']==2000 and p['bootstrap_bins']==8192 and p['bootstrap_check_draws']==64
    C.hash(args.protocol);C.hash(args.producer,p['runner_sha256'])
    cohort_path=args.protocol.parent/'cohort.json';C.hash(cohort_path,p['cohort_sha256']);cohort=read(cohort_path)
    for path,h in p['bound_files'].items():C.hash(path,h)
    for rec in p['helper_sources'].values():C.hash(rec['path'],rec['sha256'])
    cache=args.cache or args.run/'rebuild01';prep=args.run/'prepare01';ev=args.run/'evaluate01'
    preflight_path=Path(p['preflight_receipt']);preflight=read(preflight_path);C.hash(preflight_path)
    rebuild=read(cache/'receipt.json');seal=read(prep/'seal.json');receipt=read(ev/'receipt.json')
    assert preflight['status']=='PREFLIGHT_PASS' and preflight['gt_decodes']==preflight['model_forwards']==0
    assert receipt['status']=='COMPLETE_SERIES_NEW_HISTORICALLY_EXPOSED_DEVELOPMENT'
    for folder,rec in [(preflight_path.parent,preflight),(prep,seal),(ev,receipt)]:
        C.equal(rec['protocol_sha256'],sha(args.protocol),'protocol')
        C.equal(rec['runner_sha256'],p['runner_sha256'],'producer')
        C.equal(rec['cohort_sha256'],p['cohort_sha256'],'cohort')
        for rel,h in rec['output_sha256'].items():C.hash(folder/rel,h)
    assert rebuild['status']=='CACHE_REBUILT' and rebuild['model_forwards']==416 and rebuild['gt_decodes']==0
    C.equal(rebuild['protocol_sha256'],sha(args.protocol),'cache_protocol')
    C.equal(rebuild['cohort_sha256'],p['cohort_sha256'],'cache_cohort')
    C.equal(rebuild['runner_sha256'],p['runner_sha256'],'cache_runner')
    C.hash(preflight_path,rebuild['preflight_receipt_sha256'])
    C.hash(cache/'receipt.json');C.hash(cache/'manifest.json',rebuild['manifest_sha256'])
    C.hash(prep/'seal.json',receipt['prepare_seal_sha256']);C.hash(ev/'receipt.json')
    assert rebuild['peak_gpu_bytes']<=p['resources']['gpu_bytes'] and rebuild['elapsed_seconds']<p['resources']['gpu_seconds']
    assert seal['elapsed_seconds']<p['resources']['prepare_seconds'] and receipt['elapsed_seconds']<p['resources']['evaluate_seconds']
    assert rebuild['elapsed_seconds']+seal['elapsed_seconds']+receipt['elapsed_seconds']<p['resources']['production_seconds']
    assert seal['gt_decodes']==seal['query_maps_rendered']==seal['model_forwards']==0
    assert receipt['gt_decodes']==24 and receipt['model_forwards']==0 and receipt['gpu_used'] is False
    assert len(rebuild['nearest_parity'])==12 and len(rebuild['sentinel_parity'])==2
    assert all(r['max_error']<=2e-5 for r in rebuild['nearest_parity'])
    assert all(r['max_view_error']<=2e-5 and r['keep_and_geometry_equal'] for r in rebuild['sentinel_parity'])
    ledger=[json.loads(line) for line in (cache/'forward_ledger.jsonl').read_text().splitlines()]
    assert [r['forward'] for r in ledger]==list(range(1,417)) and all(r['event']=='RESERVED_BEFORE_ENCODER' for r in ledger)
    expected=[f'reference|{r["image"]}|{angle}' for r in cohort['reference_identities'] for angle in range(0,360,45)]
    expected += [f'{r["role"]}|{r["image"]}|{k}' for r in cohort['samples'] for k in range(4)]
    expected += [f'sentinel|{image}|{k}' for image in p['sentinel_ids'] for k in range(4)]
    C.equal([r['reason'] for r in ledger],expected,'encoder_ledger');C.hash(cache/'forward_ledger.jsonl')
    source={r['image']:r for r in cohort['samples']};oldids={r['image'] for r in cohort['historical_exclusions']}
    assert len(source)==80 and len(oldids)==146 and not set(source)&oldids
    assert set(sum(cohort['references_by_seed'].values(),[]))=={r['image'] for r in cohort['reference_identities']}
    assert {r['image'] for r in cohort['reference_identities']}<=oldids
    # Re-hash bytes and canonical RGB independently; never compare incompatible historical decoded digests.
    from PIL import Image
    actual=[]
    for r in sorted(cohort['samples']+cohort['historical_exclusions'],key=lambda x:x['image']):
        path=Path(p['raw_root'])/r['image'];C.hash(path,r['image_audit']['sha256'])
        with Image.open(path) as im:
            a=np.asarray(im.convert('RGB'));assert list(im.size)==r['image_audit']['size_wh']
        digest=hashlib.sha256(str(a.shape).encode()+a.tobytes()).hexdigest()
        actual.append(dict(image=r['image'],file_sha256=r['image_audit']['sha256'],canonical_rgb_sha256=digest,native_wh=r['image_audit']['size_wh']))
    C.equal(actual,read(preflight_path.parent/'identities.json'),'canonical_identities')
    oldhash={r['canonical_rgb_sha256'] for r in actual if r['image'] in oldids}
    newhash=[r['canonical_rgb_sha256'] for r in actual if r['image'] in source]
    assert len(set(newhash))==80 and not set(newhash)&oldhash
    rows=read(cache/'manifest.json');by={r['image']:r for r in rows};assert len(rows)==len(by)==80 and set(by)==set(source)
    rows=[by[r['image']] for r in cohort['samples']]
    for r in rows:
        s=source[r['image']];C.hash(cache/r['file'],r['sha256'])
        assert r['role']==s['role'] and r['label']==s['label'] and r['rgb_sha256']==s['image_audit']['sha256']
        assert r['token']==s['token'] and r['file']==s['token']+'.npz' and r['class_name']=='capsules'
        with np.load(cache/r['file']) as z:
            assert z['views'].shape[:2]==(3,4) and z['views'].shape[2:]==z['keep'].shape==tuple(z['grid_hw'])
            assert z['keep'].dtype==np.bool_ and np.count_nonzero(z['keep'])>=64
            assert np.isfinite(z['views']).all() and z['views'].min()>=0 and np.isfinite(z['features']).all()
            assert tuple(z['original_hw'])==tuple(s['image_audit']['size_wh'][::-1])
    fit=sorted([r for r in rows if r['role']=='fit'],key=lambda r:r['image'])
    cal=sorted([r for r in rows if r['role']=='cal'],key=lambda r:r['image'])
    query=[r for r in rows if r['role']=='query'];assert [len(fit),len(cal),len(query)]==[16,16,48]
    assert sum(r['label'] for r in query)==24
    def budget():
        assert time.monotonic()-started<p['resources']['audit_seconds']
        assert not torch.cuda.is_initialized()
    def bases(rr,si):
        result=[]
        for r in rr:
            with np.load(cache/r['file']) as z:result.append(native_pair(z,si))
        return result
    budget()
    return audit_content(p,cohort,source,cache,prep,ev,seal,receipt,fit,cal,query,C,bases,budget,started)


def audit_content(p,cohort,source,cache,prep,ev,seal,receipt,fit,cal,query,C,bases,budget,started):
    assert seal['status']=='NORMAL_ONLY_FIT_AND_CAL_SEALED'
    C.equal(seal['fit_ids'],[r['image'] for r in fit],'fit_ids');C.equal(seal['cal_ids'],[r['image'] for r in cal],'cal_ids')
    C.equal(seal['cache_manifest_sha256'],sha(cache/'manifest.json'),'cache_manifest')
    scales=indexed(read(prep/'scales.json'),['seed','arm']);fitloo=indexed(read(prep/'fit_loo.json'),['seed','removed'])
    thresholds=indexed(read(prep/'thresholds.json'),['seed','arm']);calloo=indexed(read(prep/'cal_loo.json'),['seed','arm','removed'])
    profiles=indexed(read(prep/'normal_profiles.json'),['seed','arm','image'])
    assert [len(x) for x in [scales,fitloo,thresholds,calloo,profiles]]==[9,48,24,192,576]
    prior={r['seed']:r for r in read(p['prior_scales']) if r['arm']=='region2_16'}
    factors_by_seed={};qcerts=0;certificates=0
    for si,seed in enumerate(p['seeds']):
        fb,cb=bases(fit,si),bases(cal,si);factors={}
        for arm in ['region2_16','shifted_region2_16']:
            factors[arm]=scale_check(fb,[r['image'] for r in fit],scales[seed,arm],C,arm.startswith('shifted'));qcerts+=3
        old={k:v for k,v in prior[seed].items() if k not in ['seed','arm']}
        C.equal(scales[seed,'frozen_region_16'],dict(seed=seed,arm='frozen_region_16',prior_scales_sha256=sha(p['prior_scales']),**old),'frozen_prior')
        factors['frozen_region_16']=old['factors'];factors_by_seed[seed]=factors
        sorts={z:[np.sort(b[0][b[2]==z]) for b in fb] for z in [0,1]};glob=[np.sort(b[0].ravel()) for b in fb]
        for i,row in enumerate(fit):
            sub=({z:[a for j,a in enumerate(sorts[z]) if i!=j] for z in [0,1]},[a for j,a in enumerate(glob) if j!=i])
            scale_check([],[r['image'] for j,r in enumerate(fit) if j!=i],fitloo[seed,row['image']],C,sorted_data=sub);qcerts+=3
        for arm in ARMS:
            rr,bb=(cal+fit,cb+fb) if arm.endswith('32') else (cal,cb)
            maps=[apply_map(b,arm,factors) for b in bb];ss=[np.sort(m.ravel()) for m in maps]
            tr=thresholds[seed,arm];C.equal(tr['cal_ids'],[r['image'] for r in rr],'threshold_ids');assert tr['alpha']==p['alpha']
            certificate(ss,tr,C);C.equal(tr['fp_max'],max(fractions(ss,tr['threshold'])),'cal_fp_max');certificates+=1
            for r,m in zip(rr,maps):C.equal(profiles[seed,arm,r['image']],dict(seed=seed,arm=arm,image=r['image'],fp_area=np.count_nonzero(m>np.float32(tr['threshold']))/m.size),'normal_profile')
            if arm in ['region2_16','soft08_16','soft08_32']:
                for i,row in enumerate(rr):
                    rec=calloo[seed,arm,row['image']];certificate([a for j,a in enumerate(ss) if j!=i],rec,C);certificates+=1
                    C.equal(rec['heldout_fp'],fractions([ss[i]],rec['threshold'])[0],'cal_loo_fp')
            budget()
        print('AUDIT_NORMAL',seed,round(time.monotonic()-started,2),flush=True)
    return audit_query(p,cohort,source,cache,prep,ev,seal,receipt,query,scales,thresholds,factors_by_seed,C,bases,budget,started,qcerts,certificates)


def audit_query(p,cohort,source,cache,prep,ev,seal,receipt,query,scales,thresholds,factors_by_seed,C,bases,budget,started,qcerts,certificates):
    C.equal(seal['fallback_scales'],[dict(seed=r['seed'],arm=r['arm']) for r in read(prep/'scales.json') if r['fallback']],'fallback_seal')
    gtdata=[];identities=[];regs=[];labels=[]
    for row in query:
        s=source[row['image']];shape=tuple(s['image_audit']['size_wh'][::-1]);labels.append(bool(s['label']))
        if s['mask']:
            path=Path(p['raw_root'])/s['mask'];C.hash(path,s['mask_file_metadata']['sha256']);g=cv2.imread(str(path),0)>0
        else:g=np.zeros(shape,bool)
        assert g.shape==shape and bool(g.any())==bool(s['label'])
        data=gt_components(g);gtdata.append(data);_,cc,areas,boxes,small,n=data;rr=[]
        for k in range(1,n+1):
            rec=dict(image=row['image'],component=k,area=int(areas[k]),small=k in small,bbox_yx=boxes[k]);identities.append(rec)
            y0,x0,y1,x1=boxes[k];box=(slice(y0,y1),slice(x0,x1));rr.append((rec,box,cc[box]==k))
        regs.append(rr)
    C.equal(identities,read(ev/'component_identity.json'),'component_identity')
    gate_rows=[r for r in read(p['old_image_thresholds']) if r['class_name']=='capsules' and r['arm']=='mask_s4'];gates={r['seed']:r['image'] for r in gate_rows}
    assert len(gates)==3
    metrics=indexed(read(ev/'metrics.json'),['seed','arm']);numeric=indexed(read(ev/'numeric.json'),['seed','arm']);oracle=indexed(read(ev/'oracle_thresholds.json'),['seed','arm','mode'])
    assert len(metrics)==len(numeric)==24 and len(oracle)==48
    exactids=p['exact_subset_ids'];assert len(exactids)==4 and len(set(exactids))==4
    assert sum(source[i]['label'] for i in exactids)==2 and all(i in {r['image'] for r in query} for i in exactids)
    subidx=[i for i,r in enumerate(query) if r['image'] in exactids]
    obs=[];components=[];softparity=[];histgroups=0;sourcegroups=0
    for si,seed in enumerate(p['seeds']):
        base=bases(query,si);factors=factors_by_seed[seed];gate={}
        for row in query:
            with np.load(cache/row['file']) as z:
                grid=np.add.reduce(z['views'][si].astype(np.float64),axis=0)/4
                values=np.sort(np.where(z['keep'],grid,0).ravel())
                score=float(values[-max(1,int(len(values)*.01)):].mean())
            gate[row['image']]=(score,gates[seed],score>gates[seed])
        savedsoft=None
        for arm in ARMS:
            maps=[apply_map(b,arm,factors) for b in base];lo=min(float(m.min()) for m in maps);hi=max(float(m.max()) for m in maps)
            h=histogram(maps,gtdata,131072,lo,hi);m2=hist_metrics(*h)
            with np.load(ev/f'hist_{seed}_{arm}.npz') as saved:
                for name,vals in zip(['positive','negative','region_mass','regions'],h):assert np.allclose(saved[name],vals,atol=1e-12,rtol=0),('HISTOGRAM',seed,arm,name)
                C.equal(float(saved['lo']),lo,'hist_lo');C.equal(float(saved['hi']),hi,'hist_hi')
            C.equal(metrics[seed,arm],dict(seed=seed,arm=arm,**m2),'metrics')
            m1=hist_metrics(*histogram(maps,gtdata,65536,lo,hi));nr=numeric[seed,arm]
            assert set(nr)=={'seed','arm','per_metric','uncertain_metrics','exact_subset_ids'} and set(nr['per_metric'])==set(PIXEL)
            for errors in nr['per_metric'].values():
                assert set(errors)=={'hist_delta','subset_exact_delta'}
                assert all(math.isfinite(v) and v>=0 for v in errors.values())
            for k in PIXEL:C.equal(nr['per_metric'][k]['hist_delta'],abs(m1[k]-m2[k]),'hist_sensitivity')
            C.equal(nr['uncertain_metrics'],[k for k in PIXEL if max(nr['per_metric'][k].values())>.001],'numeric_flags')
            C.equal(nr['exact_subset_ids'],exactids,'exact_subset_ids');histgroups+=1
            if arm in AP_ARMS:
                for bins in [8192,131072]:
                    positive,negative=per_source_hist(maps,gtdata,bins,lo,hi)
                    with np.load(ev/f'source_hist_{seed}_{arm}_{bins}.npz') as sh:
                        assert np.array_equal(sh['positive'],positive) and np.array_equal(sh['negative'],negative),('SOURCE_HIST',seed,arm,bins)
                        C.equal(sh['source_ids'].tolist(),[r['image'] for r in query],'source_hist_order')
                        C.equal(float(sh['lo']),lo,'source_lo');C.equal(float(sh['hi']),hi,'source_hi')
                    if bins==131072:
                        assert np.array_equal(positive.sum(0),h[0]) and np.array_equal(negative.sum(0),h[1])
                        C.equal(float(ap_count(positive.sum(0),negative.sum(0))),m2['pixel_ap'],'source_ap_parity')
                    sourcegroups+=1
            if arm=='soft08_16':savedsoft=([hashlib.sha256(m.tobytes()).hexdigest() for m in maps],m2)
            if arm=='soft08_32':
                assert savedsoft[0]==[hashlib.sha256(m.tobytes()).hexdigest() for m in maps] and savedsoft[1]==m2
                softparity.append(dict(seed=seed,identical_maps=48,rank_metrics_exact_equal=True))
            sorts=[np.sort(m.ravel()) for m,y in zip(maps,labels) if not y];settings=[('native',thresholds[seed,arm]['threshold'])]
            for mode in MODES[1:]:
                record=oracle[seed,arm,mode];assert record['alpha']==p['oracle_alphas'][mode] and record['role']=='QUERY_NORMAL_ORACLE_NOT_DEPLOYABLE'
                certificate(sorts,record,C);C.equal(record['fp_max'],max(fractions(sorts,record['threshold'])),'oracle_max');certificates+=1
                settings.append((mode,record['threshold']))
            for mode,tau in settings:
                for row,m,y,data,rr,b in zip(query,maps,labels,gtdata,regs,base):
                    g=data[0];pred=m>np.float32(tau);hits=0;score,image_tau,decision=gate[row['image']]
                    for ident,box,selector in rr:
                        coverage=np.count_nonzero(pred[box][selector])/ident['area'];hit=coverage>=.1;hits+=int(hit and ident['small'])
                        components.append(dict(**ident,seed=seed,arm=arm,mode=mode,coverage=coverage,hit=hit,joint=bool(hit and decision),retained_fraction=np.count_nonzero(b[2][box][selector])/ident['area']))
                    zs=[]
                    for z in [0,1]:
                        zone=b[2]==z;gg=g&zone;zs.append(dict(zone=z,pixels=int(np.count_nonzero(zone)),gt_pixels=int(np.count_nonzero(gg)),predicted_pixels=int(np.count_nonzero(pred&zone)),gt_recalled_pixels=int(np.count_nonzero(pred&gg))))
                    obs.append(dict(image=row['image'],seed=seed,arm=arm,mode=mode,threshold=tau,anomaly=y,fp_area=None if y else np.count_nonzero(pred)/pred.size,gt_pixel_recall=np.count_nonzero(pred&g)/np.count_nonzero(g) if y else None,small_hits=hits,fixed_image_gate=decision,fixed_image_score=score,fixed_image_threshold=image_tau,zone_stats=zs))
            budget();print('AUDIT_QUERY',seed,arm,round(time.monotonic()-started,2),flush=True)
    C.equal(obs,read(ev/'observations.json'),'observations');C.equal(components,read(ev/'components.json'),'components');C.equal(softparity,read(ev/'soft08_parity.json'),'soft_parity')
    assert len(obs)==3456 and len(components)==len(identities)*72
    summaries=[]
    for arm in ARMS:
        for mode in MODES:
            oo=[r for r in obs if r['arm']==arm and r['mode']==mode];cc=[r for r in components if r['arm']==arm and r['mode']==mode];ss=[r for r in cc if r['small']]
            fp=[r['fp_area'] for r in oo if not r['anomaly']];gt=[r['gt_pixel_recall'] for r in oo if r['anomaly']]
            summaries.append(dict(arm=arm,mode=mode,normal_fp_mean=sum(fp)/len(fp),normal_fp_max=max(fp),gt_pixel_recall=sum(gt)/len(gt),all_region_coverage=sum(r['coverage'] for r in cc)/len(cc),small_hits=sum(r['hit'] for r in ss),small_joint_hits=sum(r['joint'] for r in ss),small_events=len(ss),**{k:sum(metrics[s,arm][k] for s in p['seeds'])/3 for k in PIXEL}))
    C.equal(summaries,read(ev/'summary.json'),'summary')
    audit_pairs(read(ev/'paired.json'),obs,components,p,C)
    bootstrap=audit_bootstrap(ev,p,query,metrics,C,budget)
    budget()
    return dict(status='PASS',auditor_sha256=sha(__file__),input_sha256=C.hashes,checks=dict(compared_fields=C.count,max_numeric_error=C.error,source_rgb_identities=226,new_source_arrays=80,q99_certificates=qcerts,threshold_certificates=certificates,scales=9,fit_loo=48,cal_loo=192,normal_profiles=576,histogram_groups=histgroups,source_histogram_groups=sourcegroups,observations=len(obs),components=len(components),component_identities=len(identities),summaries=24,paired_contrasts=21,ap_bootstrap_contrasts=2,ap_bootstrap_draws=2000,ap_fine_draws=64,ap_loo_sources=48),elapsed_seconds=time.monotonic()-started,model_forwards=0,gpu_used=False,cpu_threads=2,limitations=['No encoder rerun; verifies frozen cache bytes/geometry, ledger and recorded sentinel/NN parity.','Shares torch/scipy rendering primitives; independent fitting certificates, SAUF components, histogram integration and bootstrap aggregation.','65k/131k full query and 8192/131k per-source histograms independently reconstructed. Producer exact-subset sorting is hash-bound and flag-checked, not independently repeated.','Historical development sources, unknown acquisition groups; all intervals condition on fixed normal fit/cal/reference.','The matched64 bootstrap numerical diagnostic is empirical, not a formal bound on all confidence-interval endpoints.'])


def audit_pairs(records,obs,components,p,C):
    expected=[(a,m) for a in ARMS if a!='region2_16' for m in MODES]
    assert [(r['control'],r['mode']) for r in records]==expected
    rng=np.random.default_rng(p['bootstrap_seed']);normal_draw=rng.integers(24,size=(2000,24));anomaly_draw=rng.integers(24,size=(2000,24))
    for record in records:
        arm,mode=record['control'],record['mode'];assert record['candidate']=='region2_16'
        fields={'candidate','control','mode','source_deltas','normal_fp_difference','normal_fp_leave_one_source_out','gt_pixel_recall_difference','gt_pixel_recall_leave_one_source_out','small_gained','small_lost','interval_scope'}
        if mode=='native':fields|={'normal_fp_conditional_interval','gt_pixel_recall_conditional_interval','small_hit_rate_difference','small_hit_conditional_interval','small_hit_bootstrap_nonempty_draws'}
        assert set(record)==fields
        left=indexed([r for r in obs if r['arm']=='region2_16' and r['mode']==mode],['image','seed'])
        right=indexed([r for r in obs if r['arm']==arm and r['mode']==mode],['image','seed'])
        assert left.keys()==right.keys()
        sources=[]
        for im in sorted({key[0] for key in left}):
            anomaly=left[im,17]['anomaly'];field='gt_pixel_recall' if anomaly else 'fp_area'
            sources.append(dict(image=im,anomaly=anomaly,delta=sum(left[im,s][field]-right[im,s][field] for s in p['seeds'])/3))
        C.equal(sources,record['source_deltas'],'source_deltas')
        for y,key,draw in [(False,'normal_fp',normal_draw),(True,'gt_pixel_recall',anomaly_draw)]:
            rows=[r for r in sources if r['anomaly']==y];values=np.asarray([r['delta'] for r in rows]);assert len(rows)==24
            C.equal(float(values.mean()),record[key+'_difference'],'source_difference')
            expected_loo=[dict(image=r['image'],delta=float(np.delete(values,i).mean())) for i,r in enumerate(rows)]
            C.equal(expected_loo,record[key+'_leave_one_source_out'],'source_loo')
            if mode=='native':C.equal(np.quantile(values[draw].mean(1),[.025,.975]).tolist(),record[key+'_conditional_interval'],'native_interval')
        lc=indexed([r for r in components if r['arm']=='region2_16' and r['mode']==mode and r['small']],['image','seed','component'])
        rc=indexed([r for r in components if r['arm']==arm and r['mode']==mode and r['small']],['image','seed','component']);assert lc.keys()==rc.keys()
        C.equal([list(k) for k in sorted(lc) if lc[k]['hit'] and not rc[k]['hit']],record['small_gained'],'gained')
        C.equal([list(k) for k in sorted(lc) if rc[k]['hit'] and not lc[k]['hit']],record['small_lost'],'lost')
        if mode=='native':
            assert record['interval_scope']=='Conditional on fixed fit/cal/reference; entire source seeds/components resampled together.'
            images=sorted(r['image'] for r in sources if r['anomaly'])
            numerator=np.asarray([sum(int(lc[k]['hit'])-int(rc[k]['hit']) for k in lc if k[0]==im)/3 for im in images])
            denominator=np.asarray([sum(k[0]==im for k in lc)/3 for im in images])
            den=denominator[anomaly_draw].sum(1);num=numerator[anomaly_draw].sum(1);valid=den>0
            C.equal(float(numerator.sum()/denominator.sum()) if denominator.sum() else None,record['small_hit_rate_difference'],'small_rate')
            C.equal(np.quantile(num[valid]/den[valid],[.025,.975]).tolist() if valid.any() else None,record['small_hit_conditional_interval'],'small_interval')
            C.equal(int(valid.sum()),record['small_hit_bootstrap_nonempty_draws'],'nonempty_small_draws')
        else:
            assert not any(k.endswith('_interval') for k in record)
            assert record['interval_scope']=='QUERY_NORMAL_ORACLE_NO_EXTERNAL_GENERALIZATION_CI'


def audit_bootstrap(ev,p,query,metrics,C,budget):
    ids=[r['image'] for r in query];normal=np.asarray([i for i,r in enumerate(query) if not r['label']]);anomaly=np.asarray([i for i,r in enumerate(query) if r['label']])
    rng=np.random.default_rng(p['bootstrap_seed'])
    draws=np.concatenate([normal[rng.integers(24,size=(2000,24))],anomaly[rng.integers(24,size=(2000,24))]],axis=1)
    multiplicity=np.zeros((2000,48),dtype=np.int64)
    for index,row in enumerate(draws):
        for source in row:multiplicity[index,source]+=1
    with np.load(ev/'ap_bootstrap_draws.npz') as saved:
        assert np.array_equal(saved['indices'],draws)
        C.equal(saved['source_ids'].tolist(),ids,'bootstrap_ids')
        saved_ap={a:saved['ap_'+a].copy() for a in AP_ARMS};saved_high={a:saved['ap_high_'+a].copy() for a in AP_ARMS}
    coarse={};fine={};point_high={};point_low={};loo={}
    for arm in AP_ARMS:
        seed_low=[];seed_high=[];seed_point_high=[];seed_point_low=[];seed_loo=[]
        for seed in p['seeds']:
            for bins,draw_count in [(8192,2000),(131072,64)]:
                with np.load(ev/f'source_hist_{seed}_{arm}_{bins}.npz') as source:
                    pos=source['positive'].astype(np.float64);neg=source['negative'].astype(np.float64)
                    C.equal(source['source_ids'].tolist(),ids,'bootstrap_source_order')
                answers=[]
                for begin in range(0,draw_count,16):
                    weight=multiplicity[begin:min(draw_count,begin+16)]
                    # Source histograms were independently reconstructed above.
                    pp=np.einsum('bi,ij->bj',weight,pos,optimize=True);nn=np.einsum('bi,ij->bj',weight,neg,optimize=True)
                    answers.extend(ap_count(pp,nn).tolist());budget()
                point=float(ap_count(pos.sum(0),neg.sum(0)))
                if bins==8192:seed_low.append(answers);seed_point_low.append(point)
                else:
                    seed_high.append(answers);seed_point_high.append(point)
                    C.equal(point,metrics[seed,arm]['pixel_ap'],'bootstrap_primary_parity')
                    ps=pos.sum(0);ns=neg.sum(0)
                    seed_loo.append([float(ap_count(ps-pos[i],ns-neg[i])) for i in range(48)])
            print('AUDIT_BOOTSTRAP',arm,seed,flush=True)
        coarse[arm]=np.mean(seed_low,axis=0);fine[arm]=np.mean(seed_high,axis=0)
        point_high[arm]=sum(seed_point_high)/3;point_low[arm]=sum(seed_point_low)/3;loo[arm]=np.mean(seed_loo,axis=0)
        C.equal(coarse[arm].tolist(),saved_ap[arm].tolist(),'bootstrap_draw_ap');C.equal(fine[arm].tolist(),saved_high[arm].tolist(),'bootstrap_fine_ap')
    records=read(ev/'ap_bootstrap.json');assert [r['control'] for r in records]==['soft08_16','frozen_region_16']
    for record in records:
        arm=record['control'];assert record['candidate']=='region2_16'
        delta=coarse['region2_16']-coarse[arm];high=fine['region2_16']-fine[arm];errors=np.abs(delta[:64]-high)
        ph=point_high['region2_16']-point_high[arm];pl=point_low['region2_16']-point_low[arm];E=max(abs(ph-pl),float(errors.max()))
        expected=dict(point_difference_131072=ph,point_difference_8192=pl,fullsample_numeric_difference=abs(ph-pl),conditional_interval_8192=np.quantile(delta,[.025,.975]).tolist(),bootstrap_mean=float(delta.mean()),draws=2000,high_resolution_draws=64,matched_draw_numeric_errors=errors.tolist(),max_matched_draw_numeric_error=float(errors.max()),mean_matched_draw_numeric_error=float(errors.mean()),empirical_numeric_sensitivity=E,numeric_uncertain=bool(E>.001),source_leave_one_out=[dict(image=image,anomaly=bool(query[i]['label']),delta=float(value)) for i,(image,value) in enumerate(zip(ids,loo['region2_16']-loo[arm]))])
        assert set(record)==set(expected)|{'candidate','control','scope'}
        assert record['scope']=='Source-stratified24N/24A draws shared across all3 reference seeds; conditional on fixed fit/cal/reference. Historical development sources; no independent-test CI.'
        C.equal(expected,{key:record[key] for key in expected},'ap_contrast')
    return records


def fresh_selftest():
    selftest()
    C=Checks();rng=np.random.default_rng(7993)
    for _ in range(32):
        pos=rng.integers(0,20,(4,19));neg=rng.integers(0,30,(4,19))
        for pp,nn,value in zip(pos,neg,ap_count(pos,neg)):
            found=all_seen=0;score=0.
            for i in range(18,-1,-1):
                found+=int(pp[i]);all_seen+=int(pp[i]+nn[i])
                if all_seen:score+=int(pp[i])*found/all_seen
            C.equal(float(value),score/int(pp.sum()),'ap_vector')
    # Shared-source pairing and zero-small denominator handling are mathematical checks.
    normal=np.arange(24);anomaly=np.arange(24,48);a=np.random.default_rng(20261029);b=np.random.default_rng(20261029)
    one=np.concatenate([a.choice(normal,(2000,24)),a.choice(anomaly,(2000,24))],axis=1)
    two=np.concatenate([normal[b.integers(24,size=(2000,24))],anomaly[b.integers(24,size=(2000,24))]],axis=1)
    assert np.array_equal(one,two)
    print(json.dumps(dict(status='FRESH_SELFTEST_PASS',batched_ap_cases=C.count,max_ap_error=C.error,paired_draws=2000,auditor_sha256=sha(__file__))))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--protocol',type=Path);ap.add_argument('--run',type=Path);ap.add_argument('--cache',type=Path)
    ap.add_argument('--producer',type=Path);ap.add_argument('--output',type=Path);ap.add_argument('--selftest',action='store_true')
    args=ap.parse_args()
    if args.selftest:fresh_selftest();return
    assert args.output is not None and not args.output.exists()
    result=audit(args)
    with args.output.open('x') as f:json.dump(result,f,indent=2,sort_keys=True,allow_nan=False)
    print('AUDIT_PASS',result['checks'],flush=True)


if __name__=='__main__':main()
