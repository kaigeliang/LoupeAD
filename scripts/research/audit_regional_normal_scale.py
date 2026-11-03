"""Independent native audit of the frozen eight-system regional scale pilot.
No producer import or fitting search. Saved q99 and FP threshold values are
verified by CDF/FP feasibility and immediately preceding float32 certificates.
Rendering shares torch/scipy with producer; components use OpenCV SAUF.
"""
import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
for _key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[_key] = '2'
import cv2
import numpy as np
import torch
from scipy.ndimage import gaussian_filter

torch.set_num_threads(2)
cv2.setNumThreads(2)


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



from scipy.integrate import trapezoid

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



ARMS = ['mask16','raw16','soft_half16','region2_16','shifted_region2_16','mask32','raw32','soft_half32']
PIXEL = ['pixel_ap','pixel_auroc','aupro_005','aupro_030']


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


def audit(args):
    started=time.monotonic();C=Checks();p=read(args.protocol)
    assert p['status']=='FROZEN' and p['arms']==ARMS and p['alpha']==.001
    C.hash(args.protocol);C.hash(args.producer,p['runner_sha256']);C.hash(args.protocol.parent/'design.json',p['design_sha256'])
    parent=Path(p['parent_run'])
    for rel,h in p['parent_inputs'].items():C.hash(parent/rel,h)
    cp=read(parent/'source/protocol.json');post=Path(cp['parent_run'])
    for rel,h in cp['parent_inputs'].items():C.hash(post/rel,h)
    pp=read(post/'source/protocol.json');old,source=Path(pp['old_run']),Path(pp['upstream_source'])
    for folder,field in [(old,'old_inputs'),(source,'upstream_inputs')]:
        for rel,h in pp[field].items():C.hash(folder/rel,h)
    cache=old/'rebuild01';manifest=read(cache/'manifest.json')
    rows=[r for r in manifest if r['class_name']=='capsules']
    byrole={role:sorted([r for r in rows if r['role']==role],key=lambda r:r['image']) for role in ['fit','cal','query']}
    assert [len(byrole[r]) for r in ['fit','cal','query']]==[16,16,24]
    fit,cal,query=[byrole[r] for r in ['fit','cal','query']]
    query=[r for r in rows if r['role']=='query']
    selection=read(source/'research/outputs/p1_cpu_prep/selection_manifest.json')
    samples={r['image']:r for r in selection['samples']}
    files={r['source_path']:r for r in read(source/'research/outputs/p1_cpu_prep/prepared_files.json')['files']}
    for r in rows:
        C.hash(cache/r['file'],r['sha256']);C.hash(source/files[r['image']]['local_path'],r['rgb_sha256'])
        assert r['rgb_sha256']==files[r['image']]['sha256']
    assert len({r['image'] for r in rows})==len({r['rgb_sha256'] for r in rows})==56
    prep,ev=args.run/'prepare01',args.run/'evaluate01'
    seal,receipt=read(prep/'seal.json'),read(ev/'receipt.json')
    for folder,rec in [(prep,seal),(ev,receipt)]:
        C.equal(rec['protocol_sha256'],sha(args.protocol),'protocol')
        C.equal(rec['runner_sha256'],p['runner_sha256'],'producer')
        assert rec['model_forwards']==0 and rec['gpu_used'] is False
        for rel,h in rec['output_sha256'].items():C.hash(folder/rel,h)
    C.hash(prep/'seal.json',receipt['prepare_seal_sha256']);C.hash(ev/'receipt.json')
    assert seal['gt_decodes']==0 and seal['query_maps_rendered']==0
    def budget():
        assert time.monotonic()-started < p['resources']['audit_seconds']
        assert not torch.cuda.is_initialized()
    def bases(rr,si):
        out=[]
        for r in rr:
            with np.load(cache/r['file']) as z:out.append(native_pair(z,si))
        return out
    return audit_content(p,parent,post,old,cache,source,files,samples,fit,cal,query,prep,ev,seal,receipt,C,bases,budget,started)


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


def applied(b,arm,factors):
    if arm.startswith('mask'):out=b[1]
    elif arm.startswith('raw'):out=b[0]
    else:
        if arm.startswith('soft'):zone=b[2];weights=[.5,1.]
        else:zone=b[3] if arm.startswith('shifted') else b[2];weights=factors[arm]
        # Explicit assignments avoid producer's vectorized integer lookup.
        w=np.empty(zone.shape,np.float64);w[zone]=weights[1];w[~zone]=weights[0]
        out=np.asarray(b[0],np.float64).__mul__(w).astype(np.float32)
    assert np.isfinite(out).all() and out.min()>=0
    return out


def audit_content(p,parent,post,old,cache,source,files,samples,fit,cal,query,prep,ev,seal,receipt,C,bases,budget,started):
    assert seal['status']=='NORMAL_ONLY_FIT_AND_CAL_SEALED' and receipt['status']=='COMPLETE_EXPOSED_DEVELOPMENT'
    C.equal(seal['cache_manifest_sha256'],sha(cache/'manifest.json'),'manifest')
    C.equal(seal['fit_ids'],[r['image'] for r in fit],'fit_ids');C.equal(seal['cal_ids'],[r['image'] for r in cal],'cal_ids')
    assert set(seal['output_sha256'])=={'scales.json','fit_loo.json','thresholds.json','cal_loo.json','normal_profiles.json','baseline_parity.json'}
    scales=indexed(read(prep/'scales.json'),['seed','arm']);fitloo=indexed(read(prep/'fit_loo.json'),['seed','removed'])
    thresholds=indexed(read(prep/'thresholds.json'),['seed','arm']);calloo=indexed(read(prep/'cal_loo.json'),['seed','arm','removed'])
    profiles=indexed(read(prep/'normal_profiles.json'),['seed','arm','image'])
    assert [len(x) for x in [scales,fitloo,thresholds,calloo,profiles]]==[6,48,24,144,528]
    prior=indexed([r for r in read(parent/'prepare01/thresholds.json') if r['policy']=='meanfp'],['seed','arm'])
    factors_by_seed={};certificates=0;scale_certificates=0;parity_records=[]
    for si,seed in enumerate(p['seeds']):
        fb,cb=bases(fit,si),bases(cal,si);factors={}
        for arm in ['region2_16','shifted_region2_16']:
            factors[arm]=scale_check(fb,[r['image'] for r in fit],scales[seed,arm],C,arm.startswith('shifted'));scale_certificates+=3
        factors_by_seed[seed]=factors
        fsorts={z:[np.sort(b[0][b[2]==z]) for b in fb] for z in [0,1]};gsorts=[np.sort(b[0].ravel()) for b in fb]
        for i,r in enumerate(fit):
            subset=({z:[a for j,a in enumerate(fsorts[z]) if j!=i] for z in [0,1]},[a for j,a in enumerate(gsorts) if j!=i])
            scale_check([], [r['image'] for j,r in enumerate(fit) if j!=i],fitloo[seed,r['image']],C,sorted_data=subset);scale_certificates+=3
        for arm in ARMS:
            rr,bb=(cal+fit,cb+fb) if arm.endswith('32') else (cal,cb)
            maps=[applied(b,arm,factors) for b in bb];sorts=[np.sort(m.ravel()) for m in maps]
            tr=thresholds[seed,arm];assert tr['alpha']==.001
            C.equal(tr['cal_ids'],[r['image'] for r in rr],'threshold_cal_ids');certificate(sorts,tr,C);certificates+=1
            for r,m in zip(rr,maps):
                C.equal(profiles[seed,arm,r['image']],dict(seed=seed,arm=arm,image=r['image'],fp_area=float(np.count_nonzero(m>np.float32(tr['threshold']))/m.size)),'normal_profile')
            if arm in ['mask16','raw16']:
                oldarm='mask_s4' if arm=='mask16' else 'raw_s4';C.equal(prior[seed,oldarm]['threshold'],tr['threshold'],'old_tau')
                parity_records.append(dict(seed=seed,arm=arm,threshold=tr['threshold']))
            if arm in ['region2_16','mask16','raw16']:
                for i,r in enumerate(rr):
                    rec=calloo[seed,arm,r['image']];certificate([a for j,a in enumerate(sorts) if j!=i],rec,C);certificates+=1
                    C.equal(rec['heldout_fp'],fractions([sorts[i]],rec['threshold'])[0],'cal_loo_heldout')
            budget()
        print('AUDIT_NORMAL',seed,round(time.monotonic()-started,2),flush=True)
    C.equal(parity_records,read(prep/'baseline_parity.json'),'baseline_tau_parity')
    gtdata=[];identities=[];regs=[];labels=[]
    for r in query:
        mask=samples[r['image']]['mask'];labels.append(bool(mask))
        with np.load(cache/r['file']) as z:shape=tuple(z['original_hw'])
        if mask:
            path=source/'data/visa_p1/raw'/mask;C.hash(path,files[mask]['sha256']);g=cv2.imread(str(path),0)>0
        else:g=np.zeros(shape,bool)
        assert g.shape==shape;data=gt_components(g);gtdata.append(data)
        _,cc,areas,boxes,small,n=data;rr=[]
        for k in range(1,n+1):
            ident=dict(image=r['image'],component=k,area=int(areas[k]),small=k in small,bbox_yx=boxes[k]);identities.append(ident)
            y0,x0,y1,x1=boxes[k];box=(slice(y0,y1),slice(x0,x1));rr.append((ident,box,cc[box]==k))
        regs.append(rr)
    C.equal(identities,read(ev/'component_identity.json'),'component_identity')
    assert sum(labels)==12 and not any(labels[:12]) and all(labels[12:]) and sum(r['small'] for r in identities)==15
    gate=indexed([r for r in read(old/'evaluate01/decisions.json') if r['arm']=='map_mean'],['image','seed'])
    oldobs=indexed([r for r in read(parent/'evaluate01/observations.json') if r['policy']=='meanfp'],['image','seed','arm'])
    oldtau=indexed([r for r in read(parent/'prepare01/thresholds.json') if r['policy']=='maxq999'],['seed','arm'])
    oldmetrics=indexed([r for r in read(post/'evaluate01/metrics.json') if r['class_name']=='capsules' and r['mode']=='recalibrated'],['seed','arm'])
    oracle=indexed(read(ev/'oracle_thresholds.json'),['seed','arm','mode']);metrics=indexed(read(ev/'metrics.json'),['seed','arm']);numeric=indexed(read(ev/'numeric.json'),['seed','arm'])
    assert len(oracle)==48 and len(metrics)==len(numeric)==24
    obs=[];components=[];hist_groups=0;parity=0;globalchecks=[]
    for si,seed in enumerate(p['seeds']):
        base=bases(query,si);factors=factors_by_seed[seed]
        masks=[np.sort(b[1].ravel()) for b,y in zip(base,labels) if not y]
        anchors=dict(oracle_old=float(np.mean(fractions(masks,oldtau[seed,'mask_s4']['threshold']))),oracle_mean=float(np.mean(fractions(masks,thresholds[seed,'mask16']['threshold']))))
        for arm in ARMS:
            maps=[applied(b,arm,factors) for b in base]
            lo=min(float(m.min()) for m in maps);hi=max(float(m.max()) for m in maps)
            h=histogram(maps,gtdata,131072,lo,hi);m2=hist_metrics(*h)
            with np.load(ev/f'hist_{seed}_{arm}.npz') as saved:
                for name,vals in zip(['positive','negative','region_mass','regions'],h):
                    assert np.allclose(saved[name],vals,atol=1e-12,rtol=0),('HISTOGRAM',seed,arm,name)
                C.equal(float(saved['lo']),lo,'hist_lo');C.equal(float(saved['hi']),hi,'hist_hi')
            C.equal(metrics[seed,arm],dict(seed=seed,arm=arm,**m2),'pixel_metrics')
            m1=hist_metrics(*histogram(maps,gtdata,65536,lo,hi));nr=numeric[seed,arm]
            for k in PIXEL:C.equal(nr['per_metric'][k]['hist_delta'],abs(m1[k]-m2[k]),'hist_sensitivity')
            # Exact-subset producer sorts are provenance-bound; not repeated.
            C.equal(nr['uncertain_metrics'],[k for k in PIXEL if max(nr['per_metric'][k].values())>.001],'numeric_flags');hist_groups+=1
            if arm in ['mask16','raw16']:
                prior=oldmetrics[seed,'mask_s4' if arm=='mask16' else 'raw_s4'];C.equal({k:prior[k] for k in PIXEL},m2,'old_ranking_metrics')
            sorts=[np.sort(m.ravel()) for m,y in zip(maps,labels) if not y]
            settings=[('native',thresholds[seed,arm]['threshold'])]
            for mode,target in anchors.items():
                rec=oracle[seed,arm,mode];assert rec['role']=='QUERY_NORMAL_ORACLE_NOT_DEPLOYABLE';C.equal(rec['alpha'],target,'oracle_alpha');certificate(sorts,rec,C);certificates+=1;settings.append((mode,rec['threshold']))
            for mode,tau in settings:
                for r,m,y,data,rr,bas in zip(query,maps,labels,gtdata,regs,base):
                    g=data[0];pred=m>np.float32(tau);hits=0
                    for ident,box,selector in rr:
                        cov=np.count_nonzero(pred[box][selector])/ident['area'];hit=cov>=.1
                        hits+=int(hit and ident['small'])
                        components.append(dict(**ident,seed=seed,arm=arm,mode=mode,coverage=cov,hit=bool(hit),joint=bool(hit and gate[r['image'],seed]['decision']),retained_fraction=np.count_nonzero(bas[2][box][selector])/ident['area']))
                    zones=[]
                    for z in [0,1]:
                        zz=bas[2]==z;gg=g&zz
                        zones.append(dict(zone=z,pixels=int(np.count_nonzero(zz)),gt_pixels=int(np.count_nonzero(gg)),predicted_pixels=int(np.count_nonzero(pred&zz)),gt_recalled_pixels=int(np.count_nonzero(pred&gg))))
                    rec=dict(image=r['image'],seed=seed,arm=arm,mode=mode,threshold=tau,anomaly=y,fp_area=None if y else np.count_nonzero(pred)/pred.size,gt_pixel_recall=np.count_nonzero(pred&g)/np.count_nonzero(g) if y else None,small_hits=hits,fixed_image_gate=bool(gate[r['image'],seed]['decision']),zone_stats=zones);obs.append(rec)
                    if mode=='native' and arm in ['mask16','raw16']:
                        previous=oldobs[r['image'],seed,'mask_s4' if arm=='mask16' else 'raw_s4'];C.equal(hits,previous['small_hits'],'old_hits')
                        if not y:C.equal(rec['fp_area'],previous['fp_area'],'old_fp')
                        parity+=1
            budget();print('AUDIT_QUERY',seed,arm,round(time.monotonic()-started,2),flush=True)
        raw=[b[0] for b in base];scaled=[(m.astype(np.float64)*2.).astype(np.float32) for m in raw]
        assert all(np.isfinite(m).all() for m in scaled)
        sm=hist_metrics(*histogram(scaled,gtdata,131072,min(float(m.min()) for m in scaled),max(float(m.max()) for m in scaled)))
        ties=inversions=changes=0;tau=thresholds[seed,'raw16']['threshold'];scaled_tau=float(np.float32(tau)*2)
        for m,s in zip(raw,scaled):
            a=np.sort(m.ravel());b=(a.astype(np.float64)*2).astype(np.float32);ties+=int(np.count_nonzero((np.diff(a)>0)&(np.diff(b)==0)));inversions+=int(np.count_nonzero(np.diff(b)<0));changes+=int(np.count_nonzero((m>np.float32(tau))!=(s>np.float32(scaled_tau))))
        delta={k:abs(sm[k]-metrics[seed,'raw16'][k]) for k in PIXEL}
        origcost=float(np.mean([np.count_nonzero(m>np.float32(tau))/m.size for m,y in zip(raw,labels) if not y]));newcost=float(np.mean([np.count_nonzero(m>np.float32(scaled_tau))/m.size for m,y in zip(scaled,labels) if not y]));cost=abs(origcost-newcost)
        globalchecks.append(dict(seed=seed,constant=2.,new_ties=ties,inversions=inversions,prediction_changes=changes,metric_differences=delta,normal_fp_difference=cost,numeric_uncertain=inversions>0 or max([cost,*delta.values()])>1e-6))
    C.equal(obs,read(ev/'observations.json'),'observations');C.equal(components,read(ev/'components.json'),'components');C.equal(globalchecks,read(ev/'global_scaling.json'),'global_scaling')
    summaries=[]
    for arm in ARMS:
        for mode in ['native','oracle_old','oracle_mean']:
            oo=[r for r in obs if r['arm']==arm and r['mode']==mode];cc=[r for r in components if r['arm']==arm and r['mode']==mode];small=[r for r in cc if r['small']];nf=[r['fp_area'] for r in oo if not r['anomaly']];gt=[r['gt_pixel_recall'] for r in oo if r['anomaly']]
            summaries.append(dict(arm=arm,mode=mode,normal_fp_mean=sum(nf)/len(nf),normal_fp_max=max(nf),gt_pixel_recall=sum(gt)/len(gt),all_region_coverage=sum(r['coverage'] for r in cc)/len(cc),small_hits=sum(r['hit'] for r in small),small_joint_hits=sum(r['joint'] for r in small),small_events=len(small),**{k:sum(metrics[s,arm][k] for s in p['seeds'])/3 for k in PIXEL}))
    C.equal(summaries,read(ev/'summary.json'),'summary');check_pairs(read(ev/'paired.json'),obs,components,p,C)
    assert parity==receipt['baseline_observation_parity']==144 and receipt['gt_decodes']==12
    budget()
    return dict(status='PASS',auditor_sha256=sha(__file__),input_sha256=C.hashes,checks=dict(compared_fields=C.count,max_numeric_error=C.error,q99_certificates=scale_certificates,threshold_certificates=certificates,cache_arrays=56,scales=6,fit_loo=48,cal_loo=144,normal_profiles=528,observations=len(obs),components=len(components),histogram_groups=hist_groups,summaries=len(summaries),baseline_parity=parity),elapsed_seconds=time.monotonic()-started,model_forwards=0,gpu_used=False,cpu_threads=2,limitations=['Shares torch/scipy renderer primitives; independent fitting certificates/control flow/SAUF components/histogram integration.','65k/131k histograms reconstructed; producer exact-subset sorting provenance-bound and flag-checked, not repeated.','Exposed development and query-normal oracles do not establish unseen-source efficacy or deployability.'])


def check_pairs(records,obs,components,p,C):
    rng=np.random.default_rng(p['bootstrap_seed'])
    expected=[(a,m) for a in ARMS if a!='region2_16' for m in ['native','oracle_old','oracle_mean']]
    assert [(r['control'],r['mode']) for r in records]==expected
    for rec in records:
        arm,mode=rec['control'],rec['mode'];assert rec['candidate']=='region2_16'
        left=indexed([r for r in obs if r['arm']=='region2_16' and r['mode']==mode],['image','seed'])
        right=indexed([r for r in obs if r['arm']==arm and r['mode']==mode],['image','seed'])
        lc=indexed([r for r in components if r['arm']=='region2_16' and r['mode']==mode and r['small']],['image','seed','component'])
        rc=indexed([r for r in components if r['arm']==arm and r['mode']==mode and r['small']],['image','seed','component'])
        assert left.keys()==right.keys() and lc.keys()==rc.keys() and len(lc)==45
        source=[]
        for im in sorted({k[0] for k in left}):
            is_anomaly=left[im,p['seeds'][0]]['anomaly'];field='gt_pixel_recall' if is_anomaly else 'fp_area'
            source.append(dict(image=im,anomaly=is_anomaly,delta=float(np.mean([left[im,s][field]-right[im,s][field] for s in p['seeds']]))))
        C.equal(rec['source_deltas'],source,'paired_sources')
        C.equal(rec['gained'],[list(k) for k in sorted(lc) if lc[k]['hit'] and not rc[k]['hit']],'paired_gain')
        C.equal(rec['lost'],[list(k) for k in sorted(lc) if rc[k]['hit'] and not lc[k]['hit']],'paired_loss')
        for y,name in [(False,'normal_fp'),(True,'gt_pixel_recall')]:
            values=np.asarray([r['delta'] for r in source if r['anomaly']==y]);assert len(values)==12
            C.equal(rec[name+'_difference'],float(values.mean()),'paired_difference')
            C.equal(rec[name+'_leave_one_source_out'],[float(np.delete(values,i).mean()) for i in range(len(values))],'paired_loo')
            if mode=='native':
                draws=rng.integers(len(values),size=(p['bootstrap_draws'],len(values)))
                C.equal(rec[name+'_conditional_interval'],np.quantile(values[draws].mean(1),[.025,.975]).tolist(),'paired_interval')
        sources=sorted({k[0] for k in lc});assert len(sources)==5
        numerator=np.array([sum(int(lc[k]['hit'])-int(rc[k]['hit']) for k in lc if k[0]==im)/3 for im in sources])
        denominator=np.array([sum(k[0]==im for k in lc)/3 for im in sources])
        C.equal(rec['small_hit_rate_difference'],float(numerator.sum()/denominator.sum()),'paired_small')
        if mode=='native':
            draw=rng.integers(len(sources),size=(p['bootstrap_draws'],len(sources)))
            C.equal(rec['small_hit_conditional_interval'],np.quantile(numerator[draw].sum(1)/denominator[draw].sum(1),[.025,.975]).tolist(),'paired_small_interval')
        else:
            assert rec['role']=='QUERY_NORMAL_ORACLE_NO_EXTERNAL_GENERALIZATION_CI'
            assert not any(k.endswith('_interval') for k in rec)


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


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--protocol',type=Path);ap.add_argument('--run',type=Path);ap.add_argument('--producer',type=Path);ap.add_argument('--output',type=Path);ap.add_argument('--selftest',action='store_true')
    args=ap.parse_args()
    if args.selftest:selftest();return
    assert not args.output.exists();result=audit(args)
    with args.output.open('x') as f:json.dump(result,f,indent=2,sort_keys=True,allow_nan=False)
    print('AUDIT_PASS',result['checks'],flush=True)


if __name__=='__main__':main()
