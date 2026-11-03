"""Frozen CPU replay of budgeted, batched second-scale decisions. No encoder.

prepare reads scores/normal identities but not anomaly labels or components.
evaluate requires the sealed preparation and then reads development labels.
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
import signal
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HOME = ROOT / 'research/outputs/selective_reinspection_v1'
AF = ROOT / 'research/outputs/course_p3_af_v1'


def read(p):
    with gzip.open(p, 'rt') if str(p).endswith('.gz') else open(p) as f:
        return json.load(f)


def write(p, v):
    p.write_text(json.dumps(v, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rows(p):
    with gzip.open(p, 'rt') if str(p).endswith('.gz') else open(p) as f:
        return list(csv.DictReader(f))


def digest(image, salt):
    return hashlib.sha256((salt + '\0' + image).encode()).hexdigest()


def quota_mask(values, ids, fraction, salt):
    """Label-blind strict quota, including ties, independent of input order."""
    assert len(set(ids)) == len(ids)
    n = int(math.floor(fraction * len(ids) + 1e-12))
    ix = sorted(range(len(ids)), key=lambda i: (-float(values[i]), digest(ids[i], salt)))
    mask = np.zeros(len(ids), dtype=bool)
    mask[ix[:n]] = True
    return mask


def scaler(v):
    return float(np.median(v)), max(float(np.quantile(v, .75) - np.quantile(v, .25)), 1e-12)


def standard(v, fit):
    return (np.asarray(v) - fit[0]) / fit[1]


def threshold(v):
    assert len(v) == 50 and np.isfinite(v).all()
    return float(np.sort(v)[48])


def check_inputs(p):
    for name, expected in p['input_sha256'].items():
        assert sha(ROOT / name) == expected, name
    old = read(AF / 'artifact_manifest.json')['sha256']
    for name in ['scores.json.gz', 'components.csv.gz', 'normal_fits.json', 'thresholds.json', 'per_class.csv', 'execution_protocol.json']:
        assert sha(AF / name) == old[name], name


def policies(p):
    ans = [('none', 'none', 0., -1), ('full', 'full', 1., -1)]
    for q in [p['primary_fraction']] + p['diagnostic_fractions']:
        for method in ['discrepancy', 'margin', 'random']:
            for repeat in range(p['random_repeats'] if method == 'random' else 1):
                ans.append((f'{method}_{int(q * 100)}', method, q, repeat))
    return ans


def choose(method, q, repeat, ids, signal, p):
    if method in ('none', 'full'):
        return np.full(len(ids), method == 'full')
    salt = p['random_salt'] + ':' + str(repeat) if method == 'random' else p['tie_salt']
    priority = np.zeros(len(ids)) if method == 'random' else signal[method]
    return quota_mask(priority, ids, q, salt)


def prepare(out):
    start = time.monotonic()
    p = read(HOME / 'protocol.json'); check_inputs(p)
    source = read(AF / 'scores.json.gz')
    manifest = read(ROOT / 'research/outputs/course_p1p2/manifest.json')['classes']
    split = read(ROOT / 'research/outputs/p3_design_20261022/normal_split_design.json')['classes']
    # Remove every non-first-pass field from routing inputs. Selected second-pass
    # scores are read only after the route has been constructed.
    keys = [(r['class_name'], r['seed'], r['condition'], r['image']) for r in source]
    assert len(keys) == len(set(keys)) == 13320
    grouping = {}
    for r in source:
        grouping.setdefault((r['class_name'], r['seed'], r['condition'], r['role']), []).append(r)
    arrays = {}; cells = []; control = []; fits = {}
    for cls in p['classes']:
        fitids, calids = split[cls]['normal_fit'], split[cls]['normal_threshold']
        assert len(fitids) == len(calids) == len(set(fitids)) == len(set(calids)) == 50 and not set(fitids) & set(calids)
        assert set(fitids + calids) == set(manifest[cls]['calibration'])
        for seed in p['seeds']:
            refs = manifest[cls]['references'][str(seed)]['4']
            assert len(refs) == len(set(refs)) == 4 and len(set(refs + fitids + calids)) == 104
            normal = {r['image']: r for r in grouping[cls, seed, 'clean', 'calibration']}
            assert set(normal) == set(fitids + calids)
            fit = {arm: scaler([normal[i]['scores'][arm] for i in fitids]) for arm in ('AD_P', 'Amulti', 'AD')}
            fit['local'] = scaler([normal[i]['ad_map_max'] for i in fitids])
            anchor = threshold(np.array([normal[i]['scores']['AD_P'] for i in fitids]))
            fits[f'{cls}:{seed}'] = dict(scalers=fit, margin_anchor_fit_only=anchor)

            def make(rr):
                ids = [r['image'] for r in rr]
                base = standard([r['scores']['AD_P'] for r in rr], fit['AD_P'])
                second = standard([r['scores']['Amulti'] for r in rr], fit['Amulti'])
                signal = dict(discrepancy=standard([r['ad_map_max'] for r in rr], fit['local']) - standard([r['scores']['AD'] for r in rr], fit['AD']),
                              margin=-np.abs(base - standard(anchor, fit['AD_P'])))
                assert np.isfinite(base).all() and np.isfinite(second).all()
                assert all(np.isfinite(v).all() for v in signal.values())
                return ids, base, second, signal

            ci, cb, cs, csignal = make([normal[i] for i in calids])
            calibration = []
            for name, method, q, repeat in policies(p):
                cm = choose(method, q, repeat, ci, csignal, p)
                tau = threshold(np.where(cm, cs, cb))
                calibration.append((name, method, q, repeat, tau))
                control.append(dict(class_name=cls, seed=seed, policy=name, repeat=repeat, threshold=tau,
                                    calibration_routed=[i for i, yes in zip(ci, cm) if yes], calibration_exceedances=int((np.where(cm, cs, cb) > tau).sum())))
            for condition in p['conditions']:
                rr = sorted(grouping[cls, seed, condition, 'test'], key=lambda r: r['image'])
                ids, base, second, signal = make(rr)
                assert not set(ids) & set(normal)
                cell = f'{cls}:{seed}:{condition}'; cells.append(dict(key=cell, class_name=cls, seed=seed, condition=condition, ids=ids))
                accum = {}
                for name, method, q, repeat, tau in calibration:
                    mask = choose(method, q, repeat, ids, signal, p)
                    pred = np.where(mask, second, base) > tau
                    if name not in accum:
                        accum[name] = []
                    # Store joint route/prediction events; averaging them separately
                    # would give a wrong expectation for stochastic routed maps.
                    base_at_new_threshold = base > tau
                    accum[name].append(np.stack([mask, pred, mask & pred, ~mask & pred,
                        base_at_new_threshold, mask & ~base_at_new_threshold & pred,
                        mask & base_at_new_threshold & ~pred]).astype(float))
                for name, sample in accum.items():
                    arrays[cell + '|' + name] = np.mean(sample, axis=0)
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / 'predictions.npz', **arrays)
    write(out / 'cells.json', cells); write(out / 'calibration.json', control); write(out / 'fits.json', fits)
    write(out / 'prepare.json', dict(status='SEALED_BEFORE_NEW_EVALUATION', elapsed_seconds=time.monotonic()-start,
          protocol_sha256=sha(HOME/'protocol.json'), source_sha256=sha(Path(__file__)), input_sha256=p['input_sha256'],
          encoder_forwards=0, anomaly_labels_used=False, manifest_sections_used=['classes'], components_consumed=False, historical_development_exposed=True,
          artifact_sha256={n:sha(out/n) for n in ['predictions.npz','cells.json','calibration.json','fits.json']}))
    print(json.dumps(dict(stage='prepared', cells=len(cells), source_sha256=sha(Path(__file__)))))


def metric(events, y, small, regions):
    # events: pred, joint-small-hit count, joint-any-hit, route, newFN,
    #         rescuedFN, newFP, map-count-decrease; all averaged random repeats.
    small_images = small > 0
    return dict(recall=float(events[y, 0].mean()), fpr=float(events[~y, 0].mean()),
        small_image_recall=float(events[small_images, 0].mean()),
        joint_small_hit_rate=float(events[:,1].sum()/small.sum()),
        joint_image_hit_rate=float(events[y,2].mean()), route_fraction=float(events[:,3].mean()),
        new_FN=float(events[:,4].sum()), rescued_FN=float(events[:,5].sum()), new_FP=float(events[:,6].sum()),
        small_hit_count_decrease_images=float(events[:,7].sum()),
        selected_rescued_FN=float(events[:,8].sum()), unselected_rescued_FN=float(events[:,9].sum()),
        selected_new_FN=float(events[:,10].sum()),unselected_new_FN=float(events[:,11].sum()),
        threshold_only_recall=float(events[y,12].mean()),threshold_only_fpr=float(events[~y,12].mean()),
        threshold_only_joint_small_hit_rate=float(events[:,13].sum()/small.sum()),
        second_measurement_rescued_FN=float(events[:,14].sum()),second_measurement_new_FN=float(events[:,15].sum()))


def oracle_fixed(y, d0, d1, h0, h1, q):
    n = int(math.floor(q*len(y)+1e-12))
    rescued = min(n, int((y & ~d0 & d1).sum()))
    gains = d1*h1-d0*h0
    best = sorted(gains[gains>0], reverse=True)[:n]
    return dict(baseFN_secondTP=int((y & ~d0 & d1).sum()), recall_gain=rescued/int(y.sum()),
                added_small_hits=float(sum(best)), recall_routes_used=rescued, small_routes_used=len(best))


def endpoint_support(y, small, p):
    counts=dict(anomalies=int(y.sum()), normals=int((~y).sum()), small_images=int((small>0).sum()), small_regions=int(small.sum()))
    g=p['gates']
    enough=(counts['anomalies']>=g['min_class_anomalies'] and counts['normals']>=g['min_class_normals']
            and counts['small_images']>=g['min_class_small_images'] and counts['small_regions']>0)
    return dict(counts=counts,passed=bool(enough))


def bootstrap(metrics, labels, smalls, p, names):
    rng=np.random.default_rng(p['bootstrap_seed']); b=p['bootstrap_draws']
    result=np.zeros((b,len(names),4))
    for cls in p['classes']:
        y=labels[cls]; sm=smalls[cls]; n=len(y)
        w=np.zeros((b,n))
        for group in (np.flatnonzero(~y),np.flatnonzero(y & (sm>0)),np.flatnonzero(y & (sm==0))):
            if not len(group):
                continue
            draws=rng.integers(0,len(group),size=(b,len(group)))
            for j in range(b): w[j,group]=np.bincount(draws[j],minlength=len(group))
        vals=metrics[cls]  # mean of three fixed reference seeds, N x policy x endpoint
        for j in range(len(names)):
            result[:,j,0] += (w[:,y] @ vals[y,j,0])/y.sum()/len(p['classes'])
            result[:,j,1] += (w[:,~y] @ vals[~y,j,0])/(~y).sum()/len(p['classes'])
            result[:,j,2] += (w @ vals[:,j,1])/(w @ sm)/len(p['classes'])
            result[:,j,3] += (w[:,sm>0] @ vals[sm>0,j,0])/w[:,sm>0].sum(1)/len(p['classes'])
    return result


def decision(summary, ci, oracle, support, p):
    g=p['gates']; conds=p['conditions']; candidate='discrepancy_25'
    clean=summary['clean']; c=clean[candidate]
    risk={condition:all(summary[condition][name]['fpr'] <= summary[condition]['none']['fpr']+g['max_fpr_excess_vs_base']+1e-12 for name in [candidate]) for condition in conds}
    risk['clean_cap']=c['fpr']<=g['max_clean_macro_fpr']+1e-12
    risk['clean_class_cap']=max(c['class_fpr'])<=g['max_clean_class_fpr']+1e-12
    risk['controls']=all(abs(c['fpr']-clean[other]['fpr'])<=g['max_fpr_excess_vs_control']+1e-12 for other in ['random_25','margin_25'])
    protection={condition:summary[condition][candidate]['recall']-summary[condition]['none']['recall']>=g['min_condition_recall_delta']-1e-12 and summary[condition][candidate]['joint_small_hit_rate']-summary[condition]['none']['joint_small_hit_rate']>=g['min_condition_small_joint_delta']-1e-12 and min(np.array(summary[condition][candidate]['class_recall'])-summary[condition]['none']['class_recall'])>=g['min_class_recall_delta']-1e-12 for condition in conds}
    benefit={}
    for metric_name in ['recall','joint_small_hit_rate']:
        for other in ['none','random_25']:
            key=f'{metric_name}:vs:{other}'; benefit[key]=(c[metric_name]-clean[other][metric_name]>=.02-1e-12 and ci[key][0]>0)
        key=f'{metric_name}:vs:margin_25';benefit[key]=ci[key][0]>g['min_margin_noninferiority']
    for other in ['none','margin_25']:
        key=f'small_image_recall:vs:{other}';benefit[key]=ci[key][0]>g['min_margin_noninferiority']
    benefit['class_support']=sum(np.array(c['class_recall'])>np.array(clean['none']['class_recall']))>=g['min_supporting_classes']
    benefit['seed_support']=sum(np.array(c['seed_recall'])>np.array(clean['none']['seed_recall']))>=g['min_supporting_seeds']
    chance=oracle['mean_recall_gain']>=g['min_oracle_macro_recall_gain'] and oracle['pooled_baseFN_secondTP']>=g['min_pooled_baseFN_secondTP']
    if not all(support.values()):status='INCONCLUSIVE_STOP'
    elif not chance:status='NO_FIXED_BRANCH_OPPORTUNITY_STOP'
    elif not all(risk.values()) or not all(protection.values()):status='TRADEOFF_STOP'
    elif not all(benefit.values()):status='NO_ROUTING_VALUE_ESTABLISHED_STOP'
    else:status='ELIGIBLE_FOR_INDEPENDENT_CONFIRMATION_ONLY'
    return dict(status=status,risk_checks=risk,protection_checks=protection,benefit_checks=benefit,oracle_opportunity=chance,support=support,next_experiment_authorized=False)


def evaluate(run):
    start=time.monotonic();p=read(HOME/'protocol.json');check_inputs(p)
    seal=read(run/'prepare.json')
    assert seal['source_sha256']==sha(Path(__file__)) and seal['protocol_sha256']==sha(HOME/'protocol.json')
    for n,h in seal['artifact_sha256'].items():assert sha(run/n)==h,n
    result=run/'results';result.mkdir(exist_ok=False)
    predictions=np.load(run/'predictions.npz');cells=read(run/'cells.json')
    manifest=read(ROOT/'research/outputs/course_p1p2/manifest.json');labels={r['image']:bool(r['label']) for r in manifest['samples']}
    raw={(r['class_name'],r['seed'],r['condition'],r['image']):r for r in read(AF/'scores.json.gz')}
    old=read(AF/'thresholds.json');tab={(r['class_name'],int(r['seed']),r['condition'],r['arm']):r for r in rows(AF/'per_class.csv')}
    comps={}
    for r in rows(AF/'components.csv.gz'):
        if r['arm'] in ['AD','Amulti']:
            key=(r['class_name'],int(r['seed']),r['condition'],r['image'],r['arm']);assert key not in comps;comps[key]=r
    support_receipt={}
    for cell in cells:
        cls,seed,condition=cell['class_name'],cell['seed'],cell['condition'];ids=cell['ids']
        y=np.array([labels[i] for i in ids]);small=np.zeros(len(ids))
        for j,image in enumerate(ids):
            if y[j]:
                v=[int(comps[cls,seed,condition,image,arm]['small_regions']) for arm in ['AD','Amulti']]
                assert v[0]==v[1];small[j]=v[0]
        support_receipt[cell['key']]=endpoint_support(y,small,p)
    write(result/'support.json',support_receipt)
    if not all(x['passed'] for x in support_receipt.values()):
        write(result/'summary.json',dict(decision=dict(status='INCONCLUSIVE_STOP',reason='insufficient endpoint denominator support before new metric computation',next_experiment_authorized=False),support=support_receipt,protocol_sha256=sha(HOME/'protocol.json'),source_sha256=sha(Path(__file__))))
        write(result/'files.json',{x.name:sha(x) for x in result.iterdir() if x.is_file()})
        print('INCONCLUSIVE_STOP: endpoint support insufficient');return
    names=list(dict.fromkeys(n for n,_,_,_ in policies(p)));detail=[];oracles=[];tensor={};bootdata={};bootlabels={};bootsmall={};checks=0;maxerr=0.;support={};unique_opportunities=set()
    for cell in cells:
        cls,seed,condition=cell['class_name'],cell['seed'],cell['condition'];ids=cell['ids'];n=len(ids);y=np.array([labels[i] for i in ids])
        assert set(ids)==set(manifest['classes'][cls]['test'])
        assert not set(ids)&set(manifest['classes'][cls]['references'][str(seed)]['4'])
        h=np.zeros((n,2));a=np.zeros((n,2));small=np.zeros(n);regions=np.zeros(n)
        for i,image in enumerate(ids):
            if y[i]:
                for j,arm in enumerate(['AD','Amulti']):
                    co=comps[cls,seed,condition,image,arm];h[i,j]=int(co['small_hits']);a[i,j]=int(co['gt_any_hit'])
                    if j:assert small[i]==int(co['small_regions']) and regions[i]==int(co['regions'])
                    small[i]=int(co['small_regions']);regions[i]=int(co['regions'])
        d=[]
        for arm in ['AD_P','Amulti']:
            pred=np.array([raw[cls,seed,condition,i]['scores'][arm]>old[cls][str(seed)][arm] for i in ids]);d.append(pred)
            expected=tab[cls,seed,condition,arm]
            for k,v in [('recall',pred[y].mean()),('fpr',pred[~y].mean())]:
                error=abs(float(expected[k])-v);maxerr=max(maxerr,error);assert error<1e-12;checks+=1
            j=0 if arm=='AD_P' else 1
            assert int((pred*a[:,j]).sum())==int(float(expected['joint_tp']));checks+=1
            saved=predictions[cell['key']+'|'+('none' if j==0 else 'full')][1]
            assert np.array_equal(pred,saved);checks+=1
        support[cell['key']]=support_receipt[cell['key']]['passed']
        oo=oracle_fixed(y,d[0],d[1],h[:,0],h[:,1],p['primary_fraction']);oo.update(class_name=cls,seed=seed,condition=condition,joint_small_gain=oo['added_small_hits']/small.sum());oracles.append(oo)
        if condition=='clean':
            unique_opportunities.update((cls,image) for image,yes in zip(ids,y & ~d[0] & d[1]) if yes)
        per=[]
        for name in names:
            route,pred,routed_positive,base_positive,threshold_only,branch_rescue,branch_loss=predictions[cell['key']+'|'+name]
            event=np.stack([pred,routed_positive*h[:,1]+base_positive*h[:,0],routed_positive*a[:,1]+base_positive*a[:,0],route,
                            (1-pred)*y*d[0],pred*y*(~d[0]),pred*(~y)*(~d[0]),
                            ((d[0]*h[:,0])>0)*(base_positive*(h[:,0]<d[0]*h[:,0])+routed_positive*(h[:,1]<d[0]*h[:,0])+(1-pred)),
                            routed_positive*y*(~d[0]),base_positive*y*(~d[0]),
                            (route-routed_positive)*y*d[0],(1-route-base_positive)*y*d[0],
                            threshold_only,threshold_only*h[:,0],branch_rescue*y,branch_loss*y],axis=1)
            # Last endpoint is probability of fewer joint small hits on this image;
            # it cannot certify the identity of individual hit components.
            assert np.isfinite(event).all();per.append(event);tensor[cell['key']+'|'+name]=event
            detail.append(dict(class_name=cls,seed=seed,condition=condition,policy=name,**metric(event,y,small,regions)))
        if condition=='clean':
            bootdata.setdefault(cls,[]).append(np.stack(per,axis=1));bootlabels[cls]=y;bootsmall[cls]=small
    summary={}
    for condition in p['conditions']:
        summary[condition]={}
        for name in names:
            rr=[r for r in detail if r['condition']==condition and r['policy']==name];assert len(rr)==18
            mm={k:float(np.mean([r[k] for r in rr])) for k in rr[0] if k not in ['class_name','seed','condition','policy']}
            for k in ['new_FN','rescued_FN','new_FP','small_hit_count_decrease_images','selected_rescued_FN','unselected_rescued_FN','selected_new_FN','unselected_new_FN','second_measurement_rescued_FN','second_measurement_new_FN']:mm[k+'_sum_repeated_seeds']=sum(r[k] for r in rr)
            for metric_name in ['recall','fpr','joint_small_hit_rate']:
                mm['class_'+metric_name]=[float(np.mean([r[metric_name] for r in rr if r['class_name']==c])) for c in p['classes']]
                mm['seed_'+metric_name]=[float(np.mean([r[metric_name] for r in rr if r['seed']==s])) for s in p['seeds']]
            summary[condition][name]=mm
    boot=bootstrap({c:np.mean(v,axis=0) for c,v in bootdata.items()},bootlabels,bootsmall,p,names)
    ci={};index=names.index('discrepancy_25');tail=.05/(2*8)
    for metric_name,column,comparators in [('recall',0,['none','random_25','margin_25']),('joint_small_hit_rate',2,['none','random_25','margin_25']),('small_image_recall',3,['none','margin_25'])]:
        for other in comparators:ci[f'{metric_name}:vs:{other}']=np.quantile(boot[:,index,column]-boot[:,names.index(other),column],[tail,1-tail]).tolist()
    oo=[r for r in oracles if r['condition']=='clean'];oracle=dict(mean_recall_gain=float(np.mean([r['recall_gain'] for r in oo])),mean_joint_small_gain=float(np.mean([r['joint_small_gain'] for r in oo])),pooled_baseFN_secondTP=len(unique_opportunities),repeated_seed_baseFN_secondTP=sum(r['baseFN_secondTP'] for r in oo),unique_opportunity_ids=sorted(unique_opportunities),scope=p['oracle']['scope'])
    verdict=decision(summary,ci,oracle,support,p)
    if time.monotonic()-start>p['resource']['cpu_evaluation_seconds_cap']:
        raise TimeoutError('CPU wall-clock budget exceeded')
    np.savez_compressed(result/'events.npz',**tensor);np.savez_compressed(result/'bootstrap.npz',values=boot)
    write(result/'cells.json',detail);write(result/'oracle.json',oracles)
    write(result/'summary.json',dict(decision=verdict,metrics=summary,simultaneous_ci=ci,oracle_clean=oracle,policies=names,
          preflight=dict(identity_metric_checks=checks,max_error=maxerr),elapsed_seconds=time.monotonic()-start,protocol_sha256=sha(HOME/'protocol.json'),source_sha256=sha(Path(__file__)),
          limits=['Fixed old development samples, classes and references; no population or selection-adjusted CI','No new inference or timing; queue rate is not FLOPs or latency savings','No mixed-map pixel AP/AUPRO; component identity unavailable','Random average over100 fixed hash policies is not100 datasets','Batch composition dependence; no conformal guarantee']))
    write(result/'files.json',{x.name:sha(x) for x in result.iterdir() if x.is_file()})
    print(json.dumps(dict(status=verdict['status'],oracle=oracle,ci=ci,elapsed_seconds=time.monotonic()-start),indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','evaluate']);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    def timeout_handler(signum,frame):
        raise TimeoutError('CPU stage wall-clock budget exceeded')
    signal.signal(signal.SIGALRM,timeout_handler)
    signal.alarm(read(HOME/'protocol.json')['resource']['cpu_evaluation_seconds_cap'])
    try:
        (prepare if args.stage=='prepare' else evaluate)(args.output)
    except TimeoutError:
        if args.output.exists():
            write(args.output/'runtime_failure.json',dict(status='RESOURCE_LIMIT_STOP',stage=args.stage,next_experiment_authorized=False))
        raise
    finally:
        signal.alarm(0)
