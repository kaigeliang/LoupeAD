"""Reusable CPU audit of frozen local-fusion residual errors; never fits a detector.

python scripts/research/diagnose_residual_errors.py --protocol PATH --output NEW_DIR
Reads compact score/decision receipts only. All rankings are label-free; labels
are used after selection for descriptive error accounting. No GPU dependencies.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n')


def key(row):
    return row['image'], row['seed'], row['arm']


def error_counts(rows):
    fp = sum(r['decision'] and not r['label'] for r in rows)
    fn = sum(not r['decision'] and r['label'] for r in rows)
    c = sum(r['small_components'] for r in rows)
    h = sum(r['small_hits'] for r in rows)
    j = sum(r['small_joint_hits'] for r in rows)
    return dict(n=len(rows), fp=fp, fn=fn, errors=fp+fn, components=c,
                map_hits=h, joint_hits=j, map_unhit=c-h, hit_but_rejected=h-j,
                fn_no_small=sum(r['label'] and not r['decision'] and r['small_components']==0 for r in rows),
                fn_small_unhit=sum(r['label'] and not r['decision'] and r['small_components']>0 and r['small_hits']==0 for r in rows),
                fn_small_hit=sum(r['label'] and not r['decision'] and r['small_hits']>0 for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    start = time.monotonic()
    p = read(args.protocol)
    root = Path(__file__).resolve().parents[2]
    src = root / p['source']
    names = ['scores.json', 'decisions.json', 'metrics.json', 'cache_audit.json',
             'score_seal.json', 'cache_manifest.json', 'delivery_manifest.json']
    identities = {n: sha(src/n) for n in names}
    assert identities == p['input_sha256'], 'INPUT_HASH_MISMATCH'
    scores, decisions, metrics = (read(src/n) for n in names[:3])
    seal = read(src/'score_seal.json')
    assert seal['scores_sha256'] == identities['scores.json']
    assert seal['status'] == 'SCORES_SEALED_BEFORE_GT'
    sm = {key(r): r for r in scores}
    dm = {key(r): r for r in decisions}
    assert len(sm) == len(scores) == 8064 and len(dm) == len(decisions) == 3456
    seeds, classes = p['seeds'], p['classes']
    arms = sorted({r['arm'] for r in scores})
    assert len(arms)==12
    metric_lookup = {(r['class_name'],r['seed'],r['arm']):r for r in metrics}
    manifests=read(src/'cache_manifest.json')
    assert len(manifests)==224
    roles={role:{r['image'] for r in manifests if r['role']==role} for role in ['fit','cal','query']}
    assert [len(roles[x]) for x in ['fit','cal','query']]==[64,64,96]
    assert not (roles['fit'] & roles['cal'] or roles['fit'] & roles['query'] or roles['cal'] & roles['query'])
    audit=read(src/'cache_audit.json'); all_paths=set(audit['image_sha256'])
    references=all_paths-set.union(*roles.values())
    assert len(references)==47 and len(set(audit['image_sha256'].values()))==271
    for r in decisions:
        assert r['score']==sm[key(r)]['score'] and r['decision']==(r['score']>r['threshold'])
        assert 0<=r['small_joint_hits']<=r['small_hits']<=r['small_components']
        assert r['small_joint_hits']==r['small_hits']*r['decision']
    for c in classes:
        for seed in seeds:
            for arm in arms:
                rr=[r for r in decisions if r['class_name']==c and r['seed']==seed and r['arm']==arm]
                normal_cal=[r for r in scores if r['class_name']==c and r['seed']==seed and r['arm']==arm and r['role']=='cal']
                assert len(rr)==24 and sum(r['label'] for r in rr)==12 and len(normal_cal)==16
                assert all(r['threshold']==max(q['score'] for q in normal_cal) for r in rr)
                cnt=error_counts(rr); original=metric_lookup[c,seed,arm]
                for x,y in [('fp','fp'),('fn','fn'),('components','small_components'),('map_hits','small_hits'),('joint_hits','small_joint_hits')]:
                    assert cnt[x]==original[y]
    args.output.mkdir(parents=True, exist_ok=False)
    source_rows=[]; strata=[]; routes=[]; loo=[]; baseline_totals={}
    for arm in p['baselines']:
        baseline_totals[arm]=error_counts([r for r in decisions if r['arm']==arm])
        for c in classes:
            images=sorted(r['image'] for r in decisions if r['arm']==arm and r['seed']==seeds[0] and r['class_name']==c)
            normalized=[]; margins=[]; by_seed=[]
            for seed in seeds:
                rr=[dm[im,seed,arm] for im in images]; by_seed.append(rr)
                strata.append(dict(arm=arm,class_name=c,seed=seed,**error_counts(rr)))
                fit=[r['score'] for r in scores if r['class_name']==c and r['arm']==arm and r['seed']==seed and r['role']=='fit']
                assert len(fit)==16
                scale=max(float(np.quantile(fit,.75)-np.quantile(fit,.25)),1e-12)
                normalized.append([(r['score']-float(np.median(fit)))/scale for r in rr])
                margins.append([abs(r['score']-r['threshold'])/scale for r in rr])
                cal=sorted([r for r in scores if r['class_name']==c and r['arm']==arm and r['seed']==seed and r['role']=='cal'],key=lambda r:r['image'])
                for drop in cal:
                    tau=max(r['score'] for r in cal if r['image']!=drop['image'])
                    changes=[dict(image=r['image'],label=r['label'],before=r['decision'],after=r['score']>tau) for r in rr if r['decision']!=(r['score']>tau)]
                    assert all(not x['before'] and x['after'] for x in changes)
                    loo.append(dict(arm=arm,class_name=c,seed=seed,removed=drop['image'],original_threshold=rr[0]['threshold'],threshold=tau,
                                    rescued_fn=sum(x['label'] and x['after'] for x in changes),added_fp=sum(not x['label'] and x['after'] for x in changes),transitions=changes))
            pred=np.array([[r['decision'] for r in rows] for rows in by_seed]); prob=pred.mean(axis=0)
            centroid=np.array([sm[im,seeds[0],arm]['mean_centroid_distance'] for im in images])
            for i,im in enumerate(images):
                assert all(sm[im,s,a]['mean_centroid_distance']==centroid[i] for s in seeds for a in arms)
            ranking={'margin_three':-np.mean(margins,axis=0), 'reference_std':np.std(normalized,axis=0,ddof=1),
                     'reference_disagreement':prob*(1-prob),'centroid_distance':centroid}
            for i,im in enumerate(images):
                rr=[dm[im,s,arm] for s in seeds]; label=rr[0]['label']
                assert all(r['label']==label and r['small_components']==rr[0]['small_components'] for r in rr)
                all12=[all(dm[im,s,a]['decision']!=label for a in arms) for s in seeds]
                source_rows.append(dict(arm=arm,class_name=c,image=im,label=label,
                    wrong_seeds=sum(r['decision']!=label for r in rr),small_components=rr[0]['small_components'],
                    decisions=[r['decision'] for r in rr],small_hits=[r['small_hits'] for r in rr],
                    all12_wrong_seeds=sum(all12),all36_wrong=all(all12),
                    signals={name:float(v[i]) for name,v in ranking.items()},
                    margins=[float(m[i]) for m in margins]))
            for budget in [p['review_ranking']['primary_budget']]+p['review_ranking']['descriptive_budgets']:
                k=int(len(images)*budget)
                for name in ['margin_single']+list(ranking)+['random_expectation']:
                    for si,seed in enumerate(seeds):
                        rr=by_seed[si]; total=error_counts(rr)
                        if name=='random_expectation':
                            fraction=k/len(images); selected=[]
                            fp=total['fp']*fraction; fn=total['fn']*fraction
                            positives=sum(r['label'] for r in rr)*fraction
                        else:
                            signal=-np.array(margins[si]) if name=='margin_single' else ranking[name]
                            selected=sorted(range(len(images)),key=lambda i:(-float(signal[i]),hashlib.sha256(images[i].encode()).hexdigest()))[:k]
                            chosen=[rr[i] for i in selected]; cc=error_counts(chosen)
                            fp,fn=cc['fp'],cc['fn']; positives=sum(r['label'] for r in chosen)
                        remaining=total['errors']-fp-fn
                        routes.append(dict(arm=arm,class_name=c,seed=seed,budget=budget,method=name,k=k,
                            selected_images=[images[i] for i in selected],selected_anomaly=positives,selected_normal=k-positives,
                            captured_fp=fp,captured_fn=fn,captured_errors=fp+fn,total_errors=total['errors'],
                            remaining_errors=remaining,retained_risk=remaining/(24-k),original_batch_remaining_burden=remaining/24))
    aggregates=[]
    for arm in p['baselines']:
        for budget in [.25,.1,.5]:
            for name in ['margin_single','margin_three','reference_std','reference_disagreement','centroid_distance','random_expectation']:
                rr=[r for r in routes if r['arm']==arm and r['budget']==budget and r['method']==name]
                assert len(rr)==12
                totals={k:sum(r[k] for r in rr) for k in ['captured_fp','captured_fn','captured_errors','total_errors','remaining_errors','selected_anomaly','selected_normal']}
                aggregates.append(dict(arm=arm,budget=budget,method=name,selected_decision_events=sum(r['k'] for r in rr),
                    captured_error_fraction=totals['captured_errors']/totals['total_errors'],
                    retained_risk=float(np.mean([r['retained_risk'] for r in rr])),
                    original_batch_remaining_burden=totals['remaining_errors']/288,**totals))
    stable={}
    for arm in p['baselines']:
        rr=[r for r in source_rows if r['arm']==arm]
        stable[arm]=dict(always_wrong=sum(r['wrong_seeds']==3 for r in rr),sometimes_wrong=sum(0<r['wrong_seeds']<3 for r in rr),
                        always_fp=sum(r['wrong_seeds']==3 and not r['label'] for r in rr),
                        always_fn=sum(r['wrong_seeds']==3 and r['label'] for r in rr),
                        all36_wrong=sum(r['all36_wrong'] for r in rr),all36_fn=sum(r['all36_wrong'] and r['label'] for r in rr),
                        all36_fp=sum(r['all36_wrong'] and not r['label'] for r in rr))
    loo_sources=[]
    for arm in p['baselines']:
        for c in classes:
            for removed in sorted({r['removed'] for r in loo if r['arm']==arm and r['class_name']==c}):
                group=[r for r in loo if r['arm']==arm and r['class_name']==c and r['removed']==removed]
                assert len(group)==3
                loo_sources.append(dict(arm=arm,class_name=c,removed=removed,
                    rescued_fn_events=sum(r['rescued_fn'] for r in group),added_fp_events=sum(r['added_fp'] for r in group)))
    result=dict(status='COMPLETE_EXPLORATORY_DIAGNOSIS',baseline_totals=baseline_totals,source_stability=stable,review=aggregates,
                calibration_loo={arm:dict(subsets=sum(x['arm']==arm for x in loo),changed_subsets=sum(x['arm']==arm and bool(x['transitions']) for x in loo),
                                         rescued_fn_events=sum(x['rescued_fn'] for x in loo if x['arm']==arm),added_fp_events=sum(x['added_fp'] for x in loo if x['arm']==arm)) for arm in p['baselines']},
                unique_sources=96,reference_union=len(references),reference_union_by_class={c:sum(x.startswith(c+'/') for x in references) for c in classes},
                inference='Descriptive exposed-development diagnosis, no detector gain, no independent confirmation, no claim of human correction or calibrated deployment risk')
    for name,obj in [('summary.json',result),('sources.json',source_rows),('strata.json',strata),('routes.json',routes),('calibration_loo.json',loo),('calibration_loo_sources.json',loo_sources)]:
        write(args.output/name,obj)
    assert identities=={n:sha(src/n) for n in names},'INPUT_CHANGED'
    elapsed=time.monotonic()-start
    assert elapsed<p['resource_cap']['cpu_seconds']
    write(args.output/'receipt.json',dict(status='PASS',protocol_sha256=sha(args.protocol),source_sha256=sha(__file__),input_sha256=identities,
        output_sha256={f.name:sha(f) for f in args.output.iterdir()},elapsed_seconds=elapsed,model_forwards=0,gpu_used=False,
        source_decisions_checked=3456,source_metrics_checked=144,rankings=432,python_numpy_version=np.__version__))
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
