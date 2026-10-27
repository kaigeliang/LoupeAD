"""Prespecified Stage A source-cluster evaluation; no parameter selection."""
from collections import defaultdict
import warnings
import numpy as np
from research.course.common import read, save, sha
from research.diagnostics.probe_detectability import ecdf_midrank, spearman, auc

CONTROLS = ['image_margin','local_margin','low_contrast','low_gradient']


def summarize(cells, classes, amplitudes):
    rho, controls_rho, ac, controls_auc, counts = {}, {}, {}, {}, {}
    for cls in classes:
        cc=[c for c in cells if c['class_name']==cls]
        rho[cls]=spearman([c['V'] for c in cc],[c['target'] for c in cc])
        controls_rho[cls]={k:spearman([c[k] for c in cc],[c['target'] for c in cc]) for k in CONTROLS}
        for amp in amplitudes:
            kk=f'{cls}|{amp:g}'
            pp=[(c,c['targets'][str(amp)]) for c in cc if not c['targets'][str(amp)]['base_hit']]
            y=[not t['hit'] for c,t in pp]
            counts[kk]=dict(miss=sum(y),hit=len(y)-sum(y),censored=len(cc)-len(y))
            ac[kk]=auc(y,[c['U'] for c,t in pp])
            controls_auc[kk]={k:auc(y,[c[k] for c,t in pp]) for k in CONTROLS}
    def mean_defined(v):
        return float(np.mean(v)) if len(v) and all(x is not None and np.isfinite(x) for x in v) else None
    rm=mean_defined(list(rho.values()));am=mean_defined(list(ac.values()))
    cr={k:mean_defined([abs(controls_rho[c][k]) if controls_rho[c][k] is not None else 0.
                       for c in classes]) for k in CONTROLS}
    ca={k:mean_defined([controls_auc[c][k] for c in controls_auc]) for k in CONTROLS}
    # Constant controls have zero rank correlation and tied-score AUC=.5.
    best_r=max(cr.values())
    best_a=max(ca.values()) if all(v is not None for v in ca.values()) else None
    return dict(rho_by_class=rho,rho_macro=rm,rho_controls_abs=cr,
                rho_gain=None if rm is None else rm-best_r,
                auc_by_stratum=ac,auc_macro=am,auc_controls=ca,
                auc_gain=None if am is None or best_a is None else am-best_a,binary_counts=counts)


def decide(engineering, support, points, intervals):
    if not all(engineering.values()): return 'INVALID_STOP'
    if not all(support.values()): return 'INCONCLUSIVE_STOP'
    if not all(points.values()): return 'NO_GO_STOP'
    if not all(intervals.values()): return 'INCONCLUSIVE_STOP'
    return 'STAGE_A_GO_FOR_STAGE_B_ONLY'


def evaluate(a,p,rows,seal):
    dest=a.output/'evaluation';
    if dest.exists(): raise RuntimeError('Evaluation already exists; do not overwrite')
    fit=read(a.output/'fit.json')
    if fit['source_seal']!=seal or fit['inference_sha256']!=sha(a.output/'inference/receipt.json'):
        raise RuntimeError('Invalid fit seal')
    pools=fit['pools'];g=p['evaluation']['gates']
    grouped=defaultdict(list)
    for r in rows:
        if r['role']=='screen': grouped[(r['class_name'],r['image'],r['anchor'])].append(r)
    cells,excluded=[],[]
    for (cls,image,anchor),rr in grouped.items():
        probes=[r for r in rr if r['family']!='challenge']
        target=[r for r in rr if r['family']=='challenge']
        if len(probes)!=4 or len(target)!=2: raise RuntimeError('Missing experimental rows')
        if not all(r['valid'] and r['informative'] for r in probes+target):
            excluded.append(dict(class_name=cls,image=image,anchor=anchor,reason='geometry_or_zero_energy'))
            continue
        if any(not pools[f'{cls}|{r["family"]}|{r["amplitude"]:g}'] for r in probes):
            excluded.append(dict(class_name=cls,image=image,anchor=anchor,reason='empty_fit_pool'))
            continue
        values=[ecdf_midrank(pools[f'{cls}|{r["family"]}|{r["amplitude"]:g}'],r['response']) for r in probes]
        V=float(np.quantile(values,.25,method='linear'))
        targets={str(r['amplitude']):dict(hit=r['target_hit'],base_hit=r['base_hit'],response=r['response']) for r in target}
        cells.append(dict(class_name=cls,image=image,anchor=anchor,V=V,U=1-V,
             target=float(np.mean([r['response'] for r in target])),targets=targets,
             **{k:probes[0][k] for k in CONTROLS}))
    point=summarize(cells,p['classes'],p['edit']['challenge_amplitudes'])
    rng=np.random.default_rng(p['evaluation']['bootstrap_seed'])
    # Include every screen source in sampling even if it has no eligible anchors.
    sources={cls:sorted({r['image'] for r in rows if r['role']=='screen' and r['class_name']==cls}) for cls in p['classes']}
    by_source={im:[c for c in cells if c['image']==im] for ims in sources.values() for im in ims}
    draws={k:[] for k in ('rho_macro','rho_gain','auc_macro','auc_gain')}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        for _ in range(p['evaluation']['bootstrap']):
            sample=[]
            for cls,ims in sources.items():
                for im in rng.choice(ims,len(ims),replace=True): sample.extend(by_source[im])
            s=summarize(sample,p['classes'],p['edit']['challenge_amplitudes'])
            for k in draws:
                if s[k] is not None and np.isfinite(s[k]):draws[k].append(s[k])
    ci={k:(np.quantile(v,[.025,.975]).tolist() if v else None) for k,v in draws.items()}
    rec=read(a.output/'inference/receipt.json')
    nvalid={cls:sum(sum(c['image']==im for c in cells)>=3 for im in sources[cls]) for cls in p['classes']}
    fit_counts={k:len(v) for k,v in pools.items()}
    ch=[r for r in rows if r['role']=='screen' and r['family']=='challenge' and r['valid']]
    informative=float(np.mean([r['informative'] for r in ch])) if ch else 0.
    positive={cls:float(np.mean([r['response']>1e-6 for r in rows if r['class_name']==cls and r['role']=='screen'
                              and r['family']!='challenge' and r['valid'] and r['informative']]))
              if any(r['class_name']==cls and r['role']=='screen' and r['family']!='challenge' and r['valid'] and r['informative'] for r in rows) else 0.
              for cls in p['classes']}
    engineering=dict(complete=rec['forwards']==900,
        wall_budget=rec['wall_seconds']<=p['compute']['max_wall_seconds'],
        memory_budget=rec['peak_allocated_bytes']<=p['compute']['max_allocated_bytes'],
        cumulative_budget=rec['cumulative_forwards']<=934,
        parity=all((r['feature_max_abs'] is None or r['feature_max_abs']<=2e-5) and r['distance_max_abs']<=2e-5
                   and r['full_grid_distance_max_abs']<=2e-5 and r['keep_equal'] for r in rec['parity'])
                   and sum(r['feature_max_abs'] is not None for r in rec['parity'])==2,
        sham=all(r['sham_map_max_abs']<=1e-6 and r['sham_score_abs']<=1e-6 for r in rec['sham']))
    support=dict(fit_observations=all(v>=24 for v in fit_counts.values()),
        valid_sources=all(v>=7 for v in nvalid.values()),valid_anchors=len(cells)>=56,
        informative_challenges=informative>=.9,
        binary_each_stratum=all(v['hit']>=4 and v['miss']>=4 for v in point['binary_counts'].values()),
        candidate_nonconstant=point['rho_macro'] is not None and point['auc_macro'] is not None,
        bootstrap_defined=all(len(v)>=.9*p['evaluation']['bootstrap'] for v in draws.values()))
    points=dict(positive_probe=all(v>=.6 for v in positive.values()),
        rho_macro=point['rho_macro'] is not None and point['rho_macro']>=.3,
        rho_each_class=all(v is not None and v>0 for v in point['rho_by_class'].values()),
        rho_gain=point['rho_gain'] is not None and point['rho_gain']>=.05,
        auc_macro=point['auc_macro'] is not None and point['auc_macro']>=.65,
        auc_gain=point['auc_gain'] is not None and point['auc_gain']>=.05)
    intervals=dict(rho_lower=ci['rho_macro'] is not None and ci['rho_macro'][0]>0,
        auc_lower=ci['auc_macro'] is not None and ci['auc_macro'][0]>.5,
        auc_gain_lower=ci['auc_gain'] is not None and ci['auc_gain'][0]>0)
    decision=decide(engineering,support,points,intervals)
    # Diagnostic quantities never alter the candidate/gates.
    diags={}
    for cls in p['classes']:
        diags[cls]={}
        for fam in ('line','chroma','challenge'):
            rr=[r for r in rows if r['class_name']==cls and r['role']=='screen' and r['family']==fam and r['valid']]
            diags[cls][fam]={k:dict(min=float(min(v)),median=float(np.median(v)),max=float(max(v)))
                for k in ('energy','changed_pixels','mask_changed_fraction','nn_changed_fraction','outside_abs_mass_fraction','clipped_fraction')
                if (v:=[r[k] for r in rr if k in r])}
    save(dest/'cells.json',cells);save(dest/'excluded.json',excluded)
    save(dest/'bootstrap.json',draws)
    summary=dict(status=decision,source_seal=seal,fit_sha256=sha(a.output/'fit.json'),
        inference_sha256=sha(a.output/'inference/receipt.json'),point=point,ci95=ci,
        engineering=engineering,support=support,point_gates=points,interval_gates=intervals,
        valid_sources=nvalid,complete_anchors=len(cells),fit_counts=fit_counts,
        informative_challenge_fraction=informative,positive_probe_fraction=positive,
        bootstrap_valid={k:len(v) for k,v in draws.items()},diagnostics=diags,
        stage_b_allowed=decision=='STAGE_A_GO_FOR_STAGE_B_ONLY',
        limitations=p['limitations']+['Bootstrap conditions on frozen fit; does not estimate fit-set or physical collection dependence.'])
    save(dest/'summary.json',summary)
    print(json_output(summary),flush=True)


def json_output(summary):
    import json
    return json.dumps({k:summary[k] for k in ('status','point','ci95','engineering','support','point_gates','interval_gates')},ensure_ascii=False)
