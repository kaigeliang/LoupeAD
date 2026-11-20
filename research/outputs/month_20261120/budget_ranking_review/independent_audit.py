"""CPU-only independent audit of the frozen finite-budget ranking screen.

Only standard library and NumPy. No producer imports, GPU, images or GT masks.
Primary probabilities use integer math.comb population counts, not scipy CDFs.
Run --self-test before outputs arrive; normal execution is explicitly invoked.
"""
import argparse
from collections import Counter
from functools import lru_cache
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
import time
import numpy as np


def read(path): return json.loads(path.read_text())
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path, value): path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def choose(n, k):
    return math.comb(n, k) if 0 <= k <= n else 0


@lru_cache(None)
def probability(N, n, G, E, denominator, smooth):
    """Enumerate greater/tied/less category counts with integer combinations."""
    assert 0 <= G <= N and 0 <= E <= N-G and 0 < n <= N
    total = choose(N, n)
    if not smooth:
        # h greater-or-equal observations leave query's conservative rank 1+h.
        maximum = (n+1)//denominator - 1
        successful = sum(choose(G+E, h)*choose(N-G-E, n-h)
                         for h in range(maximum+1))
        return successful / total
    L = N-G-E
    pieces = []
    for e in range(max(0, n-(N-E)), min(E, n)+1):
        for g in range(max(0, n-e-L), min(G, n-e, (n+1)//denominator)+1):
            mass = choose(G, g)*choose(E, e)*choose(L, n-e-g)
            numerator = n+1-denominator*g
            if mass and numerator > 0:
                alarm = min(1., numerator/(denominator*(e+1)))
                pieces.append((mass/total)*alarm)
    return math.fsum(pieces)


def expectation(cal, query, n, denominator, smooth):
    greater = np.sum(cal[:, None] > query[None, :], axis=0)
    equal = np.sum(cal[:, None] == query[None, :], axis=0)
    return np.array([probability(len(cal), n, int(g), int(e), denominator, smooth)
                     for g, e in zip(greater, equal)])


def order_quantile(values, q):
    v = np.sort(np.asarray(values, dtype=float))
    position = (len(v)-1)*q
    lo, hi = math.floor(position), math.ceil(position)
    return float(v[lo]+(position-lo)*(v[hi]-v[lo]))


def pair_auc(labels, scores):
    pos, neg = scores[labels], scores[~labels]
    return float(((pos[:, None] > neg[None, :])+.5*(pos[:, None] == neg[None, :])).mean())


def binary_wilson(hits, total):
    z = 1.959963984540054
    centre = (hits+.5*z*z)/(total+z*z)
    radius = z*math.sqrt(hits*(total-hits)/total+.25*z*z)/(total+z*z)
    return [max(0., centre-radius), min(1., centre+radius)]


def cell_status(s, ci, gates):
    sign = 1 if s['tpr_gap'] > 0 else -1 if s['tpr_gap'] < 0 else 0
    risk = (all(v <= gates['max_macro_fpr']+1e-12 for v in s['fpr'])
            and all(v <= gates['max_class_fpr']+1e-12 for v in s['class_fpr_max'])
            and abs(s['fpr_gap']) <= gates['max_macro_fpr_gap']+1e-12)
    agreement = lambda v: (1 if v > 0 else -1 if v < 0 else 0) == sign
    directional = (abs(s['tpr_gap']) >= gates['min_tpr_gap']
                   and (ci[0] > 0 if sign > 0 else ci[1] < 0)
                   and sum(agreement(v) for v in s['class_tpr_gaps']) >= gates['min_supporting_classes']
                   and sum(agreement(v) for v in s['seed_tpr_gaps']) >= gates['min_supporting_reference_seeds'])
    return dict(risk=bool(risk), direction=bool(directional), sign=sign)


def classify(engineering, support, summaries, ci, stability, p):
    g = p['gates']; modes = ('deterministic', 'smoothed')
    decisions = {mo:{reg:cell_status(s, ci[mo][reg], g) for reg,s in summaries[mo].items()} for mo in modes}
    qualifying, excluded = {mo:[] for mo in modes}, {mo:[] for mo in modes}
    for mo in modes:
        old = decisions[mo]['free']
        for b in map(str, p['budgets']):
            new = decisions[mo][b]
            valid = old['risk'] and old['direction'] and new['risk']
            if valid and new['direction'] and old['sign']*new['sign'] == -1 and stability[mo][b] >= g['min_deployment_reversal_fraction']:
                qualifying[mo].append(b)
            lo, hi = ci[mo][b]
            no_opposite = lo > -g['min_tpr_gap'] if old['sign'] > 0 else hi < g['min_tpr_gap']
            if valid and no_opposite: excluded[mo].append(b)
    same_old = decisions[modes[0]]['free']['sign'] == decisions[modes[1]]['free']['sign']
    common = set(qualifying[modes[0]]) & set(qualifying[modes[1]])
    common_excluded = set(excluded[modes[0]]) & set(excluded[modes[1]])
    if not all(engineering.values()): status='INVALID_STOP'
    elif not all(support.values()) or not same_old: status='INCONCLUSIVE_STOP'
    elif len(common) >= g['min_reversal_budgets']: status='ELIGIBLE_FOR_INDEPENDENT_CONFIRMATION_ONLY'
    elif len(qualifying['deterministic']) >= g['min_reversal_budgets']: status='DISCRETIZATION_SENSITIVE_STOP'
    elif len(common_excluded) >= g['min_reversal_budgets']: status='NO_STABLE_REVERSAL_STOP'
    else: status='INCONCLUSIVE_STOP'
    return dict(status=status,regime_checks=decisions,qualified_budgets=qualifying,
                reversal_excluded_budgets=excluded,next_experiment_authorized=False)


def main(a):
    start=time.monotonic(); p=read(a.protocol); manifest=read(a.manifest)
    source=read(a.inputs/'receipt.json'); producer=read(a.results/'summary.json')
    comparisons={}; checks={}
    def require(name, value):
        checks[name]=bool(value)
        if not value: raise AssertionError(name)
    def compare(name, actual, claimed, tolerance=2e-11):
        errors=[]; largest=[0.]
        def walk(x,y,path):
            if isinstance(x,dict):
                if not isinstance(y,dict) or set(x)!=set(y): errors.append(path+':keys');return
                for k in x: walk(x[k],y[k],path+'.'+str(k))
            elif isinstance(x,(list,tuple,np.ndarray)):
                if not isinstance(y,(list,tuple,np.ndarray)) or len(x)!=len(y): errors.append(path+':length');return
                for i,(xx,yy) in enumerate(zip(x,y)): walk(xx,yy,path+f'[{i}]')
            elif x is None or isinstance(x,(str,bool)):
                if x!=y: errors.append(path+':value')
            else:
                if y is None or not math.isfinite(float(x)) or not math.isfinite(float(y)): errors.append(path+':nonfinite');return
                err=abs(float(x)-float(y));largest[0]=max(largest[0],err)
                if err>tolerance: errors.append(path+f':delta={err}')
        walk(actual,claimed,name)
        comparisons[name]=dict(pass_=not errors,maximum_absolute_error=largest[0],discrepancies=errors[:12])
    def array_compare(name, actual, claimed, tolerance=2e-11):
        if actual.shape != claimed.shape:
            comparisons[name]=dict(pass_=False,shapes=[list(actual.shape),list(claimed.shape)]);return
        finite=np.isfinite(actual).all() and np.isfinite(claimed).all()
        error=float(np.max(np.abs(actual-claimed))) if actual.size else 0.
        comparisons[name]=dict(pass_=bool(finite and error<=tolerance),maximum_absolute_error=error,shape=list(actual.shape))
    require('protocol_hash',sha(a.protocol)==source['protocol_sha256'])
    require('manifest_hash',sha(a.manifest)==p['inputs']['research/outputs/course_p1p2/manifest.json'])
    require('metadata_blob_hash',sha(a.inputs/'metadata.json.gz')==source['metadata_sha256'])
    require('summary_input_receipt_hash',sha(a.inputs/'receipt.json')==producer['input_receipt_sha256'])
    require('source_seal_consistent',source['source_seal']==producer['source_seal'])
    for filename,value in read(a.results/'files.json').items(): require('result_hash:'+filename,sha(a.results/filename)==value)
    raw=json.loads(gzip.decompress((a.inputs/'metadata.json.gz').read_bytes()))
    require('metadata_record_count',len(raw)==p['compute']['metadata_files_expected'])
    rows={(r['metadata']['configuration'],r['metadata']['image']):r['metadata'] for r in raw}
    require('metadata_unique_keys',len(rows)==len(raw))
    require('metadata_path_inventory',set(r['path'] for r in raw)==set(source['files']))
    claims={key:np.load(a.results/(key+'.npz'),allow_pickle=False) for key in ('expected','deployments','bootstrap')}
    saved_orders=read(a.results/'calibration_orders.json');saved_ids=read(a.results/'test_ids.json')
    modes=('deterministic','smoothed');alphas=(p['primary_alpha'],p['diagnostic_alpha'])
    regimes=['free']+[str(b) for b in p['budgets']]
    C,S,R=len(p['classes']),len(p['seeds']),p['calibration']['repeats']
    expected={};deployments={f'{alpha}_{mo}':np.zeros((4,C,S,R,2,2)) for alpha in alphas for mo in modes}
    labels={};identities={};details=[];equal_n=[];invariants=[]
    rng=np.random.default_rng(p['calibration']['random_seed'])
    for c,cls in enumerate(p['classes']):
        cal_ids=sorted(s['image'] for s in manifest['samples'] if s['class_name']==cls and s['role']=='calibration')
        test=sorted((s for s in manifest['samples'] if s['class_name']==cls and s['role']=='test'),key=lambda r:r['image'])
        query_ids=[s['image'] for s in test];y=np.array([s['label'] for s in test],dtype=bool)
        labels[cls]=y;identities[cls]=query_ids
        require('class_source_counts:'+cls,len(cal_ids)==100 and len(set(cal_ids+query_ids))==len(cal_ids)+len(query_ids))
        require('all_calibration_normal:'+cls,all(s['label']==0 for s in manifest['samples'] if s['image'] in cal_ids))
        compare('test_ids:'+cls,dict(images=query_ids,labels=y.astype(int).tolist()),saved_ids[cls],0)
        perms=np.array([rng.permutation(len(cal_ids)) for _ in range(R)])
        compare('calibration_ids:'+cls,cal_ids,saved_orders[cls]['ids'],0)
        array_compare('calibration_permutations:'+cls,perms,np.asarray(saved_orders[cls]['permutations']),0)
        for alpha in alphas:
            for mo in modes: expected[f'{alpha}_{mo}_{cls}']=np.zeros((4,S,2,len(test)))
        method_cache={}
        for s,seed in enumerate(p['seeds']):
            refs=manifest['classes'][cls]['references'][str(seed)]['4']
            require(f'reference_disjoint:{cls}:{seed}',len(refs)==len(set(refs))==4 and not set(refs)&set(cal_ids+query_ids))
            for method_idx,method in enumerate(('AD','AC')):
                config=p['methods'][method]['config'].format(seed=seed)
                for image,role in [(im,'calibration') for im in cal_ids]+[(im,'test') for im in query_ids]:
                    meta=rows[config,image]
                    require('identity:'+config+':'+image,meta['image']==image and meta['role']==role and meta['class_name']==cls and meta['configuration']==config)
                    require('target_support:'+config+':'+image,meta['extra']['reference_ids']==refs if method=='AD' else meta['extra']['target_references']==0)
                cal=np.array([rows[config,im]['score'] for im in cal_ids],float)
                query=np.array([rows[config,im]['score'] for im in query_ids],float)
                require('finite_scores:'+cls+':'+config,np.isfinite(cal).all() and np.isfinite(query).all())
                invariants.append(dict(class_name=cls,seed=seed,method=method,auroc=pair_auc(y,query),
                    query_ties_with_calibration=int(np.any(cal[:,None]==query[None,:],axis=0).sum()),test_images=len(query)))
                if config not in method_cache:
                    # Independently reconstruct all 500 nested deployments at once.
                    g=np.cumsum((cal[:,None]>query[None,:])[perms],axis=1,dtype=np.int16)
                    e=np.cumsum((cal[:,None]==query[None,:])[perms],axis=1,dtype=np.int16)
                    method_cache[config]=(g,e)
                g,e=method_cache[config]
                for alpha in alphas:
                    den=10 if alpha==.1 else 20
                    for mo in modes:
                        smooth=mo=='smoothed'
                        for ri,reg in enumerate(regimes):
                            n=100 if reg=='free' else int(reg)-p['methods'][method]['K']
                            prob=expectation(cal,query,n,den,smooth)
                            expected[f'{alpha}_{mo}_{cls}'][ri,s,method_idx]=prob
                            ng,ne=g[:,n-1,:],e[:,n-1,:]
                            alarm=np.minimum(1.,np.maximum(0.,(n+1-den*ng)/(den*(ne+1)))) if smooth else (den*(1+ng+ne)<=n+1).astype(float)
                            vals=np.stack([alarm[:,~y].mean(1),alarm[:,y].mean(1)],axis=1)
                            deployments[f'{alpha}_{mo}'][ri,c,s,:,method_idx,:]=vals
                            if n==100:
                                require(f'full_pool_replication:{cls}:{config}:{alpha}:{mo}',np.all(vals==vals[:1]))
                                array_compare(f'full_pool_expectation:{cls}:{config}:{alpha}:{mo}',prob,alarm[0])
                            details.append(dict(alpha=alpha,mode=mo,regime=reg,class_name=cls,seed=seed,method=method,
                                K=p['methods'][method]['K'],n=n,total_normal_budget=n+p['methods'][method]['K'],
                                expected_fpr=float(prob[~y].mean()),expected_tpr=float(prob[y].mean()),
                                deployment_fpr_q05_q50_q95=[order_quantile(vals[:,0],q) for q in (.05,.5,.95)],
                                deployment_tpr_q05_q50_q95=[order_quantile(vals[:,1],q) for q in (.05,.5,.95)],
                                empirical_fraction_fpr_above_alpha=float((vals[:,0]>alpha).mean()),
                                first_deployment_fp_wilson95=binary_wilson(int(alarm[0,~y].sum()),int((~y).sum())) if not smooth else None,
                                deterministic_resolution_floor=1/(n+1)))
                        if method=='AC':
                            for b in p['budgets']:
                                prob=expectation(cal,query,b-4,den,smooth)
                                equal_n.append(dict(alpha=alpha,mode=mo,class_name=cls,seed=seed,budget=b,n=b-4,
                                    expected_fpr=float(prob[~y].mean()),expected_tpr=float(prob[y].mean())))
        print('AUDITED_CLASS',cls,flush=True)
    compare('detail_cells',details,read(a.results/'cells.json'))
    compare('equal_calibration_n_control',equal_n,read(a.results/'equal_calibration_control.json'))
    compare('auc_and_tie_invariants',invariants,read(a.results/'auroc_invariants.json'))
    require('expected_array_inventory',set(expected)==set(claims['expected'].files))
    for key,value in expected.items(): array_compare('exact_probability:'+key,value,claims['expected'][key])
    for key,value in deployments.items(): array_compare('all_deployments:'+key,value,claims['deployments'][key])
    points={};stability={}
    for alpha in alphas:
        points[str(alpha)]={}
        for mo in modes:
            points[str(alpha)][mo]={}
            for ri,reg in enumerate(regimes):
                rates=np.zeros((C,S,2,2))
                for c,cls in enumerate(p['classes']):
                    for s in range(S):
                        for method in range(2):
                            prob=expected[f'{alpha}_{mo}_{cls}'][ri,s,method]
                            rates[c,s,method]=[prob[~labels[cls]].mean(),prob[labels[cls]].mean()]
                avg=rates.mean(axis=1).mean(axis=0)
                points[str(alpha)][mo][reg]=dict(fpr=avg[:,0].tolist(),tpr=avg[:,1].tolist(),
                    fpr_gap=float(avg[0,0]-avg[1,0]),tpr_gap=float(avg[0,1]-avg[1,1]),
                    class_fpr_max=rates.mean(1)[:,:,0].max(0).tolist(),
                    class_tpr_gaps=(rates[:,:,0,1].mean(1)-rates[:,:,1,1].mean(1)).tolist(),
                    seed_tpr_gaps=(rates[:,:,0,1]-rates[:,:,1,1]).mean(0).tolist())
            if alpha==p['primary_alpha']:
                dep=deployments[f'{alpha}_{mo}'][:,:,:,:,:,1].mean(2).mean(1)
                differences=dep[:,:,0]-dep[:,:,1]
                stability[mo]={reg:float(np.logical_or((differences[0]>0)&(differences[i]<0),(differences[0]<0)&(differences[i]>0)).mean()) for i,reg in enumerate(regimes) if i}
    compare('primary_point',points[str(p['primary_alpha'])],producer['point'])
    compare('alpha05_diagnostic',points[str(p['diagnostic_alpha'])],producer['diagnostic_alpha05'])
    compare('deployment_reversal_fraction',stability,producer['deployment_reversal_fraction'])
    # Average references before resampling; use histogram weights for independent axes.
    per_image={cls:np.stack([expected[f'{p["primary_alpha"]}_{mo}_{cls}'].mean(1) for mo in modes]) for cls in p['classes']}
    brng=np.random.default_rng(p['bootstrap']['seed']);B=p['bootstrap']['draws']
    gaps=np.zeros((B,2,4));fprs=np.zeros((B,2,4,2))
    for iteration in range(B):
        for cls in p['classes']:
            normal=np.flatnonzero(~labels[cls]);anomaly=np.flatnonzero(labels[cls]);T=len(labels[cls])
            ni=brng.choice(normal,len(normal),replace=True);ai=brng.choice(anomaly,len(anomaly),replace=True)
            nw=np.bincount(ni,minlength=T)/len(ni);aw=np.bincount(ai,minlength=T)/len(ai)
            tpr=np.einsum('rgmt,t->rgm',per_image[cls],aw)
            gaps[iteration]+=(tpr[:,:,0]-tpr[:,:,1])/C
            fprs[iteration]+=np.einsum('rgmt,t->rgm',per_image[cls],nw)/C
    array_compare('all_paired_bootstrap_gaps',gaps,claims['bootstrap']['gaps'])
    array_compare('all_paired_bootstrap_fpr',fprs,claims['bootstrap']['macro_fpr'])
    tail=.05/(len(modes)*len(regimes))/2
    ci={mo:{reg:[order_quantile(gaps[:,mi,ri],tail),order_quantile(gaps[:,mi,ri],1-tail)] for ri,reg in enumerate(regimes)} for mi,mo in enumerate(modes)}
    fpr_ci={mo:{reg:[[order_quantile(fprs[:,mi,ri,m],q) for q in (.025,.975)] for m in range(2)] for ri,reg in enumerate(regimes)} for mi,mo in enumerate(modes)}
    compare('simultaneous_ci',ci,producer['simultaneous_ci'])
    compare('descriptive_fpr_ci95',fpr_ci,producer['descriptive_fpr_ci95'])
    pre=read(a.results/'preflight.json')
    require('preflight_binds_input',pre['input_receipt_sha256']==sha(a.inputs/'receipt.json') and pre['input_metadata_sha256']==source['metadata_sha256'])
    engineering=dict(preflight=pre['status']=='PREFLIGHT_PASS',complete=len(details)==C*S*2*2*2*4,
                     ac_seed_invariance=all(np.array_equal(v[:,:,1],np.repeat(v[:,:1,1],S,axis=1)) for v in expected.values()),
                     full_pool_parity=all(v for k,v in checks.items() if k.startswith('full_pool_replication:')),
                     wall_budget=producer['wall_seconds']<=p['compute']['max_cpu_wall_seconds'])
    support=dict(normal_test=all(int((~y).sum())>=p['gates']['min_normal_test_per_class'] for y in labels.values()),
                 anomaly_test=all(int(y.sum())>=p['gates']['min_anomaly_test_per_class'] for y in labels.values()),calibration_pool=True)
    compare('engineering',engineering,producer['engineering']);compare('support',support,producer['support'])
    decision=classify(engineering,support,points[str(p['primary_alpha'])],ci,stability,p)
    for name,value in decision.items(): compare('decision:'+name,value,producer[name])
    result=dict(audit_status='PASS' if all(checks.values()) and all(v['pass_'] for v in comparisons.values()) else 'FAIL',
                audit_script_sha256=sha(Path(__file__)),producer_imports=False,gpu_used=False,raw_images_or_gt_masks_read=False,
                integrity_checks_passed=sum(checks.values()),comparisons=comparisons,independent_decision=decision,
                independent_point=points[str(p['primary_alpha'])],simultaneous_ci=ci,deployment_reversal_fraction=stability,
                inputs=dict(protocol=dict(path=str(a.protocol),sha256=sha(a.protocol)),manifest=dict(path=str(a.manifest),sha256=sha(a.manifest)),
                            metadata=dict(path=str(a.inputs/'metadata.json.gz'),sha256=sha(a.inputs/'metadata.json.gz')),
                            producer_summary=dict(path=str(a.results/'summary.json'),sha256=sha(a.results/'summary.json'))),
                limitations=['Conditions on existing metadata and frozen source identities; no model inference was independently reproduced.',
                             'Original raw JSON per-file hashes are inventoried in the export receipt; this audit verifies the exported blob, not unavailable original JSON formatting bytes.',
                             'No new calibration population, reference population, acquisition group or class inference.'],
                elapsed_seconds=time.monotonic()-start)
    a.output.mkdir(parents=True,exist_ok=True)
    write(a.output/'independent_receipt.json',result)
    np.savez_compressed(a.output/'independent_bootstrap.npz',gaps=gaps,macro_fpr=fprs)
    print(json.dumps(dict(audit_status=result['audit_status'],decision=decision['status'],
                         checks=result['integrity_checks_passed'],max_error=max(v.get('maximum_absolute_error',0) for v in comparisons.values()),
                         receipt=str(a.output/'independent_receipt.json')),indent=2))
    return 0 if result['audit_status']=='PASS' else 1


def self_test():
    for N,n,den in ((11,9,10),(12,10,10),(21,19,20)):
        cal=np.arange(N)//2;query=np.arange(-.5,N/2+1,.5)
        reference=[]
        for ix in itertools.combinations(range(N),n):
            rank=((n+1)*(den-1)+den-1)//den
            threshold=np.sort(cal[list(ix)])[rank-1]
            reference.append(query>threshold)
        np.testing.assert_allclose(expectation(cal,query,n,den,False),np.mean(reference,axis=0),atol=1e-14)
    cal=np.array([0,1,1,2,3,3]);query=np.array([-.5,0,1,1.5,3,4])
    for n in (1,3,5,6):
        observed=[]
        for ix in itertools.combinations(range(6),n):
            sub=cal[list(ix)];g=(sub[:,None]>query).sum(0);e=(sub[:,None]==query).sum(0)
            observed.append(np.clip(((n+1)/10-g)/(e+1),0,1))
        np.testing.assert_allclose(expectation(cal,query,n,10,True),np.mean(observed,axis=0),atol=1e-14)
    assert probability(100,20,0,100,10,True)==.1
    assert order_quantile([0,1,2,3],.25)==.75
    assert pair_auc(np.array([False,True]),np.array([1.,1.]))==.5
    print('INDEPENDENT_COMBINATORIAL_SELF_TEST_PASS')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--inputs',type=Path);ap.add_argument('--results',type=Path)
    ap.add_argument('--protocol',type=Path);ap.add_argument('--manifest',type=Path)
    ap.add_argument('--output',type=Path,default=Path(__file__).parent)
    ap.add_argument('--self-test',action='store_true');args=ap.parse_args()
    if args.self_test: self_test()
    else:
        if any(getattr(args,k) is None for k in ('inputs','results','protocol','manifest')):
            ap.error('--inputs --results --protocol --manifest are required')
        sys.exit(main(args))
