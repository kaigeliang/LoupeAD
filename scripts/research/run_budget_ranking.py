"""One-shot CPU budget screen: export sealed metadata, check identity, evaluate.

export --source <original project> --output <fresh input directory>
check/evaluate --input <export directory> --output <fresh run directory>
No model, source images or pixel masks are loaded. Do not tune after evaluation.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
PROTOCOL = ROOT/'research/outputs/budget_ranking_v1/protocol.json'


def read(path): return json.loads(path.read_text())
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
def seal():
    return {str(p.relative_to(ROOT)): sha(p) for p in (
        PROTOCOL, Path(__file__), ROOT/'research/diagnostics/budget_ranking.py')}
def pinned(p, root=ROOT):
    for name, digest in p['inputs'].items():
        assert sha(root/name) == digest, name


def export(a, p):
    pinned(p); pinned(p, a.source)
    assert not a.output.exists(), 'Fresh export required'
    m = read(ROOT/'research/outputs/course_p1p2/manifest.json')
    records, hashes = [], {}
    configs = ['ac_common448']+[f'ad_common448_k4_s{s}' for s in p['seeds']]
    run = a.source/'runs/course_p1p2_v1'
    for family in ('ad', 'ac'):
        name = family+'_common448_complete.json'
        assert sha(run/name) == sha(ROOT/'research/outputs/course_p1p2/execution'/name)
    for config in configs:
        for sample in m['samples']:
            if sample['role'] not in ('calibration', 'test'): continue
            key = hashlib.sha256(sample['image'].encode()).hexdigest()[:20]
            path = run/'predictions'/config/sample['class_name']/(key+'.json')
            raw = path.read_bytes(); meta = json.loads(raw)
            assert all(meta[k] == sample[k] for k in ('image', 'role', 'class_name'))
            assert meta['configuration'] == config
            relative = str(path.relative_to(run))
            hashes[relative] = hashlib.sha256(raw).hexdigest()
            records.append(dict(path=relative, metadata=meta))
    assert len(records) == p['compute']['metadata_files_expected']
    blob = gzip.compress(json.dumps(records, separators=(',', ':')).encode(), mtime=0)
    assert len(blob) <= p['compute']['inputs_max_bytes']
    a.output.mkdir(parents=True)
    (a.output/'metadata.json.gz').write_bytes(blob)
    save(a.output/'receipt.json', dict(status='EXPORTED', source_project=str(a.source),
         records=len(records), metadata_sha256=sha(a.output/'metadata.json.gz'), files=hashes,
         protocol_sha256=sha(PROTOCOL), source_seal=seal(), new_gpu_forwards=0,
         labels_source='pinned existing manifest; metadata contains no masks',
         historical_byte_identity='Current raw JSON hashes sealed; old aggregate metric parity checked downstream, no claim of old per-file hash continuity'))
    print('EXPORTED', len(records))


def load(a, p):
    pinned(p)
    receipt = read(a.input/'receipt.json')
    assert receipt['source_seal'] == seal(), 'Frozen code changed'
    assert receipt['metadata_sha256'] == sha(a.input/'metadata.json.gz')
    rows = json.loads(gzip.decompress((a.input/'metadata.json.gz').read_bytes()))
    assert len(rows) == p['compute']['metadata_files_expected']
    return {(r['metadata']['configuration'], r['metadata']['image']): r['metadata'] for r in rows}


def check(a, p):
    import numpy as np
    from research.diagnostics.budget_ranking import auc, observed
    rows = load(a, p)
    m = read(ROOT/'research/outputs/course_p1p2/manifest.json')
    historical = read(ROOT/'research/outputs/course_p1p2/metrics_by_class.json')
    duplicate = read(ROOT/'research/outputs/course_p1p2/duplicate_audit.json')
    assert duplicate['cross_role_duplicate_groups'] == 0
    identity_checks = 0; error = 0.; counts = {}
    for cls in p['classes']:
        cal = sorted(s['image'] for s in m['samples'] if s['class_name']==cls and s['role']=='calibration')
        test = sorted((s for s in m['samples'] if s['class_name']==cls and s['role']=='test'), key=lambda s:s['image'])
        assert len(cal) == 100 and all(s['label']==0 for s in m['samples'] if s['image'] in cal)
        y = np.array([s['label'] for s in test], bool)
        assert (~y).sum() >= 50 and y.sum() >= 100
        for seed in p['seeds']:
            refs = m['classes'][cls]['references'][str(seed)]['4']
            assert len(refs) == len(set(refs)) == 4
            assert not set(refs)&(set(cal)|{s['image'] for s in test})
            assert all(next(s for s in m['samples'] if s['image']==im)['label']==0 for im in refs)
        for config in ['ac_common448']+[f'ad_common448_k4_s{s}' for s in p['seeds']]:
            cs = np.array([rows[config, im]['score'] for im in cal])
            ts = np.array([rows[config, s['image']]['score'] for s in test])
            assert np.isfinite(cs).all() and np.isfinite(ts).all()
            for im, role in [(x,'calibration') for x in cal]+[(s['image'],'test') for s in test]:
                meta = rows[config, im]
                assert meta['role']==role and meta['class_name']==cls and meta['configuration']==config
                if config.startswith('ad_'):
                    seed=config.rsplit('_s',1)[1]
                    assert meta['extra']['reference_ids']==m['classes'][cls]['references'][seed]['4']
                else:
                    assert meta['extra']['target_references']==0
                identity_checks += 1
            old = historical[config][cls]
            pred = observed(cs, ts, .05)
            values = {'image_auroc':auc(y,ts), 'threshold':float(np.sort(cs)[95]),
                      'fpr':float(pred[~y].mean()), 'recall':float(pred[y].mean())}
            for k, value in values.items():
                e = abs(value-old[k]); error = max(error,e)
                assert e<=1e-10, (config,cls,k,e)
        counts[cls] = dict(calibration=100, test_normal=int((~y).sum()), test_anomaly=int(y.sum()))
    return dict(status='PREFLIGHT_PASS', source_seal=seal(), input_receipt_sha256=sha(a.input/'receipt.json'),
                input_metadata_sha256=sha(a.input/'metadata.json.gz'), identity_checks=identity_checks,
                historical_metrics_max_error=error, class_counts=counts,
                original_duplicate_audit='zero exact-byte cross-role duplicates; physical grouping unknown',
                reused_source_images_or_maps=False, new_gpu_forwards=0)


def evaluate(a, p):
    import numpy as np
    from research.diagnostics.budget_ranking import integrated, observed, auc, wilson, decide
    start = time.monotonic()
    assert not a.output.exists(), 'Fresh output; no automatic rerun'
    pre = check(a,p)
    rows = load(a,p); m = read(ROOT/'research/outputs/course_p1p2/manifest.json')
    a.output.mkdir(parents=True); save(a.output/'preflight.json',pre)
    rng = np.random.default_rng(p['calibration']['random_seed'])
    C,S,R = len(p['classes']),len(p['seeds']),p['calibration']['repeats']
    regimes = ['free']+[str(x) for x in p['budgets']]
    modes = ['deterministic','smoothed']; alphas = [p['primary_alpha'],p['diagnostic_alpha']]
    # Keys alpha/mode/class; each value shape regimes,seeds,methods,test_images.
    expected, labels, ids = {}, {}, {}
    deployments = {str(alpha): {mode:np.zeros((4,C,S,R,2,2)) for mode in modes} for alpha in alphas}
    details, equal_n, invariants, calibration_orders = [], [], [], {}
    for ci,cls in enumerate(p['classes']):
        cal = sorted(s['image'] for s in m['samples'] if s['class_name']==cls and s['role']=='calibration')
        test = sorted((s for s in m['samples'] if s['class_name']==cls and s['role']=='test'),key=lambda s:s['image'])
        y = np.array([s['label'] for s in test], bool); labels[cls]=y;ids[cls]=[s['image'] for s in test]
        perms = np.array([rng.permutation(100) for _ in range(R)])
        calibration_orders[cls] = dict(ids=cal, permutations=perms.tolist())
        for alpha in alphas:
            for mode in modes: expected[str(alpha),mode,cls]=np.zeros((4,S,2,len(test)))
        for si,seed in enumerate(p['seeds']):
            for mi,method in enumerate(('AD','AC')):
                config=p['methods'][method]['config'].format(seed=seed)
                cs=np.array([rows[config,im]['score'] for im in cal]); ts=np.array([rows[config,im]['score'] for im in ids[cls]])
                invariants.append(dict(class_name=cls,seed=seed,method=method,auroc=auc(y,ts),
                    query_ties_with_calibration=int(np.any(cs[:,None]==ts[None,:],axis=0).sum()),test_images=len(ts)))
                for ai,alpha in enumerate(alphas):
                    for mode in modes:
                        smooth=mode=='smoothed'
                        for gi,regime in enumerate(regimes):
                            n=100 if regime=='free' else int(regime)-p['methods'][method]['K']
                            prob=integrated(cs,ts,n,alpha,smooth)
                            expected[str(alpha),mode,cls][gi,si,mi]=prob
                            if n==100: assert np.max(np.abs(prob-observed(cs,ts,alpha,smooth)))<1e-12
                            vals=[]
                            active_perms = perms[:1] if n==100 else perms
                            for ri,perm in enumerate(active_perms):
                                pr=observed(cs[perm[:n]],ts,alpha,smooth)
                                fpr,tpr=float(pr[~y].mean()),float(pr[y].mean())
                                deployments[str(alpha)][mode][gi,ci,si,ri,mi]=[fpr,tpr]
                                vals.append([fpr,tpr])
                            vals=np.array(vals)
                            if n==100:
                                vals=np.repeat(vals,R,axis=0)
                                deployments[str(alpha)][mode][gi,ci,si,:,mi,:]=vals
                            details.append(dict(alpha=alpha,mode=mode,regime=regime,class_name=cls,seed=seed,method=method,
                                K=p['methods'][method]['K'],n=n,total_normal_budget=n+p['methods'][method]['K'],
                                expected_fpr=float(prob[~y].mean()),expected_tpr=float(prob[y].mean()),
                                deployment_fpr_q05_q50_q95=np.quantile(vals[:,0],[.05,.5,.95]).tolist(),
                                deployment_tpr_q05_q50_q95=np.quantile(vals[:,1],[.05,.5,.95]).tolist(),
                                empirical_fraction_fpr_above_alpha=float((vals[:,0]>alpha).mean()),
                                first_deployment_fp_wilson95=wilson(int(round(vals[0,0]*(~y).sum())),int((~y).sum())) if not smooth else None,
                                deterministic_resolution_floor=1/(n+1)))
                        if method=='AC':
                            for budget in p['budgets']:
                                pr=integrated(cs,ts,budget-4,alpha,smooth)
                                equal_n.append(dict(alpha=alpha,mode=mode,class_name=cls,seed=seed,budget=budget,n=budget-4,
                                    expected_fpr=float(pr[~y].mean()),expected_tpr=float(pr[y].mean())))
        print('CLASS_COMPLETE',cls,flush=True)
    assert all(np.array_equal(expected[str(a),mo,c][:,:,1],np.repeat(expected[str(a),mo,c][:,:1,1],S,axis=1))
               for a in alphas for mo in modes for c in p['classes']), 'AC seed pseudo-replication mismatch'
    summaries={}; diagnostic={}; stability={}
    for alpha in alphas:
        target={}
        for mode in modes:
            target[mode]={}
            for gi,regime in enumerate(regimes):
                rates=np.array([[[expected[str(alpha),mode,cls][gi,si,mi][labels[cls]==label].mean()
                    for label in (False,True)] for mi in (0,1)] for cls in p['classes'] for si in range(S)]).reshape(C,S,2,2)
                macro=rates.mean(axis=(0,1)); class_gap=np.diff(rates[:,:,:,1].mean(1),axis=1).ravel()*-1
                seed_gap=(rates[:,:,0,1]-rates[:,:,1,1]).mean(0)
                target[mode][regime]=dict(fpr=macro[:,0].tolist(),tpr=macro[:,1].tolist(),fpr_gap=float(macro[0,0]-macro[1,0]),
                    tpr_gap=float(macro[0,1]-macro[1,1]),class_fpr_max=rates[:,:,:,0].mean(1).max(0).tolist(),
                    class_tpr_gaps=class_gap.tolist(),seed_tpr_gaps=seed_gap.tolist())
            if alpha==p['primary_alpha']:
                dep=deployments[str(alpha)][mode][:,:,:,:,:,1].mean(axis=(1,2)) # regime,repeat,method
                gap=dep[:,:,0]-dep[:,:,1]
                stability[mode]={b:float((gap[0]*gap[gi]<0).mean()) for gi,b in enumerate(regimes) if gi}
        if alpha==p['primary_alpha']: summaries=target
        else: diagnostic=target
    brng=np.random.default_rng(p['bootstrap']['seed']); boot=np.zeros((p['bootstrap']['draws'],2,4))
    fpr_boot=np.zeros((len(boot),2,4,2))
    for bi in range(len(boot)):
        for cls in p['classes']:
            # Draw both labels for identical source-cluster convention; TPR uses anomaly indices.
            ni=brng.choice(np.flatnonzero(~labels[cls]),int((~labels[cls]).sum()),replace=True)
            ai=brng.choice(np.flatnonzero(labels[cls]),int(labels[cls].sum()),replace=True)
            for mi,mode in enumerate(modes):
                ar=expected[str(p['primary_alpha']),mode,cls][:,:,:,ai].mean(-1).mean(1)
                boot[bi,mi]+=(ar[:,0]-ar[:,1])/C
                fpr_boot[bi,mi]+=expected[str(p['primary_alpha']),mode,cls][:,:,:,ni].mean(-1).mean(1)/C
        if time.monotonic()-start>p['compute']['max_cpu_wall_seconds']: raise RuntimeError('CPU budget exceeded')
    q=.05/8/2
    intervals={mode:{regime:np.quantile(boot[:,mi,gi],[q,1-q]).tolist() for gi,regime in enumerate(regimes)} for mi,mode in enumerate(modes)}
    engineering=dict(preflight=pre['status']=='PREFLIGHT_PASS',complete=len(details)==C*S*2*2*2*4,
        ac_seed_invariance=True,full_pool_parity=True,wall_budget=time.monotonic()-start<=p['compute']['max_cpu_wall_seconds'])
    support=dict(normal_test=all(int((~y).sum())>=50 for y in labels.values()),anomaly_test=all(int(y.sum())>=100 for y in labels.values()),calibration_pool=True)
    decision=decide(engineering,support,summaries,intervals,stability,p)
    fpr_ci={mode:{regime:np.quantile(fpr_boot[:,mi,gi],[.025,.975],axis=0).T.tolist() for gi,regime in enumerate(regimes)} for mi,mode in enumerate(modes)}
    result=dict(**decision,point=summaries,simultaneous_ci=intervals,descriptive_fpr_ci95=fpr_ci,deployment_reversal_fraction=stability,
                diagnostic_alpha05=diagnostic,engineering=engineering,support=support,source_seal=seal(),
                input_receipt_sha256=sha(a.input/'receipt.json'),wall_seconds=time.monotonic()-start,
                new_gpu_forwards=0,bootstrap_scope=p['bootstrap']['conditional'],limitations=p['limitations'])
    arrays={f'{alpha}_{mode}_{cls}':v for (alpha,mode,cls),v in expected.items()}
    np.savez_compressed(a.output/'expected.npz',**arrays)
    np.savez_compressed(a.output/'bootstrap.npz',gaps=boot,macro_fpr=fpr_boot)
    np.savez_compressed(a.output/'deployments.npz',**{f'{a}_{mo}':v for a,modes_ in deployments.items() for mo,v in modes_.items()})
    save(a.output/'test_ids.json',{c:dict(images=ids[c],labels=labels[c].astype(int).tolist()) for c in p['classes']})
    save(a.output/'calibration_orders.json',calibration_orders)
    save(a.output/'cells.json',details);save(a.output/'equal_calibration_control.json',equal_n);save(a.output/'auroc_invariants.json',invariants)
    save(a.output/'summary.json',result)
    save(a.output/'files.json',{f.name:sha(f) for f in sorted(a.output.iterdir()) if f.is_file()})
    print(json.dumps({k:result[k] for k in ('status','point','simultaneous_ci','deployment_reversal_fraction')},ensure_ascii=False))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=['export','check','evaluate']);ap.add_argument('--source',type=Path)
    ap.add_argument('--input',type=Path);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();p=read(PROTOCOL)
    if a.stage=='export': export(a,p)
    elif a.stage=='check':
        assert not a.output.exists();save(a.output,check(a,p));print('PREFLIGHT_PASS')
    else: evaluate(a,p)


if __name__=='__main__':main()
