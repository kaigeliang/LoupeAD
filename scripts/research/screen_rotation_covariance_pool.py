"""Normal-only covariance pooling of sealed rotation scores; zero encoder forwards."""
import argparse, hashlib, itertools, json, os, time
from collections import defaultdict
from pathlib import Path
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[name]='2'

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()

def simplex_minimum(matrix):
    import numpy as np
    a=np.asarray(matrix,dtype=np.float64); best=None
    subsets=sorted(s for n in range(1,5) for s in itertools.combinations(range(4),n))
    for subset in subsets:
            n=len(subset)
            v=np.linalg.solve(a[np.ix_(subset,subset)],np.ones(n)); den=float(v.sum())
            if den<=0: continue
            v=v/den
            if np.any(v < -1e-12): continue
            v=np.maximum(v,0); v=v/v.sum(); u=np.zeros(4); u[list(subset)]=v
            objective=float(u@a@u)
            if best is None or objective<best[0]: best=(objective,subset,u)
    if best is None: raise ValueError('NO_SIMPLEX_SOLUTION')
    obj,subset,u=best; grad=a@u
    # For minimum over simplex: active gradient=obj, inactive gradient>=obj.
    active=np.flatnonzero(u>1e-12); inactive=np.flatnonzero(u<=1e-12)
    kkt={'active_residual':float(np.max(np.abs(grad[active]-obj))),
         'inactive_violation':float(max(0.,np.max(obj-grad[inactive]))) if len(inactive) else 0.,
         'sum_error':float(abs(u.sum()-1)), 'minimum_u':float(u.min())}
    return u,{'subset':list(subset),'objective':obj,'kkt':kkt}

def fit_parameters(x):
    import numpy as np
    x=np.asarray(x,dtype=np.float64)
    if x.shape!=(16,4) or not np.isfinite(x).all(): raise ValueError('BAD_FIT_MATRIX')
    cov=np.cov(x,rowvar=False,ddof=1); ridge=max(float(np.trace(cov)/4)*1e-8,1e-12)
    shrink=.5*cov+.5*np.diag(np.diag(cov))+ridge*np.eye(4)
    diag=np.diag(np.diag(cov))+ridge*np.eye(4)
    u,ud=simplex_minimum(shrink); du,dd=simplex_minimum(diag)
    w=.125+.5*u; dw=.125+.5*du
    med=np.median(x,axis=0); iqr=np.percentile(x,75,axis=0)-np.percentile(x,25,axis=0)
    if np.any(iqr<=0) or not np.isfinite(iqr).all(): raise ValueError('INVALID_VIEW_IQR')
    if not np.isclose(w.sum(),1,atol=1e-12) or w.min()<.125-1e-12: raise ValueError('INVALID_WEIGHT')
    return {'covariance':cov.tolist(),'shrunken_covariance':shrink.tolist(),'diagonal_covariance':diag.tolist(),'ridge':ridge,
            'weights':w.tolist(),'diag_weights':dw.tolist(),'cyclic_weights':np.roll(w,1).tolist(),
            'u':u.tolist(),'diag_u':du.tolist(),'covariance_solution':ud,'diag_solution':dd,'view_median':med.tolist(),'view_iqr':iqr.tolist()}

def scores(x,p):
    import numpy as np
    x=np.asarray(x,dtype=np.float64)
    # Uniform uses same sum order as sealed rotation score rather than BLAS dot.
    return {'uniformmean':float(sum(float(z) for z in x)/4),
            'covariance':float(x@p['weights']), 'diagvariance':float(x@p['diag_weights']),
            'cyclicweights':float(x@p['cyclic_weights']),
            'uniformz':float(np.mean((x-np.asarray(p['view_median']))/np.asarray(p['view_iqr'])))}

def self_test():
    import numpy as np
    d=np.diag([1.,2.,4.,8.]); u,info=simplex_minimum(d); expected=1/np.diag(d); expected/=expected.sum()
    assert np.allclose(u,expected) and info['kkt']['inactive_violation']<1e-12
    a=np.array([[1.,2.,0.,0.],[2.,5.,0.,0.],[0.,0.,4.,0.],[0.,0.,0.,4.]])
    u,info=simplex_minimum(a); assert u[1]==0 and info['kkt']['inactive_violation']<1e-12
    rng=np.random.default_rng(9); fit=rng.normal(size=(16,4)); p=fit_parameters(fit)
    assert min(p['weights'])>=.125 and np.isclose(sum(p['weights']),1)
    print('PASS diagonal optimum, boundary KKT and lower bounds; no model')

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--protocol'); ap.add_argument('--output'); ap.add_argument('--self-test',action='store_true'); a=ap.parse_args()
    if a.self_test: self_test(); return
    if not a.protocol or not a.output: ap.error('--protocol and --output required')
    import numpy as np
    from sklearn.metrics import roc_auc_score, average_precision_score
    start=time.monotonic(); pp=Path(a.protocol); p=json.loads(pp.read_text()); out=Path(a.output)
    if out.exists(): raise ValueError('OUTPUT_ALREADY_EXISTS')
    if p['status']!='FROZEN' or p['script_sha256']!=sha(__file__) or p['wall_seconds_cap']!=180: raise ValueError('PROTOCOL_MISMATCH')
    for k,v in p['sources'].items():
        if sha(v['path'])!=v['sha256']: raise ValueError('SOURCE_HASH_MISMATCH: '+k)
    normal=json.loads(Path(p['sources']['normal_protocol']['path']).read_text())
    if normal['status']!='FROZEN': raise ValueError('NORMAL_PROTOCOL_NOT_FROZEN')
    for k,v in normal['sources'].items():
        if sha(v['path'])!=v['sha256']: raise ValueError('NORMAL_SOURCE_HASH_MISMATCH: '+k)
    selection=json.loads(Path(normal['sources']['selection']['path']).read_text())
    prepared=json.loads(Path(normal['sources']['prepared_files']['path']).read_text())
    if prepared['selection_sha256']!=normal['sources']['selection']['sha256']: raise ValueError('PREPARED_SELECTION_MISMATCH')
    classes=['capsules','cashew','macaroni1','pcb1']; seeds=[17,29,43]
    if normal['classes']!=classes or normal['seeds']!=seeds or normal['split']!='sha256_path_utf8_hex_ascending_first16_fit_last16_cal': raise ValueError('COHORT_MISMATCH')
    sample_index=defaultdict(list)
    for x in selection['samples']: sample_index[x['image']].append(x)
    roles={}; labels={}; expected=set()
    for c in classes:
        item=selection['classes'][c]; cal=item['calibration']; qn=item['queries']['normal']; qa=item['queries']['anomaly']
        if len(cal)!=32 or len(qn)!=12 or len(qa)!=12 or len(set(cal+qn+qa))!=56: raise ValueError('COHORT_SIZE')
        ordered=sorted(cal,key=lambda x:hashlib.sha256(x.encode()).hexdigest())
        for role,paths,label,original in [('fit',ordered[:16],'normal','calibration'),('cal',ordered[16:],'normal','calibration'),('query',qn,'normal','development_query'),('query',qa,'anomaly','development_query')]:
            for path in paths:
                e=sample_index[path]
                if len(e)!=1 or e[0]['class_name']!=c or e[0]['label']!=label or e[0]['role']!=original or ('/Normal/' if label=='normal' else '/Anomaly/') not in path: raise ValueError('IDENTITY_MISMATCH')
                roles[c,path]=role; labels[c,path]=label
                for seed in seeds: expected.add((c,seed,path,original))
    views=defaultdict(dict)
    for r in json.loads(Path(p['sources']['view_scores']['path']).read_text()):
        if r['gamma']!=1.0: continue
        key=(r['class_name'],r['seed'],r['image'],r['role']); k=r['rotation_k']; value=float(r['score'])
        if key not in expected or k not in (0,1,2,3) or k in views[key] or not np.isfinite(value): raise ValueError('INVALID_VIEW_ROW')
        views[key][k]=value
    if set(views)!=expected or len(views)!=672 or any(set(v)!={0,1,2,3} for v in views.values()): raise ValueError('VIEW_COVERAGE')
    old={}
    for r in json.loads(Path(p['sources']['tta_scores']['path']).read_text()):
        if r['arm']!='rotation' or r['k']!=4: continue
        key=(r['class_name'],r['seed'],r['image'],r['role'])
        if key in old: raise ValueError('DUPLICATE_TTA')
        old[key]=float(r['score'])
    if set(old)!=expected: raise ValueError('TTA_COVERAGE')
    for key in sorted(expected):
        if sum(views[key][k] for k in range(4))/4!=old[key]: raise ValueError('TTA_REPLAY_FAIL')
    matrix=[]
    for key in sorted(expected):
        c,seed,path,source_role=key
        matrix.append({'class':c,'seed':seed,'image':path,'source_role':source_role,'role':roles[c,path],'views':[views[key][k] for k in range(4)],'old_tta':old[key]})
    arms=['covariance','uniformmean','diagvariance','cyclicweights','uniformz']; parameters=[]; output=[]
    for c in classes:
        for seed in seeds:
            group=[r for r in matrix if r['class']==c and r['seed']==seed]; fit=[r for r in group if r['role']=='fit']; cal=[r for r in group if r['role']=='cal']; query=[r for r in group if r['role']=='query']
            if (len(fit),len(cal),len(query))!=(16,16,24): raise ValueError('ROLE_COUNTS')
            param=fit_parameters([r['views'] for r in fit])
            for z in ('covariance_solution','diag_solution'):
                kkt=param[z]['kkt']; scale=max(1.,abs(param[z]['objective']))
                if max(kkt['active_residual'],kkt['inactive_violation'],kkt['sum_error'])>1e-10*scale: raise ValueError('KKT_FAILURE')
            computed={r['image']:scores(r['views'],param) for r in group}
            thresholds={arm:max(computed[r['image']][arm] for r in cal) for arm in arms}
            variance={role:{arm:float(np.var([computed[r['image']][arm] for r in members],ddof=1)) for arm in arms} for role,members in [('fit',fit),('cal',cal)]}
            parameters.append({'class':c,'seed':seed,'fit_paths':[r['image'] for r in fit],'cal_paths':[r['image'] for r in cal],**param,'thresholds':thresholds,'normal_variance':variance})
            for r in group:
                for arm in arms: output.append({'class':c,'seed':seed,'image':r['image'],'role':r['role'],'arm':arm,'score':computed[r['image']][arm],'threshold':thresholds[arm],'predicted_anomaly':bool(computed[r['image']][arm]>thresholds[arm])})
    if time.monotonic()-start>p['wall_seconds_cap']: raise ValueError('WALL_CAP')
    out.mkdir(parents=True,exist_ok=False)
    def save(name,obj): (out/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    save('view_matrix.json',matrix); save('fit_parameters.json',parameters); save('scores.json',output)
    names=['view_matrix.json','fit_parameters.json','scores.json']
    save('score_seal.json',{'files':{n:sha(out/n) for n in names},'protocol_sha256':sha(pp),'script_sha256':sha(__file__)})
    metrics=[]; transitions=[]
    for c in classes:
        for seed in seeds:
            group=[r for r in matrix if r['class']==c and r['seed']==seed and r['role']=='query']; y=[int(labels[c,r['image']]=='anomaly') for r in group]
            idx={(r['image'],r['arm']):r for r in output if r['class']==c and r['seed']==seed and r['role']=='query'}
            if len(y)!=24 or sum(y)!=12: raise ValueError('LABEL_COHORT')
            pred={}
            for arm in arms:
                vals=[idx[r['image'],arm]['score'] for r in group]; pred[arm]=[idx[r['image'],arm]['score']>idx[r['image'],arm]['threshold'] for r in group]
                metrics.append({'class':c,'seed':seed,'arm':arm,'auroc':float(roc_auc_score(y,vals)),'average_precision':float(average_precision_score(y,vals)),'fp':int(sum(z and not yy for z,yy in zip(pred[arm],y))),'fn':int(sum(not z and yy for z,yy in zip(pred[arm],y)))})
            for arm in arms:
                if arm=='uniformmean': continue
                for label in [0,1]:
                    for baseline in [False,True]:
                        for current in [False,True]:
                            transitions.append({'class':c,'seed':seed,'arm':arm,'label':label,'uniform_positive':baseline,'arm_positive':current,'count':sum(yy==label and b==baseline and z==current for yy,b,z in zip(y,pred['uniformmean'],pred[arm]))})
    save('evaluation_labels.json',[{'class':c,'image':path,'label':lab} for (c,path),lab in sorted(labels.items()) if roles[c,path]=='query'])
    save('metrics.json',metrics); save('transitions.json',transitions)
    save('receipt.json',{'status':'COMPLETE_DEVELOPMENT_ONLY','protocol_sha256':sha(pp),'script_sha256':sha(__file__),'score_seal_sha256':sha(out/'score_seal.json'),'source_hashes':{k:v['sha256'] for k,v in p['sources'].items()},'normal_source_hashes':{k:v['sha256'] for k,v in normal['sources'].items()},'model_forwards':0,'training_updates':0,'images_read':0,'gt_masks_read':0,'exact_mean_replays':672,'elapsed_seconds':time.monotonic()-start,'limitations':'Historically exposed development images; query images reused across seeds. Selection metadata labels read for role eligibility, not weight fitting or parameter selection. Performance computed only after score seal. No image or GT mask files opened. Latency and independent confirmation not measured.'})
if __name__=='__main__': main()
