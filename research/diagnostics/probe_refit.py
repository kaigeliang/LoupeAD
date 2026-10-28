"""CPU-only grouped ridge fitting; no model/backbone or dataset-image imports."""
import hashlib
import numpy as np

DROP = (3, 4, 6, 26)
RECIPES = ('raw_fixed', 'dedup_fixed', 'dedup_nested')
ARMS = ('simple', 'probe', 'shuffle')
MODES = ('same', 'cross')


def group_folds(images, seed, count, salt):
    ordered = sorted(images, key=lambda s: hashlib.sha256(f'{salt}|{seed}|{s}'.encode()).hexdigest())
    return {name: i % count for i, name in enumerate(ordered)}


def fit_ridge(x, y, z, penalty, return_state=False):
    mu, sd = x.mean(axis=0), x.std(axis=0)
    sd = np.where(sd < 1e-12, 1., sd)
    a, b = (x-mu)/sd, (z-mu)/sd
    coef = np.linalg.solve(a.T@a + len(y)*penalty*np.eye(x.shape[1]), a.T@(y-y.mean()))
    prediction = b@coef + y.mean()
    if return_state:
        return prediction, dict(mean=mu.tolist(), std=sd.tolist(), coefficient=coef.tolist(), intercept=float(y.mean()))
    return prediction


def tune_lambda(x, y, groups, inner, grid, fit=fit_ridge):
    """Only outer-training rows enter. Inner standardization occurs inside each fit."""
    assert set(groups) == set(inner)
    losses = []
    assignments = np.array([inner[g] for g in groups])
    for penalty in grid:
        absolute = np.full(len(y), np.nan)
        for fold in sorted(set(inner.values())):
            v = assignments == fold; t = ~v
            assert not (set(groups[t]) & set(groups[v]))
            absolute[v] = np.abs(fit(x[t], y[t], x[v], penalty)-y[v])
        assert np.isfinite(absolute).all()
        # Equal source weight (also equal here because every source has eight rows).
        losses.append(float(np.mean([absolute[groups==g].mean() for g in sorted(set(groups))])))
    best = min(losses)
    chosen = max(a for a, e in zip(grid, losses) if e <= best+1e-12)
    return chosen, losses


def build_arrays(records, strengths, shuffle_salt):
    """family, source, 4 anchors x 2 strengths, controls/response; raw map units."""
    n = len(records)
    x = np.empty((2,n,8,27)); probe = np.empty((n,8,4)); shuffle = np.empty_like(probe)
    y = np.empty((2,n,8))
    for i,s in enumerate(records):
        rotation = 1+int(hashlib.sha256((shuffle_salt+'|shuffle|'+s['image']).encode()).hexdigest()[:8],16)%3
        for a,anchor in enumerate(s['anchors']):
            for k in range(2):
                row=2*a+k
                probe[i,row]=[v['delta'] for v in anchor['measures'][:4]]
                shuffle[i,row]=[v['delta'] for v in s['anchors'][(a+rotation)%4]['measures'][:4]]
                for family in range(2):
                    q=anchor['measures'][4+2*family+k]
                    x[family,i,row]=anchor['controls']+[v['energy'] for v in anchor['measures'][:4]]+[strengths[k],q['energy'],q['changed_fraction'],q['clipped_fraction']]
                    y[family,i,row]=q['delta']
    assert all(np.isfinite(a).all() for a in (x,probe,shuffle,y))
    # Shift/flip are convex combinations of in-range RGB, so no clipping is expected.
    assert np.max(np.abs(x[:,:,:,-1])) == 0
    for col, companion in ((3,5),(4,1)):
        values=x[:,:,:,col]+x[:,:,:,companion]
        assert np.ptp(values)<1e-6
    assert np.max(np.abs(x[:,:,:,6]-x[:,:,:,10:13].mean(axis=-1)))<1e-12
    return x,probe,shuffle,y


def design(x,probe,shuffle,recipe,arm):
    base=x if recipe=='raw_fixed' else np.delete(x,DROP,axis=-1)
    if arm=='simple':return base
    return np.concatenate([base,probe if arm=='probe' else shuffle],axis=-1)


def summarize(predictions, targets, classes, seeds):
    # predictions: C,R,train-family,recipe,arm,mode,source,row.
    # Average losses, never predictions: no unrequested ensemble benefit.
    result={}
    for method,recipe in enumerate(RECIPES):
        result[recipe]={}
        for mo,mode in enumerate(MODES):
            loss=np.empty_like(predictions[:,:,:,:,:,mo])
            for family in range(2):
                truth=targets[:,family if mode=='same' else 1-family]
                loss[:,:,family]=np.abs(predictions[:,:,family,:,:,mo]-truth[:,None,None,None,:,:])
            # C,R,arm,source. Families and rows share the source group.
            per_source=loss[:,:,:,method].mean(axis=(2,5))
            mae=per_source.mean(axis=-1) # C,R,arm
            simple=mae[:,:,0]; probe=mae[:,:,1]; shuf=mae[:,:,2]
            if (simple<=1e-12).any() or (shuf<=1e-12).any():
                raise RuntimeError('Degenerate denominator; no post-hoc floor or endpoint change')
            repeat_gain=((simple-probe)/simple).mean(axis=0)
            class_mae=mae.mean(axis=1)
            class_gain=(class_mae[:,0]-class_mae[:,1])/class_mae[:,0]
            class_shuffle=(class_mae[:,2]-class_mae[:,1])/class_mae[:,2]
            result[recipe][mode]=dict(macro_relative_improvement=float(class_gain.mean()),repeat_macro_relative=repeat_gain.tolist(),
                positive_repeats=int((repeat_gain>1e-10).sum()),macro_shuffle_relative=float(class_shuffle.mean()),
                class_results={c:dict(mae=dict(zip(ARMS,class_mae[i].tolist())),relative_improvement=float(class_gain[i]),
                    repeat_relative=((simple[i]-probe[i])/simple[i]).tolist(),positive_repeats=int((((simple[i]-probe[i])/simple[i])>1e-10).sum()),
                    source_wins=int((per_source[i,:,0].mean(axis=0)>per_source[i,:,1].mean(axis=0)).sum()),source_count=24,
                    shuffle_relative=float(class_shuffle[i])) for i,c in enumerate(classes)})
    main=result['dedup_nested']['same']
    local=[c for c,r in main['class_results'].items() if r['relative_improvement']>1e-10 and r['positive_repeats']>=2]
    flag=('EXPLORATORY_SIGNAL_FOR_CONFIRMATION' if main['macro_relative_improvement']>1e-10 and main['positive_repeats']>=2
          else 'CLASS_SPECIFIC_EXPLORATORY_SIGNAL' if local else 'NO_CONSISTENT_EXPLORATORY_SIGNAL')
    return dict(recipes=result,exploration_flag=flag,local_signal_classes=local,
                evidence_status='DEVELOPMENT_REANALYSIS_NOT_INDEPENDENT_CONFIRMATION',replacement='NOT_ASSESSED',
                repeat_warning='Three split repetitions share sources; sign counts are descriptive, not independent replications or significance.')
