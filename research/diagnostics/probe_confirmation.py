"""Inference-only fixed readout group and paired new-source endpoint; no fitting."""
import numpy as np
from research.diagnostics.probe_refit import build_arrays,design

ARMS=('simple','probe','shuffle')
MODES=('same','cross')


def apply_state(x,state):
    mu,sd,coef=(np.asarray(state[k],float) for k in ('mean','std','coefficient'))
    if x.shape[-1]!=len(mu) or not np.all(sd>0):raise ValueError('Invalid frozen state')
    out=(x-mu)/sd@coef+float(state['intercept'])
    if not np.isfinite(out).all():raise ValueError('Nonfinite prediction')
    return out


def predict_group(records,models,shuffle_salt):
    x,pp,ss,targets=build_arrays(records,[.5,1.],shuffle_salt)
    keys=sorted({(r['seed'],r['fold']) for r in models})
    if len(keys)!=12 or len(models)!=72:raise ValueError('Unexpected fixed model group')
    output=np.empty((12,2,3,2,len(records),8))
    for k,key in enumerate(keys):
        for family,operator in enumerate(('shift','flip')):
            for a,arm in enumerate(ARMS):
                matches=[r for r in models if (r['seed'],r['fold'])==key and r['train_operator']==operator and r['arm']==arm]
                if len(matches)!=1:raise ValueError('Nonunique fixed state')
                for mo,mode in enumerate(MODES):
                    targetfamily=family if mode=='same' else 1-family
                    z=design(x[targetfamily],pp,ss,'dedup_nested',arm)
                    output[k,family,a,mo]=apply_state(z,matches[0]['model_state'])
    return output,targets


def relative_gain(simple,probe):
    denominator=float(np.mean(simple))
    if denominator<=1e-12:raise ValueError('Degenerate relative endpoint')
    return float(1-np.mean(probe)/denominator)


def paired_interval(simple,probe,draws):
    baseline=np.asarray(simple)[draws].mean(axis=1)
    if np.any(baseline<=1e-12):raise ValueError('Degenerate bootstrap endpoint')
    delta=1-np.asarray(probe)[draws].mean(axis=1)/baseline
    return np.quantile(delta,[.025,.975]).tolist()


def summarize(pred,targets,names,seed,replicates):
    n=len(names);draws=np.random.default_rng(seed).integers(0,n,size=(replicates,n))
    output={}
    for mo,mode in enumerate(MODES):
        error=np.empty_like(pred[:,:,:,mo]) # model, training operator, arm, source, row
        for family in range(2):
            error[:,family]=np.abs(pred[:,family,:,mo]-targets[family if mode=='same' else 1-family][None,None,:,:])
        # Absolute errors first; never average model predictions into an ensemble.
        per_source=error.mean(axis=(0,1,4)) # arm,source
        simple,probe,shuffle=per_source
        def effect(a,b,primary=False):
            try:return dict(relative_improvement=relative_gain(a,b),ci95=paired_interval(a,b,draws),reason=None)
            except ValueError as exc:
                if primary:raise
                return dict(relative_improvement=None,ci95=None,reason=str(exc))
        def descriptive_gain(a,b):
            try:return dict(relative_improvement=relative_gain(a,b),reason=None)
            except ValueError as exc:return dict(relative_improvement=None,reason=str(exc))
        primary=effect(simple,probe,primary=mode=='cross')
        shuffled=effect(shuffle,probe)
        output[mode]=dict(mae=dict(zip(ARMS,per_source.mean(axis=1).tolist())),**primary,
            shuffle_relative=shuffled['relative_improvement'],shuffle_ci95=shuffled['ci95'],shuffle_reason=shuffled['reason'],
            source_wins=int((simple>probe).sum()),sources=n,
            leave_one_source_out=[dict(omitted=names[i],**descriptive_gain(np.delete(simple,i),np.delete(probe,i))) for i in range(n)],
            per_direction={op:descriptive_gain(error[:,f,0].mean(axis=(0,2)),error[:,f,1].mean(axis=(0,2))) for f,op in enumerate(('shift','flip'))},
            source_losses=[dict(image=name,**{arm:float(per_source[a,i]) for a,arm in enumerate(ARMS)}) for i,name in enumerate(names)])
    lo,hi=output['cross']['ci95']
    status='PROSPECTIVE_SOURCE_INCREMENT_SUPPORTED' if lo>0 else ('NOT_SUPPORTED_NEW_SOURCES' if hi<=0 else 'INCONCLUSIVE')
    return dict(status=status,primary='cross',metrics=output,replacement='NOT_ASSESSED',
        scope='Fixed 72-state group, capsules sources outside this probe/refit pool; conditional on fitted models/reference. Not independent acquisition, external dataset, retraining or real defects.',
        uncertainty='Paired source bootstrap, approximate with 16 planned sources; all states/operators/anchors/strengths tied to each sampled source.')
