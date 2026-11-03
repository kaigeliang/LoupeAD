"""Train-only response parameterization and robust readout; no encoder imports."""
import numpy as np
from scipy.optimize import minimize

RECIPES=('raw_ridge','energy_ridge','raw_huber','energy_huber')
ARMS=('simple','probe','shuffle')
REFERENCES=('zero','train_median','energy_only')


def objective(theta,f,y,penalty,kind,delta):
    residual=f@theta-y
    if kind=='ridge':loss=.5*residual**2;gradient=residual
    else:
        absolute=np.abs(residual)
        loss=np.where(absolute<=delta,.5*residual**2,delta*(absolute-.5*delta))
        gradient=np.clip(residual,-delta,delta)
    reg=theta.copy();reg[-1]=0
    return float(loss.mean()+.5*penalty*(reg@reg)),f.T@gradient/len(y)+penalty*reg


def apply(x,e,state):
    z=(np.asarray(x)-np.array(state['mean']))/np.array(state['std'])
    s=np.asarray(e)/state['energy_scale'] if state['energy'] else np.ones_like(e)
    result=state['target_scale']*s*(z@np.array(state['coefficient'])+state['intercept'])
    if not np.isfinite(result).all():raise ValueError('Nonfinite prediction')
    return result


def fit(x,y,e,recipe,penalty,cfg):
    x,y,e=np.asarray(x,float),np.asarray(y,float),np.asarray(e,float)
    if not all(np.isfinite(a).all() for a in (x,y,e)) or np.any(e<=0):raise ValueError('Invalid training data')
    mu=x.mean(axis=0);sd=x.std(axis=0);sd=np.where(sd<1e-12,1.,sd)
    t=float(np.abs(y).mean());es=float(np.median(e));energy=recipe.startswith('energy_');kind=recipe.split('_')[1]
    if t<=1e-12 or es<=1e-12:raise ValueError('Degenerate train-only scale')
    z=(x-mu)/sd;s=e/es if energy else np.ones_like(e)
    f=np.column_stack([z,np.ones(len(y))])*s[:,None];target=y/t
    d=np.eye(f.shape[1]);d[-1,-1]=0
    if kind=='ridge':
        theta=np.linalg.solve(f.T@f+len(y)*penalty*d,f.T@target)
        solver=dict(success=True,iterations=0,method='linear_solve')
    else:
        # Fixed zero-slope, target-median initialization; no hidden ridge fit.
        initial=np.zeros(f.shape[1]);initial[-1]=np.median(target)
        result=minimize(objective,initial,args=(f,target,penalty,kind,cfg['huber_delta']),jac=True,
            method='L-BFGS-B',options=cfg['optimizer'])
        theta=result.x;solver=dict(success=bool(result.success),iterations=int(result.nit),method='L-BFGS-B',message=str(result.message))
    value,gradient=objective(theta,f,target,penalty,kind,cfg['huber_delta'])
    solver.update(objective=value,gradient_inf=float(np.max(np.abs(gradient))))
    if not solver['success'] or solver['gradient_inf']>cfg['gradient_accept'] or not np.isfinite(theta).all():
        raise RuntimeError('SOLVER_STOP: '+str(solver))
    return dict(recipe=recipe,penalty=float(penalty),energy=energy,mean=mu.tolist(),std=sd.tolist(),target_scale=t,energy_scale=es,
        coefficient=theta[:-1].tolist(),intercept=float(theta[-1]),solver=solver)


def weighted_median(values,weights):
    values,weights=np.asarray(values),np.asarray(weights)
    if np.any(weights<0) or not weights.sum()>0:raise ValueError('Invalid median weights')
    order=np.argsort(values,kind='stable');v,w=values[order],weights[order]
    return float(v[np.searchsorted(np.cumsum(w),.5*w.sum(),side='left')])


def reference_state(y,e):
    y,e=np.asarray(y),np.asarray(e)
    if not np.all(e>0):raise ValueError('Nonpositive training energy')
    return dict(train_median=float(np.median(y)),energy_slope=weighted_median(y/e,e))


def references(e,state):
    return np.stack([np.zeros_like(e),np.full_like(e,state['train_median']),e*state['energy_slope']])


def effect(a,b,draws):
    a,b=np.asarray(a),np.asarray(b)
    denom=float(a.mean());boot=a[draws].mean(axis=1)
    if denom<=1e-12 or np.any(boot<=1e-12):return dict(relative_improvement=None,ci95=None,reason='DEGENERATE_REFERENCE')
    return dict(relative_improvement=float(1-b.mean()/denom),ci95=np.quantile(1-b[draws].mean(axis=1)/boot,[.025,.975]).tolist(),
        absolute_reduction=float(a.mean()-b.mean()),source_wins=int((a>b).sum()),sources=len(a),reason=None)


def summarize(pred,refpred,targets,names,cfg):
    # predictions M,training-family,recipe,arm,mode,source,row; reference M,family,arm,mode,source,row.
    n=len(names);draws=np.random.default_rng(cfg['bootstrap_seed']).integers(0,n,size=(cfg['bootstrap_replicates'],n))
    result={}
    for mode,modename in enumerate(('same','cross')):
        losses=np.empty_like(pred[:,:,:,:,mode]);rloss=np.empty_like(refpred[:,:,:,mode])
        for family in range(2):
            truth=targets[family if mode==0 else 1-family]
            losses[:,family]=np.abs(pred[:,family,:,:,mode]-truth[None,None,None,:,:])
            rloss[:,family]=np.abs(refpred[:,family,:,mode]-truth[None,None,:,:])
        source=losses.mean(axis=(0,1,5));rs=rloss.mean(axis=(0,1,4)) # recipe,arm,source / ref,source
        recipes={}
        for ri,recipe in enumerate(RECIPES):
            recipes[recipe]=dict(mae=dict(zip(ARMS,source[ri].mean(axis=1).tolist())),
                probe_vs_simple=effect(source[ri,0],source[ri,1],draws),probe_vs_shuffle=effect(source[ri,2],source[ri,1],draws),
                probe_vs_references={name:effect(rs[i],source[ri,1],draws) for i,name in enumerate(REFERENCES)},
                directions={op:dict(mae=dict(zip(ARMS,losses[:,f,ri].mean(axis=(0,2,3)).tolist())),
                    probe_vs_simple=effect(losses[:,f,ri,0].mean(axis=(0,2)),losses[:,f,ri,1].mean(axis=(0,2)),draws)) for f,op in enumerate(('shift','flip'))},
                model_group_gains=[None if v[0]<=1e-12 else float(1-v[1]/v[0]) for v in losses[:,:,ri].mean(axis=(1,3,4))])
        result[modename]=dict(recipes=recipes,reference_mae=dict(zip(REFERENCES,rs.mean(axis=1).tolist())),
            calibration_gain=effect(source[0,0],source[3,0],draws),
            source_losses=[dict(image=name,recipes={r:dict(zip(ARMS,source[j,:,i].tolist())) for j,r in enumerate(RECIPES)},
                references=dict(zip(REFERENCES,rs[:,i].tolist()))) for i,name in enumerate(names)])
    main=result['cross'];pi=main['recipes']['energy_huber']['probe_vs_simple']['relative_improvement'];cg=main['calibration_gain']['relative_improvement']
    return dict(status='EXPLORATORY_REPLAY_ONLY',primary_recipe='energy_huber',primary_mode='cross',metrics=result,
        practical_targets=dict(probe_increment_5pct=pi is not None and pi>=.05,readout_repair_10pct=cg is not None and cg>=.10,
            note='Planning targets only; not research-value, significance, efficacy or baseline-replacement gates.'),replacement='NOT_ASSESSED')
