"""Independent CPU audit of bounded response calibration, no producer imports.
Independently fits all models by augmented least squares / Huber IRLS, then
replays saved states, references, nested selection and source bootstrap.
CPU audit refits are verification cost, not new scientific observations.
"""
import argparse,hashlib,json,time,traceback
from pathlib import Path
import numpy as np

RECIPES=['raw_ridge','energy_ridge','raw_huber','energy_huber']
ARMS=['simple','probe','shuffle'];REFS=['zero','train_median','energy_only'];OPS=['shift','flip']
TOL_INNER=1e-7;TOL_RAW_PRED=2e-6;TOL_OBJECTIVE=1e-9
AUDIT_IRLS_GRAD=5e-10;AUDIT_IRLS_MAX=5000
AUDIT_COST={'readout_fit_attempts':0,'reference_estimates':0}

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(s):return hashlib.sha256(s.encode()).hexdigest()

def arrays(root,names,salt):
    x=np.zeros((2,len(names),8,23));y=np.zeros((2,len(names),8));e=np.zeros_like(y)
    p=np.zeros((len(names),8,4));q=np.zeros_like(p)
    for i,name in enumerate(names):
        r=read(root/'inference'/(digest(name)[:20]+'.json'));assert r['image']==name
        rotation=1+int(digest(salt+'|shuffle|'+name)[:8],16)%3
        for a,anchor in enumerate(r['anchors']):
            for k,strength in enumerate([.5,1.]):
                j=2*a+k
                p[i,j]=[m['delta'] for m in anchor['measures'][:4]]
                q[i,j]=[m['delta'] for m in r['anchors'][(a+rotation)%4]['measures'][:4]]
                for f in range(2):
                    m=anchor['measures'][4+2*f+k]
                    raw=anchor['controls']+[z['energy'] for z in anchor['measures'][:4]]+[strength,m['energy'],m['changed_fraction'],m['clipped_fraction']]
                    x[f,i,j]=[v for ci,v in enumerate(raw) if ci not in (3,4,6,26)];y[f,i,j]=m['delta'];e[f,i,j]=m['energy']
    assert all(np.isfinite(z).all() for z in [x,y,e,p,q]) and np.all(e>0)
    designs=[np.stack([x[f] if a==0 else np.concatenate([x[f],p if a==1 else q],axis=-1) for f in range(2)]) for a in range(3)]
    return designs,y,e


def transform(x,y,e,energy):
    mu=x.mean(0);sd=x.std(0);sd[sd<1e-12]=1
    t=float(abs(y).mean());m=float(np.median(e));assert t>1e-12 and m>1e-12 and (e>0).all()
    s=e/m if energy else np.ones(len(e))
    # Intercept FIRST, whereas producer places it last.
    f=np.column_stack([s,s[:,None]*(x-mu)/sd]);target=y/t
    return f,target,dict(mean=mu,std=sd,target_scale=t,energy_scale=m,energy=energy)


def objgrad(theta,f,y,penalty,huber,delta):
    r=np.sum(f*theta[None],axis=1)-y
    if huber:
        a=abs(r);inside=a<=delta;rho=np.empty_like(r);rho[inside]=r[inside]**2/2;rho[~inside]=delta*a[~inside]-delta**2/2
        psi=np.sign(r)*np.minimum(a,delta)
    else:rho=r*r/2;psi=r
    grad=np.mean(f*psi[:,None],axis=0);grad[1:]+=penalty*theta[1:]
    return float(np.mean(rho)+penalty*np.sum(theta[1:]**2)/2),grad


def independent_fit(x,y,e,recipe,penalty,delta):
    AUDIT_COST['readout_fit_attempts']+=1
    f,target,s=transform(x,y,e,recipe.startswith('energy'));huber=recipe.endswith('huber');d=f.shape[1]
    regularizer=np.zeros((d-1,d));regularizer[:,1:]=np.eye(d-1)*np.sqrt(len(y)*penalty)
    theta=np.zeros(d);theta[0]=np.median(target)
    for iteration in range(AUDIT_IRLS_MAX if huber else 1):
        residual=f@theta-target
        w=np.minimum(1,delta/np.maximum(abs(residual),np.finfo(float).tiny)) if huber else np.ones(len(y))
        a=np.vstack([f*np.sqrt(w[:,None]),regularizer]);b=np.r_[target*np.sqrt(w),np.zeros(d-1)]
        theta=np.linalg.lstsq(a,b,rcond=None)[0]
        value,g=objgrad(theta,f,target,penalty,huber,delta)
        if np.max(abs(g))<=AUDIT_IRLS_GRAD:break
    assert np.max(abs(g))<=AUDIT_IRLS_GRAD,('AUDIT_IRLS_NOT_CONVERGED',recipe,penalty,iteration,float(np.max(abs(g))))
    s.update(coefficient=theta[1:],intercept=theta[0],objective=value,gradient_inf=float(np.max(abs(g))),iterations=iteration+1)
    return s


def predict(x,e,s):
    a=(x-np.array(s['mean']))/np.array(s['std']);v=np.sum(a*np.array(s['coefficient']),axis=-1)+s['intercept']
    return s['target_scale']*(e/s['energy_scale'] if s['energy'] else 1)*v


def reference(y,e):
    AUDIT_COST['reference_estimates']+=2
    values=sorted([(float(a/b),float(b),i) for i,(a,b) in enumerate(zip(y,e))],key=lambda z:(z[0],z[2]))
    half=sum(v[1] for v in values)/2;weight=0
    for v,w,_ in values:
        weight+=w
        if weight>=half:slope=v;break
    return dict(train_median=float(np.median(y)),energy_slope=slope)


def refpredict(e,s):return np.stack([np.zeros_like(e),np.ones_like(e)*s['train_median'],e*s['energy_slope']])


def bootstrap_effect(a,b,draws):
    aa=np.array([np.mean(a[idx]) for idx in draws]);bb=np.array([np.mean(b[idx]) for idx in draws]);ma=float(np.mean(a));mb=float(np.mean(b))
    if ma<=1e-12 or (aa<=1e-12).any():return dict(relative_improvement=None,ci95=None,reason='DEGENERATE_REFERENCE')
    boot=(aa-bb)/aa
    return dict(relative_improvement=(ma-mb)/ma,ci95=np.percentile(boot,[2.5,97.5]).tolist(),absolute_reduction=ma-mb,source_wins=int(sum(a>b)),sources=len(a),reason=None)


def summary(pred,refpred,target,names,cfg):
    n=len(names);draws=np.random.default_rng(cfg['bootstrap_seed']).integers(n,size=(cfg['bootstrap_replicates'],n));metrics={}
    for mode,modename in enumerate(['same','cross']):
        # Explicit source and model indices make loss-before-aggregation auditable.
        group=np.empty((pred.shape[0],2,4,3,n));rg=np.empty((pred.shape[0],2,3,n))
        for g in range(pred.shape[0]):
            for f in range(2):
                for i in range(n):
                    truth=target[f if mode==0 else 1-f,i]
                    group[g,f,:,:,i]=np.mean(abs(pred[g,f,:,:,mode,i]-truth),axis=-1)
                    rg[g,f,:,i]=np.mean(abs(refpred[g,f,:,mode,i]-truth),axis=-1)
        src=group.mean(axis=(0,1));rs=rg.mean(axis=(0,1));recipes={}
        for r,recipe in enumerate(RECIPES):
            direction={}
            for f,op in enumerate(OPS):
                ds=group[:,f,r].mean(0)
                direction[op]=dict(mae={a:float(ds[j].mean()) for j,a in enumerate(ARMS)},probe_vs_simple=bootstrap_effect(ds[0],ds[1],draws))
            gains=[]
            for g in range(pred.shape[0]):
                gl=group[g,:,r].mean(axis=(0,2));gains.append(float((gl[0]-gl[1])/gl[0]))
            recipes[recipe]=dict(mae={a:float(src[r,j].mean()) for j,a in enumerate(ARMS)},probe_vs_simple=bootstrap_effect(src[r,0],src[r,1],draws),probe_vs_shuffle=bootstrap_effect(src[r,2],src[r,1],draws),probe_vs_references={a:bootstrap_effect(rs[j],src[r,1],draws) for j,a in enumerate(REFS)},directions=direction,model_group_gains=gains)
        metrics[modename]=dict(recipes=recipes,reference_mae={a:float(rs[j].mean()) for j,a in enumerate(REFS)},calibration_gain=bootstrap_effect(src[0,0],src[3,0],draws),source_losses=[dict(image=name,recipes={r:{a:float(src[j,k,i]) for k,a in enumerate(ARMS)} for j,r in enumerate(RECIPES)},references={a:float(rs[j,i]) for j,a in enumerate(REFS)}) for i,name in enumerate(names)])
    pi=metrics['cross']['recipes']['energy_huber']['probe_vs_simple']['relative_improvement'];cg=metrics['cross']['calibration_gain']['relative_improvement']
    return dict(status='EXPLORATORY_REPLAY_ONLY',primary_recipe='energy_huber',primary_mode='cross',metrics=metrics,practical_targets=dict(probe_increment_5pct=pi is not None and pi>=.05,readout_repair_10pct=cg is not None and cg>=.10,note='Planning targets only; not research-value, significance, efficacy or baseline-replacement gates.'),replacement='NOT_ASSESSED')


def audit(repo,run,progress,refit_protocol=None):
    start=time.monotonic();base=repo/'research/outputs';p=base/'probe_calibration_v1';cfg=read(p/'protocol.json');freeze=read(p/'freeze.json');receipt=read(run/'receipt.json');attempt=read(run/'attempt.json')
    snapshots={}
    for group in ['sources','inputs']:
        for rel,h in freeze[group].items():assert sha(repo/rel)==h,rel;snapshots[str(repo/rel)]=h
    for q in [p/'freeze.json',run/'receipt.json',run/'attempt.json']+list(run.glob('*.npz'))+list(run.glob('*.json'))+list(run.glob('*.jsonl')):snapshots[str(q)]=sha(q)
    assert receipt['freeze_sha256']==attempt['freeze_sha256']==sha(p/'freeze.json')
    assert receipt['status']=='CPU_COMPLETE' and receipt['seconds']<=cfg['wall_seconds'] and receipt['inputs_unchanged']
    assert receipt['encoder_forwards']==attempt['encoder_forwards']==0
    for rel,h in receipt['outputs_sha256'].items():assert sha(run/rel)==h
    oldnames=read(base/'probe_refit_v1/run/inputs.json')['images']['capsules'];newnames=[x['image'] for x in read(base/'probe_confirmation_v1/run/manifest.json')['samples']]
    assert len(oldnames)==24 and len(newnames)==16 and not set(oldnames)&set(newnames)
    ox,oy,oe=arrays(base/'probe_transfer_v1/run',oldnames,cfg['shuffle_salt']);nx,ny,ne=arrays(base/'probe_confirmation_v1/run',newnames,cfg['shuffle_salt'])
    splits=read(base/'probe_refit_v1/run/splits.json')['capsules']
    refit_protocol=refit_protocol or base/'probe_refit_v1/protocol.json'
    assert sha(refit_protocol)=='95095376fd74b163e4dac1f88231cdea6e0c7f7e017e80a3b13310fb728075a0'
    snapshots[str(refit_protocol)]=sha(refit_protocol);oldcfg=read(refit_protocol)
    def folds(names,seed,count,salt):return {name:i%count for i,name in enumerate(sorted(names,key=lambda name:digest(f'{salt}|{seed}|{name}')))}
    for seed in cfg['seeds']:
        sp=splits[str(seed)];assert sp['outer']==folds(oldnames,seed,4,oldcfg['outer_salt'])
        for fold in range(4):assert sp['inner'][str(fold)]==folds([n for n in oldnames if sp['outer'][n]!=fold],seed,3,oldcfg['inner_salt']+'|capsules|'+str(fold))
    states=read(run/'states.json');saved=states['readouts'];refs=states['references'];assert len(saved)==288 and len(refs)==24
    with np.load(run/'predictions.npz') as z:arrays_saved={k:z[k].copy() for k in z.files}
    assert np.array_equal(arrays_saved['old_targets'],oy) and np.array_equal(arrays_saved['replay_targets'],ny)
    shapes={'old_predictions':(3,2,4,3,2,24,8),'replay_predictions':(12,2,4,3,2,16,8),'old_references':(3,2,3,2,24,8),'replay_references':(12,2,3,2,16,8)}
    rebuilt={k:np.full(shape,np.nan) for k,shape in shapes.items()}
    for k,shape in shapes.items():assert arrays_saved[k].shape==shape and np.isfinite(arrays_saved[k]).all()
    actual_ledger=[json.loads(l) for l in (run/'fit_ledger.jsonl').read_text().splitlines()];ledger=[];counts={'readout':0,'reference':0};maxerr={};stateidx=0;refidx=0;fit_iterations=[];producer_grad=[];selection=[]
    def close(a,b,tol,label):
        aa=np.asarray(a);bb=np.asarray(b);assert aa.shape==bb.shape,(label,aa.shape,bb.shape)
        assert np.isfinite(aa).all() and np.isfinite(bb).all(),label
        err=float(np.max(abs(aa-bb))) if aa.size else 0;maxerr[label]=max(maxerr.get(label,0),err);assert err<=tol,(label,err,tol)
    def charge(kind,identity):
        counts[kind]+=1;ledger.append(dict(kind=kind,n=counts[kind],identity=identity))
    def solve(x,y,e,recipe,lam,identity):
        charge('readout',identity);s=independent_fit(x,y,e,recipe,lam,cfg['huber_delta']);fit_iterations.append(s['iterations']);return s
    for si,seed in enumerate(cfg['seeds']):
        sp=splits[str(seed)]
        for fold in range(4):
            ti=[i for i,n in enumerate(oldnames) if sp['outer'][n]!=fold];vi=[i for i,n in enumerate(oldnames) if sp['outer'][n]==fold];group=4*si+fold
            assert len(ti)==18 and len(vi)==6;train_names=[oldnames[i] for i in ti];val_names=[oldnames[i] for i in vi]
            assign=np.array([sp['inner'][str(fold)][n] for n in train_names for _ in range(8)])
            for f,op in enumerate(OPS):
                y=oy[f,ti].reshape(-1);e=oe[f,ti].reshape(-1)
                for name in REFS[1:]:charge('reference',dict(seed=seed,fold=fold,operator=op,reference=name))
                ref=reference(y,e);rr=refs[refidx];refidx+=1
                assert rr['seed']==seed and rr['fold']==fold and rr['operator']==op and rr['fit_sources']==train_names
                for k in ref:close(ref[k],rr['state'][k],1e-12,'reference_state')
                for mode in range(2):
                    target=f if mode==0 else 1-f;ro=refpredict(oe[target,vi],ref);rn=refpredict(ne[target],ref)
                    for a in range(3):rebuilt['old_references'][si,f,a,mode,vi,:]=ro[a]
                    rebuilt['replay_references'][group,f,:,mode]=rn
                for ri,recipe in enumerate(RECIPES):
                    for ai,arm in enumerate(ARMS):
                        ident=dict(seed=seed,fold=fold,operator=op,recipe=recipe,arm=arm);record=saved[stateidx];stateidx+=1
                        for k,v in ident.items():assert record[k]==v
                        assert record['fit_sources']==train_names and record['evaluation_sources']==val_names
                        x=ox[ai][f,ti].reshape(-1,ox[ai].shape[-1]);errors=[]
                        for lam in cfg['lambda_grid']:
                            loss=np.full(len(y),np.nan)
                            for inner in range(3):
                                valid=assign==inner;train=~valid;assert train.sum()==96 and valid.sum()==48
                                ss=solve(x[train],y[train],e[train],recipe,lam,dict(**ident,stage='inner',inner_fold=inner,penalty=lam))
                                loss[valid]=abs(predict(x[valid],e[valid],ss)-y[valid])
                            errors.append(float(np.mean([np.mean(loss[j*8:(j+1)*8]) for j in range(18)])))
                        close(errors,record['inner_mae'],TOL_INNER,'independent_inner_mae')
                        chosen=max(l for l,v in zip(cfg['lambda_grid'],errors) if v<=min(errors)+1e-12)
                        ss=record['state'];assert chosen==ss['penalty'],('INDEPENDENT_LAMBDA_SELECTION',ident,errors,record['inner_mae'],chosen,ss['penalty'])
                        prodchosen=max(l for l,v in zip(cfg['lambda_grid'],record['inner_mae']) if v<=min(record['inner_mae'])+1e-12);assert chosen==prodchosen
                        selection.append(dict(**ident,chosen=chosen,independent_mae=errors))
                        own=solve(x,y,e,recipe,chosen,dict(**ident,stage='outer',penalty=chosen))
                        assert ss['recipe']==recipe and ss['energy']==recipe.startswith('energy')
                        for key in ['mean','std','target_scale','energy_scale']:close(own[key],ss[key],1e-12,'training_scales')
                        matrix,target,_=transform(x,y,e,ss['energy']);theta=np.r_[ss['intercept'],ss['coefficient']]
                        objective,gradient=objgrad(theta,matrix,target,chosen,recipe.endswith('huber'),cfg['huber_delta'])
                        g=float(np.max(abs(gradient)));producer_grad.append(g)
                        assert ss['solver']['success'] and g<=cfg['gradient_accept']
                        assert ss['solver']['method']==('L-BFGS-B' if recipe.endswith('huber') else 'linear_solve')
                        assert 0<=ss['solver']['iterations']<=cfg['optimizer']['maxiter']
                        close(objective,ss['solver']['objective'],1e-12,'saved_objective');close(g,ss['solver']['gradient_inf'],1e-12,'saved_gradient')
                        assert objective-own['objective']<=TOL_OBJECTIVE,('independent_objective_gap',objective-own['objective'])
                        maxerr['independent_objective_gap']=max(maxerr.get('independent_objective_gap',0),abs(objective-own['objective']))
                        for mode in range(2):
                            target=f if mode==0 else 1-f;xx=ox[ai][target,vi];ee=oe[target,vi];xn=nx[ai][target];en=ne[target]
                            a=predict(xx,ee,ss);b=predict(xn,en,ss)
                            close(a,predict(xx,ee,own),TOL_RAW_PRED,'independent_old_prediction');close(b,predict(xn,en,own),TOL_RAW_PRED,'independent_replay_prediction')
                            rebuilt['old_predictions'][si,f,ri,ai,mode,vi,:]=a;rebuilt['replay_predictions'][group,f,ri,ai,mode]=b
            event=dict(seed=seed,fold=fold,audit_counts=counts.copy(),elapsed=time.monotonic()-start)
            with progress.open('a') as fp:fp.write(json.dumps(event)+'\n')
            print(json.dumps(event),flush=True)
    assert ledger==actual_ledger and counts=={'readout':3744,'reference':48}
    assert AUDIT_COST=={'readout_fit_attempts':3744,'reference_estimates':48}
    assert max(producer_grad)<=receipt['max_gradient_inf']+1e-12<=cfg['gradient_accept']+1e-12
    assert receipt['max_iterations']<=cfg['optimizer']['maxiter']
    assert receipt['charged_fits']==counts and receipt['total_estimates']==3792 and receipt['prediction_count']==101376 and receipt['reference_prediction_count']==25344
    for k,v in rebuilt.items():close(v,arrays_saved[k],1e-12,'saved_'+k)
    result=dict(status='EXPLORATORY_REPLAY_COMPLETE',encoder_forwards=0,cumulative_forwards=3978,readout_fits=3744,reference_estimates=48,scope=cfg['scope'],datasets={},replacement='NOT_ASSESSED')
    result['datasets']['development_oof']=summary(rebuilt['old_predictions'],rebuilt['old_references'],oy,oldnames,cfg)
    result['datasets']['exposed16_replay']=summary(rebuilt['replay_predictions'],rebuilt['replay_references'],ny,newnames,cfg)
    nsummary=0
    def compare(a,b,path=''):
        nonlocal nsummary
        if isinstance(a,dict):
            assert set(a)==set(b),(path,set(a)^set(b))
            for k in a:compare(a[k],b[k],path+'/'+k)
        elif isinstance(a,list):
            assert len(a)==len(b),path
            for i,(aa,bb) in enumerate(zip(a,b)):compare(aa,bb,path+'/'+str(i))
        elif isinstance(a,(float,int)) and not isinstance(a,bool):close(a,b,2e-12,'summary');nsummary+=1
        else:assert a==b,(path,a,b)
    compare(result,read(run/'results.json'))
    for pp,h in snapshots.items():assert sha(pp)==h,pp
    return dict(status='PASS_INDEPENDENT_CALIBRATION_REPLAY_AUDIT',auditor_sha256=sha(__file__),audit_encoder_forwards=0,audit_readout_fits=3744,audit_reference_estimates=48,audit_seconds=time.monotonic()-start,audit_solver='Augmented least squares and Huber IRLS; intercept-first independent design and explicit loss/gradient',audit_irls_max_iterations=max(fit_iterations),independent_selection=selection,tolerances=dict(inner_mae=TOL_INNER,independent_prediction=TOL_RAW_PRED,objective_gap=TOL_OBJECTIVE,irls_gradient=AUDIT_IRLS_GRAD,saved_state_replay=1e-12,summary=2e-12),outer_states_checked=288,readout_predictions_checked=101376,reference_predictions_checked=25344,summary_numeric_values=nsummary,maximum_errors=maxerr,inputs_unchanged=True,input_sha256=snapshots,summary=result,scope='Both cohorts exposed. Fixed design source bootstrap descriptive only; fit audit is verification cost, not new evidence. Original frozen conclusions unchanged, no real anomaly detection or replacement assessment.')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--repo',required=True,type=Path);ap.add_argument('--run',required=True,type=Path);ap.add_argument('--output',required=True,type=Path);ap.add_argument('--refit-protocol',type=Path);a=ap.parse_args();assert not a.output.exists()
    progress=a.output.with_suffix('.progress.jsonl');assert not progress.exists();started=time.monotonic()
    try:r=audit(a.repo,a.run,progress,a.refit_protocol)
    except Exception as e:
        r=dict(status='FAIL',error=repr(e),traceback=traceback.format_exc(),auditor_sha256=sha(__file__),audit_encoder_forwards=0,audit_seconds=time.monotonic()-started,audit_cost=AUDIT_COST)
        a.output.write_text(json.dumps(r,indent=2)+'\n');raise
    a.output.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in r.items() if k not in ['summary','input_sha256','independent_selection']},indent=2))
