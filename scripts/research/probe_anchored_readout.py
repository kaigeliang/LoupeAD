"""Frozen 2x2 CPU diagnostic: PCA/random16 x joint/scalar-anchored readout.

prepare runs synthetic gradient/offset checks and freezes dependencies before fits.
run reuses source-only transforms and scalar models; evaluate changes no old files.
No target GT, labels or target moments enter any model transformation or fit.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,hashlib,json,sys,time,warnings
from pathlib import Path
import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
import probe_supervision_readout as base

ARMS=('SCALAR','JOINT_PCA16','ANCHOR_PCA16','JOINT_RANDOM16','ANCHOR_RANDOM16')
CONTRASTS={'primary_anchor_vs_scalar':{'ANCHOR_PCA16':1,'SCALAR':-1},
 'anchor_vs_joint_pca':{'ANCHOR_PCA16':1,'JOINT_PCA16':-1},
 'joint_pca_vs_random':{'JOINT_PCA16':1,'JOINT_RANDOM16':-1},
 'anchor_pca_vs_random':{'ANCHOR_PCA16':1,'ANCHOR_RANDOM16':-1}}
base.ARMS=ARMS;base.CONTRASTS=CONTRASTS
read,save,sha,table=base.read,base.save,base.sha,base.table


def objective(beta,x,y,w,offset):
    z=offset+x@beta
    return ((w*(np.logaddexp(0,z)-y*z)).sum()+.5*(beta@beta))/w.sum(),(x.T@(w*(expit(z)-y))+beta)/w.sum()


def fit_offset(x,y,w,offset):
    result=minimize(objective,np.zeros(x.shape[1]),args=(x,y,w,offset),jac=True,method='L-BFGS-B',
                    options={'maxiter':3000,'gtol':1e-9,'ftol':1e-14,'maxls':50})
    assert result.success,result.message
    assert np.max(abs(result.jac))<1e-6
    return result


def preflight():
    rng=np.random.default_rng(91);x=rng.normal(size=(80,4));y=rng.integers(0,2,80);w=rng.uniform(.2,2,80);o=rng.normal(size=80);b=rng.normal(size=4)
    _,g=objective(b,x,y,w,o);eps=1e-6
    finite=np.array([(objective(b+np.eye(4)[i]*eps,x,y,w,o)[0]-objective(b-np.eye(4)[i]*eps,x,y,w,o)[0])/(2*eps) for i in range(4)])
    err=float(np.max(abs(g-finite)));assert err<1e-8
    z=fit_offset(np.zeros_like(x),y,w,o);assert np.array_equal(z.x,np.zeros(4))
    fitted=fit_offset(x,y,w,np.zeros(80))
    sk=LogisticRegression(C=1,fit_intercept=False,tol=1e-10,max_iter=3000).fit(x,y,sample_weight=w)
    parity=float(np.max(abs(fitted.x-sk.coef_[0])));assert parity<1e-5
    return dict(gradient_max_error=err,zero_direction_preserves_offset=True,sklearn_zero_offset_coef_error=parity)


def configure(repo,matched,stage):
    assert not stage.exists();old=repo/'research/outputs/supervision_readout_control_v1'
    prior=read(old/'protocol.json');inputs=dict(prior['input_sha256'])
    deps=[Path(__file__).resolve(),Path(base.__file__).resolve(),old/'protocol.json',old/'split_plan.json',old/'run/receipt.json',old/'audit.json',old/'run/scores.npz']+sorted((old/'run/models').glob('*.npz'))
    for f in deps:inputs[str(f.resolve())]=sha(f)
    for f,h in inputs.items():assert sha(f)==h
    for f,h in read(old/'run/receipt.json')['artifacts'].items():assert sha(old/'run'/f)==h
    checks=preflight();rows,loc,sc,u,prior_scores=base.load(repo,matched)
    plan=read(old/'split_plan.json')
    for regime,group,tr,te in base.splits(rows):
        entry=next(s for s in plan if s['regime']==regime and s['group']==group)
        yy,w=base.targets(rows,loc,tr)
        assert hashlib.sha256(w.tobytes()).hexdigest()==entry['weights_sha256']
        assert sorted({rows[i]['image'] for i in np.flatnonzero(tr)})==entry['train_originals']
        assert not set(entry['train_originals'])&set(entry['test_originals'])
    stage.mkdir()
    save(stage/'protocol.json',dict(status='FROZEN_BEFORE_FITS',input_sha256=inputs,arms=ARMS,contrasts=CONTRASTS,fits=44,
      runtime=dict(numpy=np.__version__,scipy=scipy.__version__,sklearn=base.sklearn.__version__),preflight=checks,
      budget='Same 960 originals/11520 observations and original weights; same IDs within all 11 prior splits. GROUP5 train768 originals, LOCO760-810. No target-label tuning; old six-class development, not confirmation.',
      transforms='Reuse saved source StandardScaler/PCA16, not new PCA fit. Random16 is one fixed Gaussian QR orthogonal projection seed20261029 of384 standardized direction channels; source-only projected centering/std, /4. Both16D direction blocks have total source variance1; their covariance spectra/information differ.',
      supervision='Source IMAGE labels only. GT for posthoc subgroup/protection evaluation only. Source scalar model from same training split reused as fixed offset; in-sample source offset, no extra originals or target information.',
      learner='JOINT: same previous C1,lbfgs,tol1e-6,max_iter3000. ANCHOR: fixed scalar coefficient/intercept; 16 direction coefficients, no new intercept. Min weighted sum logistic loss + ||beta||^2/2, divided by weight sum. L-BFGS-B gtol1e-9,ftol1e-14,maxiter3000. No parameter/seed sweep.',
      primary='ANCHOR_PCA16 versus SCALAR in LOCO; other arms are mechanism controls, not fallback method selection.',
      gates={'information':'LOCO within-fold small AUC delta>0 and conditional paired-original bootstrap95% lower>0; macro pAUC05>=SCALAR; every class small AUC>=SCALAR.',
             'protection':'At historical test-normal rank95 oracle, no additional FP, zero new small FN and zero prior small component hits lost relative to EACH of RAW_HF and SCALAR.',
             'promotion':'All above required for development qualification only. No independent validation or deployment claim. Fixed scalar offset does NOT guarantee ordering/recall protection.'},
      audit='Replay saved model logits; sorted-negative rank AUC/ROC integration metrics, decision and summary recomputation. Same-author arithmetic check, no independent refit or bootstrap reimplementation.',
      resources={'CPU_threads':2,'GPU_calls':0,'encoder_calls':0,'wall_limit_seconds':1800},
      stop='Stop on nonconvergence, hash/anchor parity failure; no retry hyperparameters. One fixed matrix; report negatives without selecting another winner.'))
    print(json.dumps(dict(status='PREPARED',fits=44,preflight=checks)))


def run(repo,matched,stage):
    p=read(stage/'protocol.json');out=stage/'run';assert not out.exists()
    for f,h in p['input_sha256'].items():assert sha(f)==h,f
    assert p['runtime']==dict(numpy=np.__version__,scipy=scipy.__version__,sklearn=base.sklearn.__version__)
    prior=repo/'research/outputs/supervision_readout_control_v1';plan=read(prior/'split_plan.json')
    rows,loc,scalar,u,old=base.load(repo,matched);raw=np.column_stack([scalar,u]);prior_z=dict(np.load(prior/'run/scores.npz'))
    pred={r:np.full((len(rows),5),np.nan) for r in ('GROUP5','LOCO')};audits=[];started=time.monotonic()
    random_matrix=np.linalg.qr(np.random.default_rng(20261029).normal(size=(384,16)),mode='reduced')[0]
    assert np.max(abs(random_matrix.T@random_matrix-np.eye(16)))<1e-12
    out.mkdir();(out/'models').mkdir();warnings.simplefilter('error',ConvergenceWarning)
    try:
        for regime,group,tr,te in base.splits(rows):
            state=dict(np.load(prior/'run/models'/(regime+'_'+group+'.npz')))
            xx=(raw-state['scaler_mean'])/state['scaler_scale'];sc=xx[:,:2]
            pc=(xx[:,2:]-state['pca_mean'])@state['pca_components'].T/state['pca_scale']/4
            rp=xx[:,2:]@random_matrix;rpmean=rp[tr].mean(0);rpstd=rp[tr].std(0);assert (rpstd>0).all();rp=(rp-rpmean)/rpstd/4
            for x in (pc,rp):assert abs(x[tr].var(0).sum()-1)<1e-12
            labels,w=base.targets(rows,loc,tr);y=labels['IMAGE']
            entry=next(s for s in plan if s['regime']==regime and s['group']==group)
            assert hashlib.sha256(w.tobytes()).hexdigest()==entry['weights_sha256']
            scalar_coef=state['IMAGE__SCALAR_coef'];scalar_intercept=state['IMAGE__SCALAR_intercept'][0]
            offset=sc@scalar_coef+scalar_intercept;pred[regime][te,0]=expit(offset[te])
            assert np.max(abs(pred[regime][te,0]-prior_z[regime][te,0]))<1e-12
            saved={k:state[k] for k in ('scaler_mean','scaler_scale','pca_mean','pca_components','pca_scale','train_indices','test_indices')}
            saved.update(random_matrix=random_matrix,random_mean=rpmean,random_scale=rpstd,scalar_coef=scalar_coef,scalar_intercept=np.array([scalar_intercept]))
            for rep,x in [('PCA16',pc),('RANDOM16',rp)]:
                for mode in ('JOINT','ANCHOR'):
                    assert time.monotonic()-started<p['resources']['wall_limit_seconds']
                    arm=mode+'_'+rep;design=np.column_stack([sc,x])
                    if mode=='JOINT':
                        model=LogisticRegression(C=1,solver='lbfgs',tol=1e-6,max_iter=3000).fit(design[tr],y,sample_weight=w)
                        coef=model.coef_[0];intercept=model.intercept_[0];iterations=int(model.n_iter_[0]);grad=-1.
                    else:
                        fit=fit_offset(x[tr],y,w,offset[tr]);coef=np.r_[scalar_coef,fit.x];intercept=scalar_intercept;iterations=int(fit.nit);grad=float(np.max(abs(fit.jac)))
                    logit=design[te]@coef+intercept;z=expit(logit);pred[regime][te,ARMS.index(arm)]=z
                    saved[arm+'_coef']=coef;saved[arm+'_intercept']=np.array([intercept])
                    replay=np.sum(design[te]*coef[None,:],axis=1)+intercept
                    assert np.max(abs(expit(replay)-z))<1e-12
                    if arm=='JOINT_PCA16':assert np.max(abs(z-prior_z[regime][te,3]))<1e-10
                    audits.append(dict(regime=regime,group=group,arm=arm,train_rows=int(tr.sum()),weight_sum=float(w.sum()),iterations=iterations,
                      gradient_inf=grad,direction_variance=float(x[tr].var(0).sum()),scalar_coef_shift=float(np.linalg.norm(coef[:2]-scalar_coef)),
                      direction_logit_std=float((x[te]@coef[2:]).std())))
            np.savez_compressed(out/'models'/(regime+'_'+group+'.npz'),**saved)
            print(json.dumps(dict(regime=regime,group=group,fits=len(audits),seconds=time.monotonic()-started)),flush=True)
        assert len(audits)==44 and all(np.isfinite(z).all() for z in pred.values())
        np.savez_compressed(out/'scores.npz',**pred);table(out/'fit_audit.csv',audits)
        metrics,summary,decisions,cells=base.evaluate(rows,loc,pred,old['GROUP5'][:,0])
        table(out/'metrics.csv',metrics);table(out/'summary.csv',summary);np.savez_compressed(out/'oracle_decisions.npz',**decisions)
        save(out/'bootstrap.json',base.bootstrap(rows,pred,cells))
        small=np.array([r['has_small'] for r in rows]);hits=np.array([r['small_hits'] for r in rows]);protection=[]
        for regime,d in decisions.items():
            for ai,arm in enumerate(ARMS):
                protection.append(dict(regime=regime,arm=arm,new_small_FN_vs_scalar=int((d[:,0]&~d[:,ai]&small).sum()),
                    rescued_small_FN_vs_scalar=int((~d[:,0]&d[:,ai]&small).sum()),old_small_hits_lost_vs_scalar=int((d[:,0]*~d[:,ai]*hits).sum())))
        table(out/'scalar_protection.csv',protection)
        def result(arm,scope='all'):return next(r for r in summary if r['regime']=='LOCO' and r['class_name']==scope and r['arm']==arm and r['cohort']=='all_small')
        a,b=result('ANCHOR_PCA16'),result('SCALAR');boot=read(out/'bootstrap.json')
        ci=next(x['CI95_pp'] for x in boot['intervals'] if x['contrast']=='primary_anchor_vs_scalar' and x['scope']=='LOCO')
        ps=next(x for x in protection if x['regime']=='LOCO' and x['arm']=='ANCHOR_PCA16')
        gates=dict(small_AUC_point=a['within_AUC']>b['within_AUC'],small_AUC_CI_lower=ci[0]>0,pAUC05=a['pAUROC05']>=b['pAUROC05'],
          every_class_AUC=all(result('ANCHOR_PCA16',c)['within_AUC']>=result('SCALAR',c)['within_AUC'] for c in sorted({r['class_name'] for r in rows})),
          FP=a['FP']<=b['FP'],raw_small_protection=a['new_small_FN']==0 and a['old_small_hits_lost']==0,
          scalar_small_protection=ps['new_small_FN_vs_scalar']==0 and ps['old_small_hits_lost_vs_scalar']==0)
        save(out/'gates.json',dict(primary='ANCHOR_PCA16',status='DEVELOPMENT_QUALIFIED_NOT_CONFIRMED' if all(gates.values()) else 'NO_GO_FIXED_ANCHORED_READOUT',gates=gates,small_AUC_delta_pp=100*(a['within_AUC']-b['within_AUC']),conditional_CI95_pp=ci,other_arms='Mechanism controls; no fallback winner selection'))
        for f,h in p['input_sha256'].items():assert sha(f)==h
        assert 'torch' not in sys.modules
        save(out/'receipt.json',dict(status='COMPLETE_CPU',fits=len(audits),GPU_calls=0,encoder_calls=0,protocol_sha256=sha(stage/'protocol.json'),
          wall_seconds=time.monotonic()-started,source_scalar_and_joint_pca_parity=True,input_hashes_unchanged=True,
          artifacts={str(f.relative_to(out)):sha(f) for f in out.rglob('*') if f.is_file()}))
        print(json.dumps(read(out/'gates.json')),flush=True)
    except BaseException as e:
        save(out/'failure.json',dict(error=repr(e),finished_fits=len(audits),GPU_calls=0));raise

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('mode',choices=['prepare','run'])
    for k in ('repo','matched','stage'):ap.add_argument('--'+k,type=Path,required=True)
    args=ap.parse_args();(configure if args.mode=='prepare' else run)(args.repo,args.matched,args.stage)
