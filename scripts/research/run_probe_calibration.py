"""Bounded CPU factorial replay. All outcomes remain exploratory development evidence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from research.diagnostics.probe_refit import build_arrays,design
from research.diagnostics.probe_calibration import fit,apply,reference_state,references,summarize,RECIPES,ARMS
P=ROOT/'research/outputs/probe_calibration_v1'


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
    with Path(p).open('x') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')

def verify():
    freeze=read(P/'freeze.json')
    for group in ('sources','inputs'):
        for rel,h in freeze[group].items():assert sha(ROOT/rel)==h,rel
    return freeze

def execute(output):
    import scipy
    cfg=read(P/'protocol.json');seal=verify()
    assert not output.exists(),'Fresh attempt required; no automatic retries'
    output.mkdir(parents=True);start=time.monotonic();ledger=(output/'fit_ledger.jsonl').open('x',buffering=1)
    counts=dict(readout=0,reference=0);states=[];reference_states=[];solvermax=0.;maxiters=0
    signal.signal(signal.SIGALRM,lambda *_: (_ for _ in ()).throw(RuntimeError('CPU_WALL_CAP')));signal.alarm(cfg['wall_seconds'])
    save(output/'attempt.json',dict(status='STARTED',encoder_forwards=0,freeze_sha256=sha(P/'freeze.json'),numpy=np.__version__,scipy=scipy.__version__,started_unix=time.time()))
    def charge(kind,identity):
        if counts[kind]>=cfg[kind+'_fit_cap']:raise RuntimeError('FIT_CAP')
        counts[kind]+=1;ledger.write(json.dumps(dict(kind=kind,n=counts[kind],identity=identity))+'\n')
    def fitted(x,y,e,recipe,penalty,identity):
        nonlocal solvermax,maxiters
        charge('readout',identity);state=fit(x,y,e,recipe,penalty,cfg)
        solvermax=max(solvermax,state['solver']['gradient_inf']);maxiters=max(maxiters,state['solver']['iterations']);return state
    try:
        oldbase=ROOT/'research/outputs/probe_transfer_v1/run';newbase=ROOT/'research/outputs/probe_confirmation_v1/run'
        oldnames=read(ROOT/'research/outputs/probe_refit_v1/run/inputs.json')['images']['capsules']
        newnames=[r['image'] for r in read(newbase/'manifest.json')['samples']]
        def records(base,names):return [read(base/'inference'/(hashlib.sha256(n.encode()).hexdigest()[:20]+'.json')) for n in names]
        oldx,oldp,olds,oldy=build_arrays(records(oldbase,oldnames),[.5,1.],cfg['shuffle_salt'])
        newx,newp,news,newy=build_arrays(records(newbase,newnames),[.5,1.],cfg['shuffle_salt'])
        splits=read(ROOT/'research/outputs/probe_refit_v1/run/splits.json')['capsules'];names=np.array(oldnames)
        opred=np.full((3,2,4,3,2,24,8),np.nan);npred=np.full((12,2,4,3,2,16,8),np.nan)
        oref=np.full((3,2,3,2,24,8),np.nan);nref=np.full((12,2,3,2,16,8),np.nan)
        for si,seed in enumerate(cfg['seeds']):
            split=splits[str(seed)];outer=np.array([split['outer'][n] for n in names])
            for fold in range(4):
                ti=np.flatnonzero(outer!=fold);vi=np.flatnonzero(outer==fold);group=4*si+fold
                assert len(ti)==18 and len(vi)==6 and set(names[ti]).isdisjoint(names[vi]) and set(oldnames).isdisjoint(newnames)
                inner=split['inner'][str(fold)];groups=np.repeat(names[ti],8);assign=np.array([inner[g] for g in groups])
                for family,operator in enumerate(('shift','flip')):
                    y=oldy[family,ti].reshape(-1);e=oldx[family,ti,:,24].reshape(-1)
                    for refname in ('train_median','energy_only'):charge('reference',dict(seed=seed,fold=fold,operator=operator,reference=refname))
                    ref=reference_state(y,e);reference_states.append(dict(seed=seed,fold=fold,operator=operator,fit_sources=names[ti].tolist(),state=ref))
                    for mode in range(2):
                        targetfamily=family if mode==0 else 1-family
                        ro=references(oldx[targetfamily,vi,:,24],ref);rn=references(newx[targetfamily,:,:,24],ref)
                        for a in range(3):oref[si,family,a,mode,vi,:]=ro[a]
                        nref[group,family,:,mode]=rn
                    for recipeidx,recipe in enumerate(RECIPES):
                        for armidx,arm in enumerate(ARMS):
                            full=design(oldx[family],oldp,olds,'dedup_nested',arm);x=full[ti].reshape(-1,full.shape[-1]);errors=[]
                            ident=dict(seed=seed,fold=fold,operator=operator,recipe=recipe,arm=arm)
                            for penalty in cfg['lambda_grid']:
                                ae=np.full(len(y),np.nan)
                                for infold in range(3):
                                    valid=assign==infold;train=~valid;assert set(groups[train]).isdisjoint(groups[valid])
                                    state=fitted(x[train],y[train],e[train],recipe,penalty,dict(**ident,stage='inner',inner_fold=infold,penalty=penalty))
                                    ae[valid]=np.abs(apply(x[valid],e[valid],state)-y[valid])
                                assert np.isfinite(ae).all();errors.append(float(np.mean([ae[groups==g].mean() for g in sorted(set(groups))])))
                            best=min(errors);penalty=max(l for l,v in zip(cfg['lambda_grid'],errors) if v<=best+1e-12)
                            state=fitted(x,y,e,recipe,penalty,dict(**ident,stage='outer',penalty=penalty))
                            states.append(dict(**ident,inner_mae=errors,state=state,fit_sources=names[ti].tolist(),evaluation_sources=names[vi].tolist()))
                            for mode in range(2):
                                targetfamily=family if mode==0 else 1-family
                                a=design(oldx[targetfamily],oldp,olds,'dedup_nested',arm)[vi]
                                b=design(newx[targetfamily],newp,news,'dedup_nested',arm)
                                opred[si,family,recipeidx,armidx,mode,vi,:]=apply(a,oldx[targetfamily,vi,:,24],state)
                                npred[group,family,recipeidx,armidx,mode]=apply(b,newx[targetfamily,:,:,24],state)
                print(json.dumps(dict(seed=seed,fold=fold,charged=counts,elapsed=time.monotonic()-start)),flush=True)
        assert counts==dict(readout=3744,reference=48) and len(states)==288 and len(reference_states)==24
        assert all(np.isfinite(a).all() for a in (opred,npred,oref,nref))
        result=dict(status='EXPLORATORY_REPLAY_COMPLETE',encoder_forwards=0,cumulative_forwards=3978,readout_fits=counts['readout'],reference_estimates=counts['reference'],
            scope=cfg['scope'],datasets=dict(development_oof=summarize(opred,oref,oldy,oldnames,cfg),exposed16_replay=summarize(npred,nref,newy,newnames,cfg)),replacement='NOT_ASSESSED')
        verify();np.savez_compressed(output/'predictions.npz',old_predictions=opred,replay_predictions=npred,old_references=oref,replay_references=nref,old_targets=oldy,replay_targets=newy)
        save(output/'states.json',dict(readouts=states,references=reference_states));save(output/'results.json',result)
        assert time.monotonic()-start<=cfg['wall_seconds'],'CPU_WALL_CAP'
        save(output/'receipt.json',dict(status='CPU_COMPLETE',encoder_forwards=0,charged_fits=counts,total_estimates=sum(counts.values()),prediction_count=opred.size+npred.size,
            reference_prediction_count=oref.size+nref.size,seconds=time.monotonic()-start,max_gradient_inf=solvermax,max_iterations=maxiters,inputs_unchanged=True,
            freeze_sha256=sha(P/'freeze.json'),outputs_sha256={n:sha(output/n) for n in ('predictions.npz','states.json','results.json','fit_ledger.jsonl')}))
    except BaseException as exc:
        save(output/'failure.json',dict(status='STOP_ENGINEERING',error=repr(exc),charged_fits=counts,seconds=time.monotonic()-start,encoder_forwards=0));raise
    finally:signal.alarm(0);ledger.close()
    print(json.dumps(read(output/'receipt.json')),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);execute(p.parse_args().output)
