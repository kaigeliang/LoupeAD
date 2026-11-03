"""Bounded post-hoc CPU diagnosis of already observed probe direction effects.
No encoder, refitting, selector training, outcome-dependent bins or efficacy gate.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from research.diagnostics.probe_refit import build_arrays,DROP
from research.diagnostics.probe_transfer import CONTROL_COLUMNS


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
    with Path(p).open('x') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def gain(a,b):return None if a<=1e-12 else float(1-b/a)

def source_mean(values,mask=None):
    """Each image gets equal weight; rows are not independent observations."""
    if mask is None:return np.mean(values,axis=-1)
    counts=mask.sum(axis=1);valid=counts>0
    return (values*mask).sum(axis=1)[valid]/counts[valid]

def summarize_loss(loss,mask=None):
    means={a:float(source_mean(v,mask).mean()) for a,v in loss.items()}
    return dict(mae=means,relative_gain=gain(means['simple'],means['probe']),
        absolute_mae_reduction=means['simple']-means['probe'],
        vs_shuffle=gain(means['shuffle'],means['probe']),
        simple_vs_train_mean=gain(means['train_mean'],means['simple']),
        simple_vs_zero=gain(means['zero'],means['simple']),
        source_count=len(source_mean(loss['simple'],mask)),
        source_wins=int((source_mean(loss['simple'],mask)>source_mean(loss['probe'],mask)).sum()))

def structural_features(records):
    result={k:[] for k in ('clean_roi_mean','gray_std','mean_gradient','global_keep_fraction')}
    for r in records:
        c=np.array([a['controls'] for a in r['anchors']])
        vals=[c[:,0],c[:,7],(c[:,8]+c[:,9])/2,c[:,18]]
        for name,v in zip(result,vals):result[name].append(np.repeat(v,2))
    return {k:np.array(v) for k,v in result.items()}

def diagnose(repo,output):
    start=time.monotonic();base=repo/'research/outputs/probe_confirmation_v1';plan=read(base/'direction_diagnostic/plan.json')
    for rel,h in plan['input_sha256'].items():assert sha(repo/rel)==h,rel
    for rel,h in plan['source_sha256'].items():assert sha(repo/rel)==h,rel
    assert not output.exists(),'Fresh output required'
    oldroot=repo/'research/outputs/probe_transfer_v1/run';newroot=base/'run'
    def records(root,names):
        return [read(root/'inference'/(hashlib.sha256(n.encode()).hexdigest()[:20]+'.json')) for n in names]
    oldnames=read(repo/'research/outputs/probe_refit_v1/run/inputs.json')['images']['capsules']
    newnames=[r['image'] for r in read(newroot/'manifest.json')['samples']]
    data={};oldrec=records(oldroot,oldnames);newrec=records(newroot,newnames)
    salt=read(base/'protocol.json')['shuffle_salt']
    for name,rec,names in [('development_oof',oldrec,oldnames),('new_sources',newrec,newnames)]:
        x,_,_,y=build_arrays(rec,[.5,1.],salt)
        data[name]=dict(names=names,x=np.delete(x,DROP,axis=-1),y=y,features=structural_features(rec))
    with np.load(repo/'research/outputs/probe_refit_v1/run/predictions.npz') as z:
        # class,repeat,training-family,recipe,arm,mode,source,row
        oldpred=z['predictions'][1,:,:,2];np.testing.assert_allclose(z['targets'][1],data['development_oof']['y'],atol=0,rtol=0)
    with np.load(newroot/'predictions.npz') as z:
        newpred=z['predictions'];np.testing.assert_allclose(z['targets'],data['new_sources']['y'],atol=0,rtol=0)
    states=read(newroot/'models.json')['states'];keys=sorted({(r['seed'],r['fold']) for r in states})
    assert len(keys)==12 and len(states)==72
    features=[v for i,v in enumerate(CONTROL_COLUMNS) if i not in DROP]
    medians={k:float(np.median(v[:,::2])) for k,v in data['development_oof']['features'].items()}
    result=dict(status='POSTHOC_DESCRIPTIVE_DIAGNOSIS',new_encoder_forwards=0,new_fits=0,
        cumulative_scientific_forwards=3978,original_verdict='INCONCLUSIVE',replacement='NOT_ASSESSED',
        warning=plan['scope'],structural_cutoffs=medians,datasets={})
    allsource=[]
    for dataset,d in data.items():
        n=len(d['names']);old=dataset=='development_oof';pred=oldpred if old else newpred
        summary={};direction_losses={}
        for family,operator in enumerate(('shift','flip')):
            # Original training-group means and distribution references: no re-fitting.
            matched=[r for r in states if r['train_operator']==operator and r['arm']=='simple']
            for mode,modename in enumerate(('same','cross')):
                targetfamily=family if mode==0 else 1-family;target=d['y'][targetfamily]
                errors=np.abs(pred[:,family,:,mode]-target[None,None,:,:])
                loss={arm:errors[:,a].mean(axis=0) for a,arm in enumerate(('simple','probe','shuffle'))}
                constant=np.full((12,n,8),np.nan)
                outside=np.full((12,n,8,len(features)),np.nan);shift=np.full_like(outside,np.nan);constant_change=np.full_like(outside,np.nan)
                model_rows=[]
                for k,r in enumerate(matched):
                    ti=[oldnames.index(s) for s in r['fit_sources']]
                    train=data['development_oof']['x'][family,ti].reshape(-1,len(features))
                    ev=[d['names'].index(s) for s in r['evaluation_sources']] if old else list(range(n))
                    mu=train.mean(axis=0);sd=train.std(axis=0);active=sd>=1e-12
                    np.testing.assert_allclose(mu,r['model_state']['mean'],atol=1e-12,rtol=0)
                    np.testing.assert_allclose(np.where(active,sd,1.),r['model_state']['std'],atol=1e-12,rtol=0)
                    np.testing.assert_allclose(data['development_oof']['y'][family,ti].mean(),r['model_state']['intercept'],atol=1e-12,rtol=0)
                    lo,hi=np.quantile(train,[.01,.99],axis=0);v=d['x'][targetfamily,ev]
                    outside[k,ev]=np.where(active,(v<lo)|(v>hi),np.abs(v-mu)>1e-12)
                    # Constant features have no standardized scale; report changed fraction separately.
                    shift[k,ev]=np.where(active,np.abs((v-mu)/np.where(active,sd,1.)),np.nan)
                    constant_change[k,ev]=np.where(~active,np.abs(v-mu)>1e-12,np.nan)
                    constant[k,ev]=np.abs(target[ev]-r['model_state']['intercept'])
                    ki=keys.index((r['seed'],r['fold']));ri=(17,29,43).index(r['seed'])
                    pp=pred[ri if old else ki,family,:,mode][:,ev]
                    ll=np.abs(pp-target[ev][None]).mean(axis=(1,2))
                    model_rows.append(dict(seed=r['seed'],fold=r['fold'],sources=len(ev),relative_gain=gain(ll[0],ll[1])))
                with np.errstate(invalid='ignore'):
                    # Exactly 3 valid model states per old source; all 12 per new source.
                    counts=np.isfinite(constant).sum(axis=0);assert np.all(counts==(3 if old else 12))
                    loss['train_mean']=np.nansum(constant,axis=0)/counts
                    loss['zero']=np.abs(target)
                    of=np.nansum(outside,axis=0)/counts[:,:,None]
                name=operator+'->'+('shift','flip')[targetfamily];direction_losses[name]=loss
                byfeature=[]
                for j,f in enumerate(features):
                    zz=shift[:,:,:,j];cc=constant_change[:,:,:,j]
                    byfeature.append(dict(feature=f,outside_train_p01_p99=float(of[:,:,j].mean()),
                        mean_abs_train_z=float(zz[np.isfinite(zz)].mean()) if np.isfinite(zz).any() else None,
                        constant_change_fraction=float(cc[np.isfinite(cc)].mean()) if np.isfinite(cc).any() else None))
                row=summarize_loss(loss)
                row.update(target=dict(mean=float(target.mean()),mean_absolute=float(np.abs(target).mean()),std=float(target.std()),
                    iqr=float(np.diff(np.quantile(target,[.25,.75]))[0]),positive_fraction=float((target>0).mean())),
                    models=model_rows,domain=dict(mean_feature_outside_fraction=float(of.mean()),features=byfeature),strata={})
                for f,threshold in medians.items():
                    row['strata'][f]={}
                    for side in ('low','high'):
                        mask=d['features'][f]<=threshold if side=='low' else d['features'][f]>threshold
                        support=int(mask.any(axis=1).sum());nn=int(mask.sum())
                        row['strata'][f][side]=dict(status='DESCRIPTIVE' if support>=3 else 'INSUFFICIENT_SUPPORT',rows=nn,unique_anchors=nn//2,sources=support,
                            **(dict(summary=summarize_loss(loss,mask)) if support>=3 else {}))
                for i,image in enumerate(d['names']):
                    allsource.append(dict(dataset=dataset,direction=name,image=image,
                        **{a:float(v[i].mean()) for a,v in loss.items()},
                        control_outside_fraction=float(of[i].mean()),
                        features={f:float(v[i].mean()) for f,v in d['features'].items()}))
                summary[name]=row
        # Same / cross averaged loss endpoint matches preceding experiments exactly.
        pooled={}
        for mode,names in [('same',['shift->shift','flip->flip']),('cross',['shift->flip','flip->shift'])]:
            pooled[mode]=summarize_loss({a:np.mean([direction_losses[z][a] for z in names],axis=0) for a in direction_losses[names[0]]})
        result['datasets'][dataset]=dict(sources=n,directions=summary,pooled=pooled)
    oldexpected=read(repo/'research/outputs/probe_refit_v1/run/results.json')['recipes']['dedup_nested']
    newexpected=read(newroot/'results.json')['metrics']
    for mode in ('same','cross'):
        np.testing.assert_allclose(result['datasets']['development_oof']['pooled'][mode]['relative_gain'],oldexpected[mode]['class_results']['capsules']['relative_improvement'],atol=1e-12,rtol=0)
        np.testing.assert_allclose(result['datasets']['new_sources']['pooled'][mode]['relative_gain'],newexpected[mode]['relative_improvement'],atol=1e-12,rtol=0)
    for rel,h in plan['input_sha256'].items():assert sha(repo/rel)==h,rel
    output.mkdir(parents=True);write(output/'results.json',result)
    with (output/'source_losses.jsonl').open('x') as f:
        for row in allsource:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    write(output/'receipt.json',dict(status='COMPLETE_CPU_DIAGNOSIS',encoder_forwards=0,new_fits=0,source_rows=len(allsource),seconds=time.monotonic()-start,
        plan_sha256=sha(base/'direction_diagnostic/plan.json'),script_sha256=sha(Path(__file__)),
        input_sha256=plan['input_sha256'],outputs_sha256={n:sha(output/n) for n in ['results.json','source_losses.jsonl']},inputs_unchanged=True))
    print(json.dumps({k:v['pooled'] for k,v in result['datasets'].items()},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,default=ROOT);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();diagnose(a.repo,a.output)
