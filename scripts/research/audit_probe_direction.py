"""Independent saved-array CPU audit for the post-hoc direction diagnosis.
No production imports, model fits, encoder calls, cutoffs learned from new outcomes.
Usage: python audit_probe_direction.py --repo SOURCE --run OUTPUT --output RECEIPT
"""
import argparse, hashlib, json, traceback
from pathlib import Path
import numpy as np

ARMS=['simple','probe','shuffle','train_mean','zero']
OPS=['shift','flip']
SEEDS=[17,29,43]
COLUMNS=['clean_roi_mean','clean_roi_max','clean_roi_std','image_margin','local_margin','clean_image_score','gray_mean','gray_std','gradient_y','gradient_x','red_mean','green_mean','blue_mean','red_std','green_std','blue_std','row','col','keep_fraction']+[f'probe_{i}_energy' for i in range(4)]+['challenge_strength','challenge_energy','challenge_changed_fraction','challenge_clipped_fraction']
KEEP=[i for i in range(27) if i not in [3,4,6,26]]
FEATURES=[COLUMNS[i] for i in KEEP]
STRUCT=['clean_roi_mean','gray_std','mean_gradient','global_keep_fraction']

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ratio(a,b):return None if a<=1e-12 else float((a-b)/a)

def reconstruct(root,names):
    xx=np.zeros((2,len(names),8,23));yy=np.zeros((2,len(names),8))
    struct={s:np.zeros((len(names),8)) for s in STRUCT}
    for i,name in enumerate(names):
        r=read(root/'inference'/(hashlib.sha256(name.encode()).hexdigest()[:20]+'.json'))
        assert r['image']==name and len(r['anchors'])==4
        for anchor,a in enumerate(r['anchors']):
            c=a['controls'];assert len(c)==19
            for k,strength in enumerate([.5,1.]):
                row=2*anchor+k
                for s,val in zip(STRUCT,[c[0],c[7],(c[8]+c[9])/2,c[18]]):struct[s][i,row]=val
                for family in range(2):
                    q=a['measures'][4+family*2+k]
                    raw=list(c)+[v['energy'] for v in a['measures'][:4]]+[strength,q['energy'],q['changed_fraction'],q['clipped_fraction']]
                    xx[family,i,row]=[raw[j] for j in KEEP];yy[family,i,row]=q['delta']
    return xx,yy,struct


def aggregate(loss,mask=None):
    # Explicit source weighting handles unequal numbers of selected anchors.
    src=[]
    for i in range(len(loss['simple'])):
        idx=np.arange(8) if mask is None else np.flatnonzero(mask[i])
        if len(idx):src.append({a:float(np.mean(loss[a][i,idx])) for a in ARMS})
    m={a:float(np.mean([r[a] for r in src])) for a in ARMS}
    return dict(mae=m,relative_gain=ratio(m['simple'],m['probe']),absolute_mae_reduction=m['simple']-m['probe'],vs_shuffle=ratio(m['shuffle'],m['probe']),simple_vs_train_mean=ratio(m['train_mean'],m['simple']),simple_vs_zero=ratio(m['zero'],m['simple']),source_count=len(src),source_wins=sum(s['simple']>s['probe'] for s in src))


def audit(repo,run,receipt):
    base=repo/'research/outputs';planpath=base/'probe_confirmation_v1/direction_diagnostic/plan.json'
    plan=read(planpath);prod=read(run/'results.json');runreceipt=read(run/'receipt.json')
    snapshots={}
    for group in ['input_sha256','source_sha256']:
        for rel,h in plan[group].items():
            assert sha(repo/rel)==h,rel;snapshots[str(repo/rel)]=h
    for p in [planpath,run/'results.json',run/'source_losses.jsonl',run/'receipt.json']:snapshots[str(p)]=sha(p)
    assert runreceipt['plan_sha256']==sha(planpath)
    assert runreceipt['script_sha256']==plan['source_sha256']['scripts/research/analyze_probe_direction.py']
    assert runreceipt['input_sha256']==plan['input_sha256'] and runreceipt['inputs_unchanged']
    assert runreceipt['encoder_forwards']==runreceipt['new_fits']==0
    for rel,h in runreceipt['outputs_sha256'].items():assert sha(run/rel)==h
    oldroot=base/'probe_transfer_v1/run';newroot=base/'probe_confirmation_v1/run';refit=base/'probe_refit_v1/run'
    oldnames=read(refit/'inputs.json')['images']['capsules'];newnames=[s['image'] for s in read(newroot/'manifest.json')['samples']]
    assert len(oldnames)==24 and len(newnames)==16 and not set(oldnames)&set(newnames)
    ox,oy,os=reconstruct(oldroot,oldnames);nx,ny,ns=reconstruct(newroot,newnames)
    with np.load(refit/'predictions.npz') as z:
        oldpred=z['predictions'][1,:,:,2].copy();assert np.array_equal(z['targets'][1],oy)
    with np.load(newroot/'predictions.npz') as z:
        newpred=z['predictions'].copy();assert np.array_equal(z['targets'],ny)
    assert oldpred.shape==(3,2,3,2,24,8) and newpred.shape==(12,2,3,2,16,8)
    states=read(newroot/'models.json')['states'];keys=sorted({(r['seed'],r['fold']) for r in states})
    assert len(keys)==12 and len(states)==72
    cutoffs={s:float(np.median([os[s][i,2*a] for i in range(24) for a in range(4)])) for s in STRUCT}
    expected=dict(status='POSTHOC_DESCRIPTIVE_DIAGNOSIS',new_encoder_forwards=0,new_fits=0,cumulative_scientific_forwards=3978,original_verdict='INCONCLUSIVE',replacement='NOT_ASSESSED',warning=plan['scope'],structural_cutoffs=cutoffs,datasets={})
    source_rows=[];model_checks=0;bin_checks=0
    for dataset,names,x,y,st,pred in [('development_oof',oldnames,ox,oy,os,oldpred),('new_sources',newnames,nx,ny,ns,newpred)]:
        old=dataset=='development_oof';n=len(names);directions={};direction_losses={}
        for f,operator in enumerate(OPS):
            models=[r for r in states if r['train_operator']==operator and r['arm']=='simple']
            assert len(models)==12
            for mode in range(2):
                target_f=f if mode==0 else 1-f;target=y[target_f];name=operator+'->'+OPS[target_f]
                per_source={a:[[] for i in names] for a in ARMS[:-1]}
                per_outside=[[] for i in names];z_values=[[] for j in FEATURES];c_values=[[] for j in FEATURES]
                model_rows=[]
                for model in models:
                    ti=[oldnames.index(s) for s in model['fit_sources']];ev=model['evaluation_sources'] if old else names
                    assert len(ti)==18 and len(set(ti))==18 and not set(model['fit_sources'])&set(ev)
                    if old:assert len(ev)==6 and set(ev)|set(model['fit_sources'])==set(oldnames)
                    train=np.concatenate([ox[f,i] for i in ti],axis=0);mu=train.mean(0);sd=train.std(0);active=sd>=1e-12
                    state=model['model_state'];intercept=float(np.mean([oy[f,i,r] for i in ti for r in range(8)]))
                    np.testing.assert_allclose(mu,state['mean'],rtol=0,atol=1e-12)
                    np.testing.assert_allclose(np.where(active,sd,1),state['std'],rtol=0,atol=1e-12)
                    assert abs(intercept-state['intercept'])<1e-12
                    low,high=np.percentile(train,[1,99],axis=0)
                    group=SEEDS.index(model['seed']) if old else keys.index((model['seed'],model['fold']))
                    model_loss=[[],[],[]]
                    for image in ev:
                        i=names.index(image);values=x[target_f,i]
                        for ai,arm in enumerate(ARMS[:3]):
                            err=np.abs(pred[group,f,ai,mode,i]-target[i]);per_source[arm][i].append(err);model_loss[ai].extend(err.tolist())
                        per_source['train_mean'][i].append(np.abs(target[i]-intercept))
                        outside=np.zeros((8,23))
                        for j in range(23):
                            if active[j]:
                                outside[:,j]=(values[:,j]<low[j])|(values[:,j]>high[j]);z_values[j].extend((abs(values[:,j]-mu[j])/sd[j]).tolist())
                            else:
                                changed=(abs(values[:,j]-mu[j])>1e-12);outside[:,j]=changed;c_values[j].extend(changed.astype(float).tolist())
                        per_outside[i].append(outside)
                    ml=[float(np.mean(v)) for v in model_loss]
                    model_rows.append(dict(seed=model['seed'],fold=model['fold'],sources=len(ev),relative_gain=ratio(ml[0],ml[1])));model_checks+=1
                loss={a:np.array([np.mean(rows,axis=0) for rows in per_source[a]]) for a in ARMS[:-1]}
                loss['zero']=abs(target)
                assert all(len(v)==(3 if old else 12) for v in per_source['simple'])
                outside=np.array([np.mean(v,axis=0) for v in per_outside])
                feature_rows=[dict(feature=feature,outside_train_p01_p99=float(outside[:,:,j].mean()),mean_abs_train_z=float(np.mean(z_values[j])) if z_values[j] else None,constant_change_fraction=float(np.mean(c_values[j])) if c_values[j] else None) for j,feature in enumerate(FEATURES)]
                q25,q75=np.percentile(target,[25,75]);row=aggregate(loss)
                row.update(target=dict(mean=float(target.mean()),mean_absolute=float(abs(target).mean()),std=float(target.std()),iqr=float(q75-q25),positive_fraction=float(np.mean(target>0))),models=model_rows,domain=dict(mean_feature_outside_fraction=float(outside.mean()),features=feature_rows),strata={})
                for s,t in cutoffs.items():
                    row['strata'][s]={}
                    for side in ['low','high']:
                        mask=st[s]<=t if side=='low' else st[s]>t;support=sum(bool(v.any()) for v in mask)
                        b=dict(status='DESCRIPTIVE' if support>=3 else 'INSUFFICIENT_SUPPORT',rows=int(mask.sum()),unique_anchors=int(mask.sum())//2,sources=support)
                        if support>=3:b['summary']=aggregate(loss,mask)
                        row['strata'][s][side]=b;bin_checks+=1
                for i,image in enumerate(names):source_rows.append(dict(dataset=dataset,direction=name,image=image,**{a:float(loss[a][i].mean()) for a in ARMS},control_outside_fraction=float(outside[i].mean()),features={s:float(st[s][i].mean()) for s in STRUCT}))
                directions[name]=row;direction_losses[name]=loss
        pooled={}
        for mode,directions_to_use in [('same',['shift->shift','flip->flip']),('cross',['shift->flip','flip->shift'])]:
            pooled[mode]=aggregate({a:(direction_losses[directions_to_use[0]][a]+direction_losses[directions_to_use[1]][a])/2 for a in ARMS})
        expected['datasets'][dataset]=dict(sources=n,directions=directions,pooled=pooled)
    count=0;max_error=0.
    def compare(a,b,path=''):
        nonlocal count,max_error
        if isinstance(a,dict):
            assert set(a)==set(b),(path,set(a)^set(b))
            for k in a:compare(a[k],b[k],path+'/'+k)
        elif isinstance(a,list):
            assert len(a)==len(b),path
            for i,(v,w) in enumerate(zip(a,b)):compare(v,w,path+'/'+str(i))
        elif isinstance(a,(int,float)) and not isinstance(a,bool):
            assert np.isfinite(a) and np.isfinite(b),path
            err=abs(a-b);max_error=max(max_error,float(err));assert err<=2e-12,(path,a,b,err);count+=1
        else:assert a==b,(path,a,b)
    compare(expected,prod)
    actual_rows=[json.loads(s) for s in (run/'source_losses.jsonl').read_text().splitlines()]
    compare(source_rows,actual_rows);assert len(source_rows)==160==runreceipt['source_rows']
    oldresult=read(refit/'results.json')['recipes']['dedup_nested'];newresult=read(newroot/'results.json')['metrics']
    for mode in ['same','cross']:
        compare(expected['datasets']['development_oof']['pooled'][mode]['relative_gain'],oldresult[mode]['class_results']['capsules']['relative_improvement'])
        compare(expected['datasets']['new_sources']['pooled'][mode]['relative_gain'],newresult[mode]['relative_improvement'])
    for p,h in snapshots.items():assert sha(p)==h,p
    return dict(status='PASS_INDEPENDENT_POSTHOC_DIRECTION_AUDIT',encoder_forwards=0,new_fits=0,inputs_unchanged=True,input_sha256=snapshots,auditor_sha256=sha(__file__),source_rows_checked=160,original_training_state_checks=model_checks,descriptive_strata_checked=bin_checks,numeric_values_checked=count,maximum_numeric_error=max_error,summary=expected,scope='Post-hoc descriptive only. Equal-source loss and marginal control tails; not independent confirmation, causal attribution, OOD probability, subgroup efficacy or baseline replacement. Existing INCONCLUSIVE verdict unchanged.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    assert not a.output.exists(),'Fresh receipt required'
    try:r=audit(a.repo,a.run,a.output)
    except Exception as e:
        r=dict(status='FAIL',error=repr(e),traceback=traceback.format_exc(),auditor_sha256=sha(__file__),encoder_forwards=0,new_fits=0)
        a.output.write_text(json.dumps(r,indent=2)+'\n');raise
    a.output.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in r.items() if k not in ['summary','input_sha256']},indent=2))
