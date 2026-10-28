"""Audit a saved supervised-factorial result without refitting any model.

Rebuilds raw features/affine scores, training moments, split/label-count budget,
fold-restricted AUC via sorted-negative ranks, pAUC via ROC integration, and
all historical oracle decisions. Same-author formula audit, not replication.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,collections,csv,gzip,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from audit_cached_information import partial_auc


def read(p):
    with (gzip.open(p,'rt') if str(p).endswith('.gz') else open(p)) as f:return json.load(f)


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def key(r):return r['class_name'],int(r['seed']),r['condition'],r['image']


def wins(pos,neg):
    sorted_neg=np.sort(neg)
    return float(np.sum((np.searchsorted(sorted_neg,pos,side='left')+np.searchsorted(sorted_neg,pos,side='right'))/2))


def audit(repo,matched,stage,out):
    assert not out.exists();started=time.monotonic();p=read(stage/'protocol.json');root=stage/'run';rec=read(root/'receipt.json')
    for name,h in rec['artifacts'].items():assert sha(root/name)==h
    for path,h in p['input_sha256'].items():assert sha(path)==h
    assert sha(stage/'protocol.json')==rec['protocol_sha256']
    rr=read(repo/'research/outputs/cached_information_probe_v1/rows.json')
    loc={key(r):r for r in read(repo/'research/outputs/defect_evidence_location_v1/corrected/rows.json.gz')}
    request=read(repo/'research/outputs/latent_information_probe_repaired_v1/request.json.gz')['queries'];lookup={key(r):i for i,r in enumerate(request)}
    ix=np.array([lookup[key(r)] for r in rr]);v=dict(np.load(matched/'vectors.npz'));old=dict(np.load(repo/'research/outputs/latent_information_probe_repaired_v1/run/scores.npz'))
    residual=v['query'][ix].astype(float)-v['normal'][ix].astype(float);distance=np.sqrt(np.sum(residual**2,axis=1))
    raw=np.column_stack([old['GROUP5'][:,0],distance,residual/distance[:,None]])
    z=dict(np.load(root/'scores.npz'));dd=dict(np.load(root/'oracle_decisions.npz'))
    y=np.array([r['label'] for r in rr]);small=np.array([r['has_small'] for r in rr]);fold=np.array([r['fold'] for r in rr]);cls=np.array([r['class_name'] for r in rr]);hits=np.array([r['small_hits'] for r in rr]);images=np.array([r['image'] for r in rr])
    cells=collections.defaultdict(list)
    for i,r in enumerate(rr):cells[key(r)[:3]].append(i)
    masks={'all_small':small,'small_GT':np.array([loc[key(r)]['peak_in_small'] for r in rr]),
           'outside_small':small&np.array([loc[key(r)]['peak_in_background'] for r in rr])}
    model_checks=0;max_score_error=0.;moment_error=0.;budget_checks=0
    fit=list(csv.DictReader(open(root/'fit_audit.csv')))
    for s in read(stage/'split_plan.json'):
        regime,group=s['regime'],s['group'];state=dict(np.load(root/'models'/(regime+'_'+group+'.npz')))
        test=fold==int(group) if regime=='GROUP5' else cls==group;train=~test
        assert np.array_equal(np.flatnonzero(test),state['test_indices']) and np.array_equal(np.flatnonzero(train),state['train_indices'])
        assert sorted(set(images[train]))==s['train_originals'] and sorted(set(images[test]))==s['test_originals']
        assert not set(images[train])&set(images[test])
        mean=raw[train].mean(0);scale=raw[train].std(0);scale[scale==0]=1
        moment_error=max(moment_error,float(np.max(abs(mean-state['scaler_mean']))),float(np.max(abs(scale-state['scaler_scale']))))
        assert moment_error<1e-12
        normalized=(raw-state['scaler_mean'])/state['scaler_scale']
        assert np.max(abs(normalized[train,2:].mean(0)-state['pca_mean']))<1e-12
        components=state['pca_components'];assert np.max(abs(components@components.T-np.eye(16)))<1e-12
        pcs=(normalized[:,2:]-state['pca_mean'])@components.T
        assert np.max(abs(pcs[train].std(0)-state['pca_scale']))<1e-12
        features={'SCALAR':normalized[:,:2],'STANDARD':normalized,'BLOCK':np.column_stack([normalized[:,:2],normalized[:,2:]/np.sqrt(384)]),
                  'PCA16':np.column_stack([normalized[:,:2],pcs/state['pca_scale']/4])}
        assert np.max(abs(features['STANDARD'][train,2:].var(0).sum()-384))<1e-10
        assert abs(features['BLOCK'][train,2:].var(0).sum()-1)<1e-12
        assert abs(features['PCA16'][train,2:].var(0).sum()-1)<1e-12
        for ai,arm in enumerate(p['arms']):
            supervision,rep=arm.split('__');x=features[rep][test];coef=state[arm+'_coef'];intercept=state[arm+'_intercept'][0]
            logits=np.sum(x*coef[None,:],axis=1)+intercept
            prob=1/(1+np.exp(-logits));error=float(np.max(abs(prob-z[regime][test,ai])))
            max_score_error=max(max_score_error,error);assert error<1e-12
            f=next(r for r in fit if r['regime']==regime and r['group']==group and r['arm']==arm)
            assert int(f['train_rows'])==int(train.sum()) and int(f['train_positive_rows'])==s['positive_rows'][supervision]
            scalar_part=x[:,:2]@coef[:2];direction_part=x[:,2:]@coef[2:]
            assert abs(scalar_part.std()-float(f['scalar_logit_std']))<1e-12
            assert abs(direction_part.std()-float(f['direction_logit_std']))<1e-12
            model_checks+=len(prob)
        for rep in p['representation_names']:
            fs=[f for f in fit if f['regime']==regime and f['group']==group and f['arm'].endswith('__'+rep)]
            assert len({f['train_rows'] for f in fs})==len({f['weight_sum'] for f in fs})==1
            local=[float(f['train_positive_weight']) for f in fs if not f['arm'].startswith('IMAGE')]
            assert max(local)-min(local)<1e-9;budget_checks+=1
    max_metric_error=0.;metric_checks=0
    metrics=list(csv.DictReader(open(root/'metrics.csv')))
    for m in metrics:
        ii=np.array(cells[m['class_name'],int(m['seed']),m['condition']]);nn=ii[y[ii]==0];pp=ii[masks[m['cohort']][ii]]
        scores=z[m['regime']][:,p['arms'].index(m['arm'])]
        pooled=wins(scores[pp],scores[nn])/(len(pp)*len(nn))
        numerator=denominator=0.
        for f in range(5):
            a=pp[fold[pp]==f];b=nn[fold[nn]==f]
            numerator+=wins(scores[a],scores[b]);denominator+=len(a)*len(b)
        values={'within_AUC':numerator/denominator,'pooled_AUC':pooled,
                'AUROC':wins(scores[ii[y[ii]==1]],scores[nn])/(int(y[ii].sum())*len(nn)),
                'pAUROC05':partial_auc(y[ii],scores[ii])}
        for name,value in values.items():
            max_metric_error=max(max_metric_error,abs(value-float(m[name])));metric_checks+=1
        t=sorted(scores[nn])[(95*len(nn)+99)//100-1];d=scores[ii]>t
        assert np.array_equal(d,dd[m['regime']][ii,p['arms'].index(m['arm'])]) and t==float(m['oracle_threshold'])
        raw_hf=old['GROUP5'][:,0];base=raw_hf[ii]>sorted(raw_hf[nn])[(95*len(nn)+99)//100-1]
        values={'FP':sum(d&(y[ii]==0)),'FN':sum(~d&(y[ii]==1)),'small_FN':sum(~d&small[ii]),
                'new_small_FN':sum(base&~d&small[ii]),'rescued_small_FN':sum(~base&d&small[ii]),'old_small_hits_lost':sum(hits[ii]*base*~d)}
        for name,value in values.items():assert int(value)==int(m[name]);metric_checks+=1
    assert max_metric_error<1e-12 and model_checks==460800
    summary=list(csv.DictReader(open(root/'summary.csv')));aggregation_checks=0
    for r in summary:
        mm=[m for m in metrics if all(m[k]==r[k] for k in ('regime','arm','cohort')) and (r['class_name']=='all' or m['class_name']==r['class_name'])]
        for name in ('within_AUC','pooled_AUC','AUROC','pAUROC05'):
            assert abs(np.mean([float(m[name]) for m in mm])-float(r[name]))<1e-12;aggregation_checks+=1
        for name in ('FP','FN','small_FN','new_small_FN','rescued_small_FN','old_small_hits_lost'):
            assert sum(int(m[name]) for m in mm)==int(r[name]);aggregation_checks+=1
    # Intervention estimands are frozen linear AUC contrasts, not mean score ensembles.
    contrast=[]
    for name,weights in p['primary_contrasts'].items():
        values={regime:100*sum(w*float(next(r for r in summary if r['regime']==regime and r['class_name']=='all' and r['cohort']=='all_small' and r['arm']==arm)['within_AUC']) for arm,w in weights.items()) for regime in z}
        contrast.append(dict(name=name,GROUP5_delta_pp=values['GROUP5'],LOCO_delta_pp=values['LOCO'],gap_reduction_pp=values['LOCO']-values['GROUP5']))
    assert 'torch' not in sys.modules
    result=dict(status='PASS_SAME_AUTHOR_SAVED_MODEL_AND_SECOND_FORMULA_AUDIT',source_sha256=sha(__file__),
        protocol_sha256=sha(stage/'protocol.json'),run_receipt_sha256=sha(root/'receipt.json'),
        model_prediction_checks=model_checks,max_saved_model_error=max_score_error,
        source_moment_max_error=moment_error,fixed_weight_checks=budget_checks,
        metric_rows=len(metrics),metric_checks=metric_checks,max_metric_error=max_metric_error,
        aggregation_checks=aggregation_checks,contrasts=contrast,
        metric_scope='within_AUC/pooled_AUC follow the named positive cohort. AUROC,pAUROC05 and all FP/FN/hit fields always refer to full-cell image evaluation and are repeated across subgroup records.',
        model_fits=0,GPU_calls=0,wall_seconds=time.monotonic()-started,
        limitation='Same-author independent formulas; no independent model refit, bootstrap reimplementation, source near-duplicate certification, or confirmation data.')
    out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    for name in ('repo','matched','stage','output'):a.add_argument('--'+name,type=Path,required=True)
    args=a.parse_args();audit(args.repo,args.matched,args.stage,args.output)
