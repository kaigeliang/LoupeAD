"""Replay anchored-readout models and audit metrics without new fits/GPU.

Uses sorted-negative ranks and independent ROC integration; checks source-only
moments, weights, anchored coefficients, gradients and every alarm transition.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,collections,csv,json,time
from pathlib import Path
import numpy as np
from audit_supervision_readout import read,sha,key,wins
from audit_cached_information import partial_auc


def audit(repo,matched,stage):
    out=stage/'audit.json';assert not out.exists();started=time.monotonic()
    p=read(stage/'protocol.json');root=stage/'run';rec=read(root/'receipt.json')
    for f,h in p['input_sha256'].items():assert sha(f)==h
    for f,h in rec['artifacts'].items():assert sha(root/f)==h
    assert sha(stage/'protocol.json')==rec['protocol_sha256']
    rr=read(repo/'research/outputs/cached_information_probe_v1/rows.json');locations={key(r):r for r in read(repo/'research/outputs/defect_evidence_location_v1/corrected/rows.json.gz')}
    req=read(repo/'research/outputs/latent_information_probe_repaired_v1/request.json.gz')['queries'];lookup={key(r):i for i,r in enumerate(req)}
    ix=np.array([lookup[key(r)] for r in rr]);v=dict(np.load(matched/'vectors.npz'));res=v['query'][ix].astype(float)-v['normal'][ix].astype(float)
    dist=np.sqrt(np.sum(res*res,axis=1));old=dict(np.load(repo/'research/outputs/latent_information_probe_repaired_v1/run/scores.npz'))
    raw=np.column_stack([old['GROUP5'][:,0],dist,res/dist[:,None]])
    y=np.array([r['label'] for r in rr]);small=np.array([r['has_small'] for r in rr]);fold=np.array([r['fold'] for r in rr]);cls=np.array([r['class_name'] for r in rr]);hits=np.array([r['small_hits'] for r in rr]);images=np.array([r['image'] for r in rr])
    z=dict(np.load(root/'scores.npz'));decisions=dict(np.load(root/'oracle_decisions.npz'));prior=repo/'research/outputs/supervision_readout_control_v1'
    plan=read(prior/'split_plan.json');prior_z=dict(np.load(prior/'run/scores.npz'));model_checks=0;maxerr=0.;maxgrad=0.;budget_checks=0
    random=np.linalg.qr(np.random.default_rng(20261029).normal(size=(384,16)),mode='reduced')[0]
    for split in plan:
        regime,group=split['regime'],split['group'];st=dict(np.load(root/'models'/(regime+'_'+group+'.npz')));oldst=dict(np.load(prior/'run/models'/(regime+'_'+group+'.npz')))
        te=fold==int(group) if regime=='GROUP5' else cls==group;tr=~te
        assert np.array_equal(np.flatnonzero(te),st['test_indices']) and np.array_equal(np.flatnonzero(tr),st['train_indices'])
        assert sorted(set(images[tr]))==split['train_originals'] and sorted(set(images[te]))==split['test_originals']
        assert not set(images[tr])&set(images[te])
        mean=raw[tr].mean(0);scale=raw[tr].std(0);scale[scale==0]=1
        assert np.max(abs(mean-st['scaler_mean']))<1e-12 and np.max(abs(scale-st['scaler_scale']))<1e-12
        assert np.array_equal(st['scalar_coef'],oldst['IMAGE__SCALAR_coef']) and np.array_equal(st['scalar_intercept'],oldst['IMAGE__SCALAR_intercept'])
        for k in ('pca_mean','pca_components','pca_scale'):assert np.array_equal(st[k],oldst[k])
        norm=(raw-mean)/scale;pc=(norm[:,2:]-st['pca_mean'])@st['pca_components'].T/st['pca_scale']/4
        assert np.array_equal(random,st['random_matrix']);rp=norm[:,2:]@random
        assert np.max(abs(rp[tr].mean(0)-st['random_mean']))<1e-12 and np.max(abs(rp[tr].std(0)-st['random_scale']))<1e-12
        rp=(rp-st['random_mean'])/st['random_scale']/4
        w=np.zeros(tr.sum());c=cls[tr];labels=y[tr]
        for name in sorted(set(c)):
            for label in (0,1):
                mask=(c==name)&(labels==label);w[mask]=len(w)/(2*len(set(c))*mask.sum())
        import hashlib
        assert hashlib.sha256(w.tobytes()).hexdigest()==split['weights_sha256'];budget_checks+=1
        for ai,arm in enumerate(p['arms']):
            if arm=='SCALAR':x=norm[:,:2];coef=st['scalar_coef'];intercept=st['scalar_intercept'][0]
            else:
                direction=pc if arm.endswith('PCA16') else rp
                assert abs(direction[tr].var(0).sum()-1)<1e-12
                x=np.column_stack([norm[:,:2],direction]);coef=st[arm+'_coef'];intercept=st[arm+'_intercept'][0]
                if arm.startswith('ANCHOR'):
                    assert np.array_equal(coef[:2],st['scalar_coef']) and intercept==st['scalar_intercept'][0]
                    logits=x[tr]@coef+intercept;pr=1/(1+np.exp(-logits));g=(direction[tr].T@(w*(pr-labels))+coef[2:])/w.sum()
                    maxgrad=max(maxgrad,float(np.max(abs(g))));assert maxgrad<1e-6
            prob=1/(1+np.exp(-(np.sum(x[te]*coef[None,:],axis=1)+intercept)))
            maxerr=max(maxerr,float(np.max(abs(prob-z[regime][te,ai]))));model_checks+=len(prob)
        assert np.max(abs(z[regime][te,0]-prior_z[regime][te,0]))<1e-12
        assert np.max(abs(z[regime][te,1]-prior_z[regime][te,3]))<1e-10
    assert maxerr<1e-12 and model_checks==115200
    cells=collections.defaultdict(list)
    for i,r in enumerate(rr):cells[key(r)[:3]].append(i)
    masks={'all_small':small,'small_GT':np.array([locations[key(r)]['peak_in_small'] for r in rr]),'outside_small':small&np.array([locations[key(r)]['peak_in_background'] for r in rr])}
    metric=list(csv.DictReader((root/'metrics.csv').open()));checks=0;maxmetric=0.
    for m in metric:
        ii=np.array(cells[m['class_name'],int(m['seed']),m['condition']]);nn=ii[y[ii]==0];pp=ii[masks[m['cohort']][ii]];ai=p['arms'].index(m['arm']);scores=z[m['regime']][:,ai]
        num=den=0.
        for f in range(5):
            pos=pp[fold[pp]==f];neg=nn[fold[nn]==f];num+=wins(scores[pos],scores[neg]);den+=len(pos)*len(neg)
        vals={'within_AUC':num/den,'pooled_AUC':wins(scores[pp],scores[nn])/(len(pp)*len(nn)),
            'AUROC':wins(scores[ii[y[ii]==1]],scores[nn])/(sum(y[ii])*len(nn)),'pAUROC05':partial_auc(y[ii],scores[ii])}
        for k,value in vals.items():maxmetric=max(maxmetric,abs(value-float(m[k])));checks+=1
        threshold=sorted(scores[nn])[(95*len(nn)+99)//100-1];d=scores[ii]>threshold
        assert threshold==float(m['oracle_threshold']) and np.array_equal(d,decisions[m['regime']][ii,ai])
        hf=old['GROUP5'][:,0];b=hf[ii]>sorted(hf[nn])[(95*len(nn)+99)//100-1]
        vals={'FP':sum(d&(y[ii]==0)),'FN':sum(~d&(y[ii]==1)),'small_FN':sum(~d&small[ii]),'new_small_FN':sum(b&~d&small[ii]),'rescued_small_FN':sum(~b&d&small[ii]),'old_small_hits_lost':sum(b*~d*hits[ii])}
        for k,value in vals.items():assert int(value)==int(m[k]);checks+=1
    assert maxmetric<1e-12
    summary=list(csv.DictReader((root/'summary.csv').open()));summarychecks=0
    for s in summary:
        mm=[m for m in metric if all(m[k]==s[k] for k in ('regime','arm','cohort')) and (s['class_name']=='all' or m['class_name']==s['class_name'])]
        for k in ('within_AUC','pooled_AUC','AUROC','pAUROC05'):assert abs(np.mean([float(m[k]) for m in mm])-float(s[k]))<1e-12;summarychecks+=1
        for k in ('FP','FN','small_FN','new_small_FN','rescued_small_FN','old_small_hits_lost'):assert sum(int(m[k]) for m in mm)==int(s[k]);summarychecks+=1
    unique=[]
    for s in csv.DictReader((root/'scalar_protection.csv').open()):
        d=decisions[s['regime']];a=d[:,p['arms'].index(s['arm'])];b=d[:,0];new=b&~a&small;rescue=~b&a&small
        assert int(s['new_small_FN_vs_scalar'])==sum(new) and int(s['rescued_small_FN_vs_scalar'])==sum(rescue)
        assert int(s['old_small_hits_lost_vs_scalar'])==sum(b*~a*hits)
        unique.append(dict(regime=s['regime'],arm=s['arm'],new_small_originals_vs_scalar=len(set(images[new])),rescued_small_originals_vs_scalar=len(set(images[rescue]))))
    result=dict(status='PASS_SAME_AUTHOR_MODEL_AND_SECOND_FORMULA_AUDIT',source_sha256=sha(__file__),protocol_sha256=sha(stage/'protocol.json'),run_receipt_sha256=sha(root/'receipt.json'),
       model_prediction_checks=model_checks,max_saved_model_error=maxerr,anchor_gradient_max=maxgrad,weight_budget_checks=budget_checks,
       metric_rows=len(metric),metric_checks=checks,max_metric_error=maxmetric,summary_checks=summarychecks,unique_original_transitions=unique,
       GPU_calls=0,model_fits=0,wall_seconds=time.monotonic()-started,
       dependencies={f:sha(Path(__file__).parent/f) for f in ('audit_supervision_readout.py','audit_cached_information.py')},
       limitation='Same-author arithmetic verification; bootstrap not independently reimplemented, no new data or near-duplicate/source-group certification. Metric alarm columns refer to full cell, not named subcohort.')
    out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='unique_original_transitions'},indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('repo','matched','stage'):ap.add_argument('--'+k,type=Path,required=True)
    args=ap.parse_args();audit(args.repo,args.matched,args.stage)
