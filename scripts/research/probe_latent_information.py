"""Fixed full-vector diagnostic; supervised development probe, not a detector.

freeze seals source and old split/metadata before new outcomes. run consumes
sealed CPU matched vectors. evaluate follows the frozen cached-information
metric definitions; audit independently recomputes ranks/ROC and split checks.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,collections,csv,gzip,hashlib,json,math,time,warnings,sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.exceptions import ConvergenceWarning
import sklearn
from probe_cached_information import sha,read,save,csvsave,key
from audit_cached_information import rank_auc,partial_auc
from export_crop_features import time_limit
ARMS=('RAW_HF','SCALAR','DIRECTION','ABS_DIRECTION','INSTANCE','RANDOM_SIGN')

def build_features(q,n,d,hf,rows):
    q=np.asarray(q,dtype=float);n=np.asarray(n,dtype=float);r=q-n
    assert q.shape==n.shape==(len(rows),384) and np.isfinite(r).all()
    norm=np.linalg.norm(r,axis=1);assert np.max(np.abs(norm-d))<1e-12
    u=np.divide(r,norm[:,None],out=np.zeros_like(r),where=norm[:,None]>1e-12)
    scalar=np.column_stack([hf,d]);signs={}
    for name in sorted({r['image'] for r in rows}):
        seed=int.from_bytes(hashlib.sha256(('latent-sign-20261026/'+name).encode()).digest()[:8],'little')
        signs[name]=np.random.default_rng(seed).choice([-1.,1.],384)
    signed=u*np.stack([signs[r['image']] for r in rows])
    features={'SCALAR':scalar,'DIRECTION':np.column_stack([scalar,u]),'ABS_DIRECTION':np.column_stack([scalar,np.abs(u)]),'INSTANCE':np.column_stack([scalar,q,n]),'RANDOM_SIGN':np.column_stack([scalar,signed])}
    for arm,x in features.items():assert np.isfinite(x).all() and np.array_equal(x[:,:2],scalar)
    assert np.allclose(np.linalg.norm(signed,axis=1),np.linalg.norm(u,axis=1),atol=1e-15)
    return features

def freeze(repo,stage,out):
    assert not out.exists();prior=repo/'research/outputs/cached_information_probe_v1'
    pp=read(prior/'protocol.json')
    for name,h in pp['artifacts'].items():assert sha(prior/name)==h
    paths=['protocol.json','rows.json','matrix.npz','run/split_audit.json']
    rows=read(prior/'rows.json');X=np.load(prior/'matrix.npz')['X'];assert X.shape==(11520,42)
    # Non-outcome check using synthetic unit vectors: zero residuals and random
    # signs must retain scalar columns and replicate identity deterministically.
    rr=[dict(image='a'),dict(image='a'),dict(image='b')];q=np.zeros((3,384));q[:,0]=1;n=q.copy();n[1:,0]=0;n[1:,1]=1;d=np.linalg.norm(q-n,axis=1)
    f=build_features(q,n,d,np.array([1.,2.,3.]),rr);assert np.all(f['DIRECTION'][0,2:]==0)
    g=build_features(q,n,d,np.array([1.,2.,3.]),rr)
    assert all(np.array_equal(f[a],g[a]) for a in f)
    assert np.array_equal(f['DIRECTION'][1,2:]**2,f['RANDOM_SIGN'][1,2:]**2)
    assert len({key(r) for r in rows})==11520
    s=Path(__file__).parent
    plan=dict(state='FROZEN_BEFORE_LATENT_PROBE_FITS',source_sha256=sha(__file__),protocol_sha256=sha(stage/'protocol.json'),request_sha256=sha(stage/'request.json.gz'),
        prior_sha256={n:sha(prior/n) for n in paths},dependency_sha256={n:sha(s/n) for n in ('probe_cached_information.py','audit_cached_information.py','export_crop_features.py')},arms=list(ARMS),fits=55,
        resources={'CPU_threads':2,'GPU_calls':0,'encoder_calls':0,'wall_limit_seconds':1800},required_runtime={'numpy':'2.4.6','sklearn':'1.8.0'},
        random_sign='Only 384 direction columns multiplied by deterministic per-original signs; two scalar columns unchanged. Seed is first 8 SHA256 bytes of latent-sign-20261026/+original ID, little-endian.',
        metrics='Same frozen cached-information definitions: pAUROC05 is all anomalies versus normal; small_AUROC uses has_small. 72 class/seed/condition cells per arm/regime. Test-normal oracle rank95 only diagnostic.',
        bootstrap_contrasts=['DIRECTION-SCALAR','DIRECTION-RAW_HF','DIRECTION-RANDOM_SIGN','INSTANCE-DIRECTION','ABS_DIRECTION-DIRECTION'],
        primary='Only DIRECTION-SCALAR on LOCO applies original four information gates. Secondary contrasts do not rescue failed primary.',synthetic_feature_checks='PASS_ZERO_RESIDUAL_SCALAR_INVARIANCE_DIRECTION_NORM_AND_DETERMINISM',
        supervision='Real old development labels. No independent confirmation, no normal-only claim, no deployment threshold.',not_read='New feature fit scores, labels-conditioned selection or metrics were not read for this freeze.')
    save(out,plan);print(json.dumps(dict(status=plan['state'],source_sha256=plan['source_sha256'],fits=55)))

def run(stage,prior,matched,plan_path,out):
    assert not out.exists();started=time.monotonic();p=read(plan_path)
    assert p['source_sha256']==sha(__file__) and p['protocol_sha256']==sha(stage/'protocol.json') and p['request_sha256']==sha(stage/'request.json.gz')
    assert p['required_runtime']=={'numpy':np.__version__,'sklearn':sklearn.__version__}
    for n,h in p['prior_sha256'].items():assert sha(prior/n)==h
    for n,h in p['dependency_sha256'].items():assert sha(Path(__file__).parent/n)==h
    rec=read(matched/'receipt.json');assert rec['status']=='SEALED_CPU_LATENT_PAIRS' and rec['protocol_sha256']==sha(stage/'protocol.json')
    for n,h in rec['artifacts'].items():assert sha(matched/n)==h
    rr=read(prior/'rows.json');X=np.load(prior/'matrix.npz')['X'];req=read(stage/'request.json.gz');mapping={key(r):i for i,r in enumerate(req['queries'])};assert len(mapping)==len(rr)==11520
    ix=np.array([mapping[key(r)] for r in rr]);v=np.load(matched/'vectors.npz');features=build_features(v['query'][ix],v['normal'][ix],v['distance'][ix],X[:,0],rr)
    y=np.array([r['label'] for r in rr]);cls=np.array([r['class_name'] for r in rr]);fold=np.array([r['fold'] for r in rr]);images=np.array([r['image'] for r in rr]);classes=sorted(set(cls))
    warnings.simplefilter('error',ConvergenceWarning);predictions={};audits=[];fit_rows=[];expected=read(prior/'run/split_audit.json')
    for regime,groups in [('GROUP5',list(range(5))),('LOCO',classes)]:
        scores=np.full((len(rr),len(ARMS)),np.nan);scores[:,0]=X[:,0]
        for group in groups:
            test=(fold==group) if regime=='GROUP5' else (cls==group);train=~test
            train_names=set(images[train]);test_names=set(images[test]);assert not train_names&test_names
            old=next(r for r in expected if r['regime']==regime and r['group']==str(group))
            assert sorted(train_names)==old['train_originals'] and sorted(test_names)==old['test_originals']
            if regime=='LOCO':assert set(cls[train]).isdisjoint(set(cls[test]))
            source_cls=cls[train];source_y=y[train];weights=np.zeros(train.sum())
            for c in sorted(set(source_cls)):
                for label in (0,1):
                    loc=(source_cls==c)&(source_y==label);assert loc.any();weights[loc]=len(weights)/(2*len(set(source_cls))*loc.sum())
            for ai,arm in enumerate(ARMS[1:],1):
                xx=features[arm];scaler=StandardScaler().fit(xx[train]);a,b=scaler.transform(xx[train]),scaler.transform(xx[test]);model=LogisticRegression(C=1,solver='lbfgs',max_iter=3000,tol=1e-6)
                begin=time.monotonic();model.fit(a,source_y,sample_weight=weights);scores[test,ai]=model.predict_proba(b)[:,1]
                fit_rows.append(dict(regime=regime,group=str(group),arm=arm,dimensions=xx.shape[1],iterations=model.n_iter_.tolist(),seconds=time.monotonic()-begin))
            audits.append(old)
            print(json.dumps(dict(stage='fit',regime=regime,group=str(group),elapsed=time.monotonic()-started)),flush=True)
        assert np.isfinite(scores).all();predictions[regime]=scores
    assert len(fit_rows)==55 and 'torch' not in sys.modules
    # All folds finished and scores fixed before outcome metrics/diagnostic ROC thresholds.
    out.mkdir(parents=True);save(out/'fit_audit.json',fit_rows);np.savez_compressed(out/'scores.npz',**predictions);save(out/'split_audit.json',audits)
    metrics=[];decisions={};small=np.array([r['has_small'] for r in rr]);hits=np.array([r['small_hits'] for r in rr]);cells=collections.defaultdict(list)
    for i,r in enumerate(rr):cells[(r['class_name'],r['seed'],r['condition'])].append(i)
    for regime,scores in predictions.items():
        decision=np.zeros(scores.shape,bool)
        for cell,ii in sorted(cells.items()):
            ii=np.array(ii);yy=y[ii];sm=small[ii];normal=ii[yy==0]
            for ai,arm in enumerate(ARMS):
                z=scores[ii,ai];neg=scores[normal,ai];t=float(np.sort(neg)[math.ceil(.95*len(neg))-1]);dd=z>t;decision[ii,ai]=dd
                mask=(yy==0)|sm
                metrics.append(dict(regime=regime,arm=arm,class_name=cell[0],seed=cell[1],condition=cell[2],AUROC=roc_auc_score(yy,z),small_AUROC=roc_auc_score(yy[mask],z[mask]),pAUROC05=roc_auc_score(yy,z,max_fpr=.05),
                    oracle_threshold=t,FP=int(sum(dd&(yy==0))),FN=int(sum(~dd&(yy==1))),small_FN=int(sum(~dd&sm)),gated_small_hits=int(sum(hits[ii]*dd))))
        decisions[regime]=decision
    summaries=[]
    for regime in predictions:
        for scope in ['all']+classes:
            for ai,arm in enumerate(ARMS):
                mm=[m for m in metrics if m['regime']==regime and m['arm']==arm and (scope=='all' or m['class_name']==scope)]
                ix=np.arange(len(rr)) if scope=='all' else np.flatnonzero(cls==scope);d=decisions[regime][ix,ai];base=decisions[regime][ix,0]
                row=dict(regime=regime,scope=scope,arm=arm,**{name:float(np.mean([m[name] for m in mm])) for name in ('AUROC','small_AUROC','pAUROC05')},
                    **{name:sum(m[name] for m in mm) for name in ('FP','FN','small_FN','gated_small_hits')},
                    oracle_new_small_FN_vs_RAW=int(sum(base&~d&small[ix])),oracle_rescued_small_FN_vs_RAW=int(sum(~base&d&small[ix])),oracle_old_small_hits_lost=int(sum(hits[ix]*base*~d)))
                summaries.append(row)
    # Conditional paired bootstrap; source original weights are shared over seeds/conditions.
    intervals=[]
    for regime,scores in predictions.items():
        for a,b in [('DIRECTION','SCALAR'),('DIRECTION','RAW_HF'),('DIRECTION','RANDOM_SIGN'),('INSTANCE','DIRECTION'),('ABS_DIRECTION','DIRECTION')]:
            ai,bi=ARMS.index(a),ARMS.index(b);boot=np.zeros(1000);rng=np.random.default_rng(20261026)
            for c in classes:
                pos=sorted(set(images[(cls==c)&(y==1)]));neg=sorted(set(images[(cls==c)&(y==0)]));pm={n:i for i,n in enumerate(pos)};nm={n:i for i,n in enumerate(neg)}
                wp=rng.multinomial(len(pos),np.full(len(pos),1/len(pos)),size=1000);wn=rng.multinomial(len(neg),np.full(len(neg),1/len(neg)),size=1000)
                for cell,ii in cells.items():
                    if cell[0]!=c:continue
                    pp=np.array([i for i in ii if small[i]]);nn=np.array([i for i in ii if y[i]==0]);assert len(pp)>0
                    def credit(j):
                        v=scores[pp,j,None]-scores[nn,j][None,:];return (v>0)+.5*(v==0)
                    mat=credit(ai)-credit(bi);u=wp[:,[pm[images[i]] for i in pp]];v=wn[:,[nm[images[i]] for i in nn]];den=u.sum(1)*v.sum(1);assert np.all(den>0)
                    boot+=np.sum((u@mat)*v,axis=1)/den/72
            intervals.append(dict(regime=regime,contrast=a+'-'+b,metric='small_AUROC',CI95=np.quantile(boot,[.025,.975]).tolist()))
    overall={(r['regime'],r['arm']):r for r in summaries if r['scope']=='all'};a=overall['LOCO','DIRECTION'];b=overall['LOCO','SCALAR'];ci=next(r['CI95'] for r in intervals if r['regime']=='LOCO' and r['contrast']=='DIRECTION-SCALAR')
    class_delta={c:next(r['small_AUROC'] for r in summaries if r['regime']=='LOCO' and r['arm']=='DIRECTION' and r['scope']==c)-next(r['small_AUROC'] for r in summaries if r['regime']=='LOCO' and r['arm']=='SCALAR' and r['scope']==c) for c in classes}
    gates=dict(LOCO_small_gain_001=a['small_AUROC']-b['small_AUROC']>=.01,paired_small_CI_lower_positive=ci[0]>0,LOCO_pAUC_gain_001=a['pAUROC05']-b['pAUROC05']>=.01,no_class_small_drop_over_002=min(class_delta.values())>=-.02)
    csvsave(out/'metrics.csv',metrics);csvsave(out/'summary.csv',summaries);save(out/'bootstrap.json',dict(replicates=1000,seed=20261026,intervals=intervals,conditional_on_fitted_probes=True))
    save(out/'receipt.json',dict(status='QUALIFIED_INFORMATION_ONLY' if all(gates.values()) else 'NO_TRANSFERABLE_DIRECTION_INFORMATION_GATE',gates=gates,LOCO_DIRECTION_small_AUC_delta=class_delta,
        source_sha256=sha(__file__),protocol_sha256=sha(stage/'protocol.json'),execution_plan_sha256=sha(plan_path),matched_receipt_sha256=sha(matched/'receipt.json'),rows=11520,originals=960,fits=55,feature_dimensions={a:x.shape[1] for a,x in features.items()},wall_seconds=time.monotonic()-started,
        GPU_calls=0,encoder_calls=0,uses_real_development_training_labels=True,normal_only_result=False,deployment_thresholds=False,independent_confirmation=False,
        random_sign_LOCO_AUROC=overall['LOCO','RANDOM_SIGN']['AUROC'],library_versions={'numpy':np.__version__,'sklearn':sklearn.__version__},
        artifacts={x.name:sha(x) for x in out.iterdir()}))
    print(json.dumps(dict(gates=gates,overall=list(overall.values()),intervals=intervals),indent=2))

def audit(stage,prior,out,plan_path,destination):
    assert not destination.exists();p=read(plan_path);receipt=read(out/'receipt.json');assert receipt['source_sha256']==sha(__file__) and receipt['execution_plan_sha256']==sha(plan_path)
    for n,h in receipt['artifacts'].items():assert sha(out/n)==h
    rr=read(prior/'rows.json');y=np.array([r['label'] for r in rr]);small=np.array([r['has_small'] for r in rr]);hits=np.array([r['small_hits'] for r in rr]);z=np.load(out/'scores.npz');X=np.load(prior/'matrix.npz')['X']
    assert read(out/'split_audit.json')==read(prior/'run/split_audit.json')
    for regime in z.files:assert np.array_equal(z[regime][:,0],X[:,0])
    with (out/'metrics.csv').open() as f:metrics=list(csv.DictReader(f))
    maximum=0.;checks=0
    for m in metrics:
        ii=np.array([i for i,r in enumerate(rr) if (r['class_name'],r['seed'],r['condition'])==(m['class_name'],int(m['seed']),m['condition'])]);yy=y[ii];sm=small[ii];s=z[m['regime']][ii,ARMS.index(m['arm'])];mask=(yy==0)|sm
        for name,value in [('AUROC',rank_auc(yy,s)),('small_AUROC',rank_auc(yy[mask],s[mask])),('pAUROC05',partial_auc(yy,s))]:maximum=max(maximum,abs(value-float(m[name])));checks+=1
        neg=sorted(s[yy==0]);threshold=neg[(95*len(neg)+99)//100-1];decision=s>threshold;assert threshold==float(m['oracle_threshold'])
        for name,value in [('FP',sum(decision&(yy==0))),('FN',sum(~decision&(yy==1))),('small_FN',sum(~decision&sm)),('gated_small_hits',sum(decision*hits[ii]))]:assert int(value)==int(m[name]);checks+=1
    assert len(metrics)==864 and checks==6048 and maximum<1e-12
    save(destination,dict(status='PASS_SAME_AUTHOR_SECOND_FORMULA_AUDIT',metric_cells=len(metrics),scalar_checks=checks,maximum_error=maximum,split_membership_exact_replay=True,RAW_HF_exact_replay=True,source_sha256=sha(__file__),result_receipt_sha256=sha(out/'receipt.json'),GPU_calls=0,limits='Independent formulas, same author. Does not include independent retraining, source near-duplicate certification or new-data confirmation.'))
    print(json.dumps(read(destination)))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['freeze','run','audit']);parser.add_argument('--stage',type=Path,required=True);parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--repo',type=Path,default=Path('.'));parser.add_argument('--prior',type=Path);parser.add_argument('--matched',type=Path);parser.add_argument('--output',type=Path);parser.add_argument('--audit-output',type=Path);a=parser.parse_args()
    if a.mode=='freeze':freeze(a.repo,a.stage,a.plan)
    elif a.mode=='run':
        with time_limit(read(a.plan)['resources']['wall_limit_seconds']):run(a.stage,a.prior,a.matched,a.plan,a.output)
    else:audit(a.stage,a.prior,a.output,a.plan,a.audit_output)
