"""Fixed-budget CPU factorial: local-label proxy versus direction readout.

prepare freezes labels/splits/input hashes/source and parameters before fits;
run fits the 5 supervision x 4 representation x 11 split matrix once, saves
all scalers/projections/coefficients, verifies historical anchors, then evaluates.
GT is used only in SOURCE training labels and post-hoc target subgroups.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,collections,csv,gzip,hashlib,json,sys,time,warnings
from pathlib import Path
import numpy as np
import sklearn
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score

SUPERVISION=('IMAGE','POINT_GT','SHAM_0','SHAM_1','SHAM_2')
REPRESENTATIONS=('SCALAR','STANDARD','BLOCK','PCA16')
ARMS=tuple(s+'__'+r for s in SUPERVISION for r in REPRESENTATIONS)
CONTRASTS={
 'point_vs_image_standard':{'POINT_GT__STANDARD':1,'IMAGE__STANDARD':-1},
 'point_vs_sham_standard':{'POINT_GT__STANDARD':1,**{'SHAM_'+str(i)+'__STANDARD':-1/3 for i in range(3)}},
 'block_vs_standard_image':{'IMAGE__BLOCK':1,'IMAGE__STANDARD':-1},
 'pca_vs_block_image':{'IMAGE__PCA16':1,'IMAGE__BLOCK':-1},
 'point_vs_image_block':{'POINT_GT__BLOCK':1,'IMAGE__BLOCK':-1},
 'point_vs_image_pca':{'POINT_GT__PCA16':1,'IMAGE__PCA16':-1}}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    with (gzip.open(path,'rt') if str(path).endswith('.gz') else open(path)) as f:
        return json.load(f)


def save(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def table(path,rows):
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)


def key(r):
    return r['class_name'],int(r['seed']),r['condition'],r['image']


def load(repo,matched):
    root=repo/'research/outputs';stage=root/'latent_information_probe_repaired_v1'
    rows=read(root/'cached_information_probe_v1/rows.json')
    locations={key(r):r for r in read(root/'defect_evidence_location_v1/corrected/rows.json.gz')}
    req=read(stage/'request.json.gz')['queries'];mapping={key(r):i for i,r in enumerate(req)}
    assert len(rows)==len(locations)==len(mapping)==11520
    index=np.array([mapping[key(r)] for r in rows]);v=dict(np.load(matched/'vectors.npz'))
    old=dict(np.load(stage/'run/scores.npz'))
    assert sha(matched/'vectors.npz')==read(stage/'matching/receipt.json')['artifacts']['vectors.npz']
    assert sha(stage/'run/scores.npz')==read(stage/'run/receipt.json')['artifacts']['scores.npz']
    for r in rows:
        loc=locations[key(r)];assert loc['global_peak_xy']==req[mapping[key(r)]]['peak_xy']
        assert loc['label']==r['label'] and loc['has_small']==r['has_small']
        if r['label']==0:assert loc['peak_in_background']
    q=v['query'][index].astype(float);n=v['normal'][index].astype(float)
    residual=q-n;d=np.linalg.norm(residual,axis=1)
    assert np.max(abs(d-v['distance'][index]))<1e-12 and (d>1e-12).all()
    scalar=np.column_stack([old['GROUP5'][:,0],d]);u=residual/d[:,None]
    return rows,[locations[key(r)] for r in rows],scalar,u,old


def targets(rows,locations,train):
    """Build labels using only training IDs. Whole-original patterns are permuted."""
    ids=np.flatnonzero(train);yy=np.array([rows[i]['label'] for i in ids])
    point=np.array([int(not locations[i]['peak_in_background']) for i in ids])
    result={'IMAGE':yy.copy(),'POINT_GT':point.copy()}
    cls=np.array([rows[i]['class_name'] for i in ids])
    for seed in range(3):
        target=point.copy()
        for c in sorted(set(cls)):
            names=sorted({rows[i]['image'] for i in ids if rows[i]['class_name']==c and rows[i]['label']==1},
                         key=lambda s:hashlib.sha256(('supervision-sham-'+str(seed)+'/'+s).encode()).digest())
            assert len(names)>1
            donor={name:names[(j+1)%len(names)] for j,name in enumerate(names)}
            lookup={(rows[i]['image'],rows[i]['seed'],rows[i]['condition']):j for j,i in enumerate(ids)}
            for j,i in enumerate(ids):
                r=rows[i]
                if r['class_name']==c and yy[j]:
                    target[j]=point[lookup[donor[r['image']],r['seed'],r['condition']]]
            for condition in sorted({rows[i]['condition'] for i in ids}):
                for source_seed in (17,29,43):
                    cell=np.array([rows[i]['class_name']==c and rows[i]['seed']==source_seed and rows[i]['condition']==condition for i in ids])
                    assert target[cell].sum()==point[cell].sum()
        assert np.array_equal(target[yy==0],yy[yy==0])
        result['SHAM_'+str(seed)]=target
    # Historical class/image-label weights held FIXED across supervision arms.
    weights=np.zeros(len(ids))
    for c in sorted(set(cls)):
        for label in (0,1):
            mask=(cls==c)&(yy==label);assert mask.any()
            weights[mask]=len(ids)/(2*len(set(cls))*mask.sum())
    assert all(set(v)=={0,1} for v in result.values())
    return result,weights


def splits(rows):
    fold=np.array([r['fold'] for r in rows]);cls=np.array([r['class_name'] for r in rows])
    for regime,groups in [('GROUP5',range(5)),('LOCO',sorted(set(cls)))]:
        for group in groups:
            test=(fold==group) if regime=='GROUP5' else (cls==group)
            yield regime,str(group),~test,test


def prepare(repo,matched,stage):
    assert not stage.exists();rows,loc,scalar,u,old=load(repo,matched)
    frozen=repo/'research/outputs/latent_information_probe_repaired_v1'
    expected=read(frozen/'run/split_audit.json');audits=[]
    for regime,group,train,test in splits(rows):
        train_names=sorted({r['image'] for i,r in enumerate(rows) if train[i]})
        test_names=sorted({r['image'] for i,r in enumerate(rows) if test[i]})
        prior=next(a for a in expected if a['regime']==regime and a['group']==group)
        assert train_names==prior['train_originals'] and test_names==prior['test_originals']
        assert not set(train_names)&set(test_names)
        labels,w=targets(rows,loc,train)
        # Target GT mutation must not affect ANY source labels or weights.
        mutated=[dict(r) for r in loc]
        for i in np.flatnonzero(test):mutated[i]['peak_in_background']=not mutated[i]['peak_in_background']
        other,w2=targets(rows,mutated,train)
        assert all(np.array_equal(labels[k],other[k]) for k in labels) and np.array_equal(w,w2)
        audits.append(dict(regime=regime,group=group,train_rows=int(train.sum()),test_rows=int(test.sum()),
            train_originals=train_names,test_originals=test_names,
            target_sha256={k:hashlib.sha256(v.astype('int8').tobytes()).hexdigest() for k,v in labels.items()},
            positive_rows={k:int(v.sum()) for k,v in labels.items()},weights_sha256=hashlib.sha256(w.tobytes()).hexdigest()))
    inputs=[repo/'research/outputs/cached_information_probe_v1/rows.json',
        repo/'research/outputs/defect_evidence_location_v1/corrected/rows.json.gz',
        frozen/'request.json.gz',frozen/'run/scores.npz',frozen/'run/split_audit.json',
        frozen/'run/receipt.json',matched/'vectors.npz']
    stage.mkdir();save(stage/'split_plan.json',audits)
    save(stage/'protocol.json',dict(status='FROZEN_BEFORE_CONTROLLED_FITS',source_sha256=sha(__file__),
        input_sha256={str(p.resolve()):sha(p) for p in inputs},split_plan_sha256=sha(stage/'split_plan.json'),
        runtime={'numpy':'2.4.6','sklearn':'1.8.0'},supervision=list(SUPERVISION),representation_names=list(REPRESENTATIONS),
        arms=list(ARMS),fits=220,primary_contrasts=CONTRASTS,
        sample_budget='Exactly same source/test original IDs WITHIN each fixed split across all arms,11520 total rows and12 seed/condition observations per original. Historical GROUP5 has768 training originals; LOCO760-810. Cross-regime source composition/budget is not identical; primary treatment comparisons are within-regime. All original class/image-label weights held fixed; no GT filtering or class-prior rebalancing after relabeling.',
        label_proxy='IMAGE original image label. POINT_GT: selected peak in any GT component ->1, otherwise0, SOURCE training only. It is a point proxy, not proof patch/receptive field is normal when outside GT.',
        sham='Three prespecified SHA-order cyclic derangements of whole12-label patterns among source anomalous originals within class. All normal-image labels0. Preserves POINT_GT positives per class/seed/condition and total positive weight; no new random seeds selected by performance.',
        representations={'SCALAR':'2 train-standardized scalar columns HF,d.',
          'STANDARD':'SCALAR plus384 train-channel-standardized unit residuals; historical anchor.',
          'BLOCK':'Same386 dimensions/information as STANDARD, divide directional columns by sqrt384. Equivalent stronger L2 penalty for direction, holds scalar scaling unchanged.',
          'PCA16':'Source-only PCA16 on standardized directions, full SVD, each source component standardized then /sqrt16. SCALAR unchanged. Equal aggregate direction variance to BLOCK; spectral truncation and information loss confound pure dimension interpretation.'},
        learner={'C':1.0,'solver':'lbfgs','tol':1e-6,'max_iter':3000},
        evaluation='Image labels remain original for all tests. Primary small-v-normal AUC on identical within-GROUP5-fold pairs in BOTH regimes,72-cell macro. Also all-image AUC,pAUC05,small-GT and outside-small subgroups,old test-normal rank95 oracle FP/FN diagnostic. No target GT in transformation or inference.',
        bootstrap='1000 paired source-original resamples stratified class/image-label; reused across seeds/conditions and both regimes. Conditional on fitted models, no retraining uncertainty; primary all-small within-fold contrasts only. Gap reduction cannot qualify without LOCO gain.',
        interpretation='Factorial diagnostic, not normal-only method or confirmation. Specific point assignment needs comparison to SAME-count sham; positive count/prior shifts otherwise confounded. Do not declare fraction of causal degradation explained. Do not select hyperparameters, classifier or threshold from these outcomes.',
        resources={'CPU_threads':2,'GPU_calls':0,'encoder_calls':0,'wall_limit_seconds':1800},
        safeguards='Stop on nonconvergence or original IMAGE SCALAR/STANDARD prediction mismatch>1e-10. Save scaler/PCA/coef/intercept and verify logits independently. No automatic parameter retry.',
        authorization='User authorized fixed-budget CPU fitting on cached features; no GPU.'))
    print(json.dumps(dict(status='PREPARED',fits=220,split_label_leakage_checks=11)))


def evaluate(rows,loc,pred,raw):
    y=np.array([r['label'] for r in rows]);small=np.array([r['has_small'] for r in rows]);fold=np.array([r['fold'] for r in rows])
    inside=np.array([r['peak_in_small'] for r in loc]);outside=np.array([r['peak_in_background'] for r in loc]);hits=np.array([r['small_hits'] for r in rows])
    cells=collections.defaultdict(list)
    for i,r in enumerate(rows):cells[key(r)[:3]].append(i)
    metrics=[];decisions={};baseline=np.zeros(len(rows),bool)
    for cell,ids in cells.items():
        ii=np.array(ids);nn=ii[y[ii]==0];baseline[ii]=raw[ii]>np.sort(raw[nn])[(95*len(nn)+99)//100-1]
    for regime,z in pred.items():
        dd=np.zeros(z.shape,bool)
        for cell,ids in sorted(cells.items()):
            ii=np.array(ids);nn=ii[y[ii]==0];meta=dict(class_name=cell[0],seed=cell[1],condition=cell[2])
            for ai,arm in enumerate(ARMS):
                t=np.sort(z[nn,ai])[(95*len(nn)+99)//100-1];dd[ii,ai]=z[ii,ai]>t
                d=dd[ii,ai];base=baseline[ii]
                common=dict(**meta,regime=regime,arm=arm,AUROC=roc_auc_score(y[ii],z[ii,ai]),pAUROC05=roc_auc_score(y[ii],z[ii,ai],max_fpr=.05),
                    FP=int(np.sum(d&(y[ii]==0))),FN=int(np.sum(~d&(y[ii]==1))),small_FN=int(np.sum(~d&small[ii])),
                    new_small_FN=int(np.sum(base&~d&small[ii])),rescued_small_FN=int(np.sum(~base&d&small[ii])),
                    old_small_hits_lost=int(np.sum(hits[ii]*base*~d)),oracle_threshold=float(t))
                for name,mask in [('all_small',small),('small_GT',inside),('outside_small',small&outside)]:
                    pp=ii[mask[ii]];same=fold[pp,None]==fold[nn][None,:]
                    c=(z[pp,ai,None]>z[nn,ai][None,:])+.5*(z[pp,ai,None]==z[nn,ai][None,:])
                    assert len(pp)>0 and same.any()
                    # Independent AUC rank formula for pooled pairs.
                    yy=np.concatenate([np.ones(len(pp)),np.zeros(len(nn))]);zz=np.concatenate([z[pp,ai],z[nn,ai]])
                    assert abs(c.mean()-roc_auc_score(yy,zz))<1e-12
                    metrics.append(dict(**common,cohort=name,positive_rows=len(pp),normal_rows=len(nn),
                        within_pairs=int(same.sum()),within_AUC=float(c[same].mean()),pooled_AUC=float(c.mean())))
        decisions[regime]=dd
    summary=[]
    for regime in pred:
        for scope in ['all']+sorted({r['class_name'] for r in rows}):
            for arm in ARMS:
                for cohort in ('all_small','small_GT','outside_small'):
                    mm=[m for m in metrics if m['regime']==regime and m['arm']==arm and m['cohort']==cohort and (scope=='all' or m['class_name']==scope)]
                    summary.append(dict(regime=regime,class_name=scope,arm=arm,cohort=cohort,
                        **{k:float(np.mean([m[k] for m in mm])) for k in ('within_AUC','pooled_AUC','AUROC','pAUROC05')},
                        **{k:sum(m[k] for m in mm) for k in ('FP','FN','small_FN','new_small_FN','rescued_small_FN','old_small_hits_lost')}))
    return metrics,summary,decisions,cells


def bootstrap(rows,pred,cells):
    y=np.array([r['label'] for r in rows]);small=np.array([r['has_small'] for r in rows]);fold=np.array([r['fold'] for r in rows]);images=np.array([r['image'] for r in rows]);cls=np.array([r['class_name'] for r in rows])
    rng=np.random.default_rng(20261028);boots={k:{r:np.zeros(1000) for r in pred} for k in CONTRASTS}
    for c in sorted(set(cls)):
        pos=sorted(set(images[(cls==c)&(y==1)]));neg=sorted(set(images[(cls==c)&(y==0)]));pm={x:i for i,x in enumerate(pos)};nm={x:i for i,x in enumerate(neg)}
        wp=rng.multinomial(len(pos),np.full(len(pos),1/len(pos)),size=1000);wn=rng.multinomial(len(neg),np.full(len(neg),1/len(neg)),size=1000)
        for cell,ids in cells.items():
            if cell[0]!=c:continue
            ii=np.array(ids);pp=ii[small[ii]];nn=ii[y[ii]==0];mask=(fold[pp,None]==fold[nn][None,:]).astype(float)
            a=wp[:,[pm[images[i]] for i in pp]];b=wn[:,[nm[images[i]] for i in nn]];den=np.sum((a@mask)*b,axis=1);assert (den>0).all()
            for regime,z in pred.items():
                credit={arm:((z[pp,ai,None]>z[nn,ai][None,:])+.5*(z[pp,ai,None]==z[nn,ai][None,:]))*mask for ai,arm in enumerate(ARMS)}
                for name,weights in CONTRASTS.items():
                    mat=sum(weight*credit[arm] for arm,weight in weights.items())
                    boots[name][regime]+=np.sum((a@mat)*b,axis=1)/den/72
    result=[]
    for name,b in boots.items():
        for scope,v in [('GROUP5',b['GROUP5']),('LOCO',b['LOCO']),('gap_reduction',b['LOCO']-b['GROUP5'])]:
            result.append(dict(contrast=name,scope=scope,CI95_pp=(100*np.quantile(v,[.025,.975])).tolist()))
    return dict(replicates=1000,seed=20261028,conditional_on_fixed_fits=True,intervals=result)


def run(repo,matched,stage,out):
    assert not out.exists();started=time.monotonic();p=read(stage/'protocol.json')
    assert p['source_sha256']==sha(__file__) and p['runtime']=={'numpy':np.__version__,'sklearn':sklearn.__version__}
    for path,h in p['input_sha256'].items():assert sha(path)==h
    assert sha(stage/'split_plan.json')==p['split_plan_sha256']
    plan=read(stage/'split_plan.json');rows,loc,scalar,u,old=load(repo,matched)
    pred={r:np.full((len(rows),len(ARMS)),np.nan) for r in ('GROUP5','LOCO')}
    out.mkdir();(out/'models').mkdir();audits=[];max_replay=0.;weight_audit=[]
    warnings.simplefilter('error',ConvergenceWarning)
    try:
        for regime,group,train,test in splits(rows):
            labels,w=targets(rows,loc,train);pp=next(x for x in plan if x['regime']==regime and x['group']==group)
            assert hashlib.sha256(w.tobytes()).hexdigest()==pp['weights_sha256']
            assert all(hashlib.sha256(v.astype('int8').tobytes()).hexdigest()==pp['target_sha256'][k] for k,v in labels.items())
            scaler=StandardScaler().fit(np.column_stack([scalar,u])[train])
            transformed=scaler.transform(np.column_stack([scalar,u]));sc=transformed[:,:2];direc=transformed[:,2:]
            pca=PCA(n_components=16,svd_solver='full').fit(direc[train])
            projected=pca.transform(direc);pcscale=projected[train].std(0);assert (pcscale>0).all()
            features={'SCALAR':sc,'STANDARD':transformed,'BLOCK':np.column_stack([sc,direc/np.sqrt(384)]),
                      'PCA16':np.column_stack([sc,projected/pcscale/4])}
            state=dict(scaler_mean=scaler.mean_,scaler_scale=scaler.scale_,pca_mean=pca.mean_,pca_components=pca.components_,pca_scale=pcscale,
                       pca_explained_variance_ratio=pca.explained_variance_ratio_,test_indices=np.flatnonzero(test),train_indices=np.flatnonzero(train))
            # Independent affine reconstruction of held-out preprocessing.
            direct=(np.column_stack([scalar,u])[test]-state['scaler_mean'])/state['scaler_scale']
            assert np.max(abs(direct-transformed[test]))<1e-12
            recovered=(direct[:,2:]-state['pca_mean'])@state['pca_components'].T/state['pca_scale']/4
            assert np.max(abs(recovered-features['PCA16'][test,2:]))<1e-11
            for supervision in SUPERVISION:
                for rep in REPRESENTATIONS:
                    assert time.monotonic()-started<p['resources']['wall_limit_seconds']
                    arm=supervision+'__'+rep;x=features[rep]
                    model=LogisticRegression(**p['learner']).fit(x[train],labels[supervision],sample_weight=w)
                    z=model.predict_proba(x[test])[:,1];pred[regime][test,ARMS.index(arm)]=z
                    logits=x[test]@model.coef_[0]+model.intercept_[0]
                    independent=np.exp(-np.logaddexp(0,-logits));error=float(np.max(abs(independent-z)));max_replay=max(max_replay,error);assert error<1e-12
                    state[arm+'_coef']=model.coef_[0];state[arm+'_intercept']=model.intercept_
                    scalar_logit=x[test,:2]@model.coef_[0,:2]
                    direction_logit=logits-scalar_logit-model.intercept_[0]
                    audits.append(dict(regime=regime,group=group,arm=arm,dimensions=x.shape[1],iterations=int(model.n_iter_[0]),
                        train_rows=int(train.sum()),train_positive_rows=int(labels[supervision].sum()),
                        train_positive_weight=float(w[labels[supervision]==1].sum()),weight_sum=float(w.sum()),
                        coef_norm=float(np.linalg.norm(model.coef_)),scalar_logit_std=float(scalar_logit.std()),direction_logit_std=float(direction_logit.std()),
                        prediction_replay_error=error))
            for rep in ('STANDARD','BLOCK','PCA16'):
                weight_audit.append(dict(regime=regime,group=group,representation=rep,
                    source_direction_total_variance=float(features[rep][train,2:].var(0).sum()),
                    target_direction_total_variance=float(features[rep][test,2:].var(0).sum()),
                    pca16_explained_ratio=float(pca.explained_variance_ratio_.sum())))
            np.savez_compressed(out/'models'/(regime+'_'+group+'.npz'),**state)
            print(json.dumps(dict(stage='controlled_fit',regime=regime,group=group,fits=len(audits),seconds=time.monotonic()-started)),flush=True)
        assert len(audits)==220 and all(np.isfinite(x).all() for x in pred.values())
        parity={r:{rep:float(np.max(abs(pred[r][:,ARMS.index('IMAGE__'+rep)]-old[r][:,ai]))) for rep,ai in [('SCALAR',1),('STANDARD',2)]} for r in pred}
        assert max(v for rr in parity.values() for v in rr.values())<1e-10,parity
        np.savez_compressed(out/'scores.npz',**pred);table(out/'fit_audit.csv',audits);table(out/'representation_audit.csv',weight_audit)
        save(out/'anchor_parity.json',parity)
        metrics,summary,decisions,cells=evaluate(rows,loc,pred,old['GROUP5'][:,0])
        table(out/'metrics.csv',metrics);table(out/'summary.csv',summary)
        np.savez_compressed(out/'oracle_decisions.npz',**decisions)
        save(out/'bootstrap.json',bootstrap(rows,pred,cells))
        assert 'torch' not in sys.modules
        for path,h in p['input_sha256'].items():assert sha(path)==h
        save(out/'receipt.json',dict(status='COMPLETE_CONTROLLED_CPU_FACTORIAL',fits=len(audits),metric_rows=len(metrics),rows=len(rows),
            protocol_sha256=sha(stage/'protocol.json'),source_sha256=sha(__file__),max_prediction_replay_error=max_replay,
            historical_anchor_parity=parity,source_and_target_originals_disjoint=True,input_hashes_unchanged=True,
            model_coefficients_saved=True,GPU_calls=0,encoder_calls=0,wall_seconds=time.monotonic()-started,
            artifacts={str(x.relative_to(out)):sha(x) for x in out.rglob('*') if x.is_file()}))
        print(json.dumps(dict(status='COMPLETE',fits=len(audits),seconds=time.monotonic()-started)),flush=True)
    except BaseException as e:
        save(out/'failure.json',dict(error=repr(e),finished_fits=len(audits),GPU_calls=0));raise


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('mode',choices=['prepare','run'])
    for name in ('repo','matched','stage'):a.add_argument('--'+name,type=Path,required=True)
    a.add_argument('--output',type=Path);args=a.parse_args()
    if args.mode=='prepare':prepare(args.repo,args.matched,args.stage)
    else:run(args.repo,args.matched,args.stage,args.output)
