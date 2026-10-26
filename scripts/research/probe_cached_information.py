"""CPU label-informed diagnostic of cached evidence, not a normal-only detector.

prepare freezes feature matrix and grouped splits; run fits fixed probes and
reports held-out development ranking. No weights or deployment thresholds are
exported. All replicas of each original remain in the same split.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,collections,csv,gzip,hashlib,json,math,time,warnings
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.exceptions import ConvergenceWarning
import sklearn

ARMS=('RAW_HF','LINEAR_HF','LINEAR_MAP','LINEAR_ALL','TREE_HF','TREE_MAP','TREE_ALL','TREE_SHUFFLE')
FEATURES=('area','bbox_fill','peak_over_pixel_threshold','mean_excess_over_pixel_threshold','peak_border_distance','border14_fraction','ring_contrast_ratio','W_support_fraction','H_support_fraction','L_support_fraction','WH_contribution_ratio')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):
    with (gzip.open(p,'rt') if str(p).endswith('.gz') else open(p)) as f:return json.load(f)
def lines(p):
    with gzip.open(p,'rt') as f:return [json.loads(x) for x in f]
def key(r):return r['class_name'],int(r['seed']),r['condition'],r['image']
def save(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def csvsave(p,rr):
    with p.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]),lineterminator='\n');w.writeheader();w.writerows(rr)

def prepare(repo,stage):
    assert not stage.exists();stage.mkdir(parents=True)
    old=repo/'research/outputs/multiscale_region_v1';witness=repo/'research/outputs/rgb_witness_verifier_v1'
    inputs=[old/'prediction/predictions.jsonl.gz',old/'results/paired_images.csv.gz',repo/'research/outputs/local_response_diagnosis_v1/map_extract/blobs.json.gz',witness/'prediction/normal_fit_calibration.json',witness/'evidence/receipt.json']
    er=read(inputs[-1])
    for n,h in er['artifacts'].items():assert sha(witness/'evidence'/n)==h
    preds=sorted(lines(inputs[0]),key=key)
    with gzip.open(inputs[1],'rt') as f:meta={key(r):r for r in csv.DictReader(f)}
    blobs=collections.defaultdict(list)
    for r in read(inputs[2]):
        if r['group']=='test':blobs[key(r)].append(r)
    fitted=read(inputs[3]);evidence=collections.defaultdict(list)
    for p in sorted((witness/'evidence').glob('*_test.jsonl.gz')):
        inputs.append(p)
        for r in lines(p):evidence[key(r)].append(r)
    assert len(preds)==len(meta)==11520
    base_names=['HF_score','HF_pvalue'];map_names=['log_blob_count']+[f'box{w}_over_peak' for w in (7,14,28,56)]+['top2007_over_peak','top56_multitop_over_peak']+list(FEATURES)+['ring_missing']
    rgb_names=[f'{family}_{dimension}_{stat}' for family in ('HI_ALIGN','LO_ALIGN','HI_FIXED') for dimension in ('context','center') for stat in ('min','median','max')]+[f'{family}_third_joint' for family in ('HI_ALIGN','LO_ALIGN','HI_FIXED')]
    features=base_names+map_names+rgb_names;X=[];records=[]
    for p in preds:
        k=key(p);m=meta[k];bb=blobs[k];ee=evidence[k]
        assert {b['blob_id'] for b in bb}=={e['blob_id'] for e in ee}
        v=[p['scores']['HF'],p['p_values']['HF']];peak=p['region'][0];assert peak>0
        v+=[math.log1p(len(bb))]+[x/peak for x in p['region'][1:]]+[p['top2007']/peak,p['multitop'][-1]/peak]
        if bb:
            b=min(bb,key=lambda r:(-r['features']['peak_over_pixel_threshold'],r['blob_id']))['features']
            for name in FEATURES:
                z=b[name]
                if name=='area':z=math.log1p(z)
                if name=='peak_border_distance':z=z/448
                v.append(0. if z is None else float(z))
            v.append(float(b['ring_contrast_ratio'] is None))
        else:v += [0.]*(len(FEATURES)+1)
        normal=fitted[f'{k[0]}_s{k[1]}'];rgb=[];joint=[]
        for family in ('HI_ALIGN','LO_ALIGN','HI_FIXED'):
            z=np.array([e['evidence'][family] for e in ee])/np.array(normal['scales'][family]) if ee else None
            for dim in (0,1):
                for statistic in (np.min,np.median,np.max):rgb.append(float(np.max(statistic(z[:,:,dim],axis=1))) if ee else 0.)
            joint.append(float(np.max(np.sort(np.max(z,axis=2),axis=1)[:,2])) if ee else 0.)
        v+=rgb+joint;assert len(v)==len(features) and np.isfinite(v).all();X.append(v)
        records.append(dict(class_name=k[0],seed=k[1],condition=k[2],image=k[3],label=int(m['label']),has_small=m['has_small']=='True',small_hits=int(m['small_local_hits']),HF_alarm=p['decisions']['HF']))
    originals=collections.defaultdict(list)
    for i,r in enumerate(records):originals[r['image']].append(i)
    assert len(originals)==960 and all(len(v)==12 for v in originals.values())
    folds={}
    for cls in sorted({r['class_name'] for r in records}):
        for label in (0,1):
            names=[n for n,ids in originals.items() if records[ids[0]]['class_name']==cls and records[ids[0]]['label']==label]
            names.sort(key=lambda n:hashlib.sha256(('probe20261026/'+n).encode()).hexdigest())
            for j,n in enumerate(names):folds[n]=j%5
    for r in records:r['fold']=folds[r['image']]
    np.savez_compressed(stage/'matrix.npz',X=np.array(X,dtype=np.float64));save(stage/'rows.json',records)
    protocol=dict(version='CACHED_INFORMATION_SUPERVISED_DIAGNOSTIC_V1',state='FROZEN_BEFORE_PROBE_FITS',source_sha256=sha(__file__),
        input_sha256={str(p.relative_to(repo)):sha(p) for p in inputs},features=features,blocks={'HF':len(base_names),'MAP':len(base_names)+len(map_names),'ALL':len(features)},arms=list(ARMS),
        question='Can existing non-GT image summaries support learned discrimination, and does extra RGB information transfer across object classes?',
        supervision='Real labels from old development originals are used for lightweight probe training. This is NOT normal-only evaluation, an independent confirmation, a mathematical upper bound, or a detector proposal.',
        splits={'GROUP5':'5 fixed class/label-stratified original-image folds; all 12 seed/condition replicas grouped; train four, score one; pooled out-of-fold ranks can have fold calibration drift.',
                'LOCO':'Leave one complete object class out; train the other five. Target normal fit/cal scales remain allowed from historical normal-only protocol; no target anomaly labels in fitting.'},
        exclusions='No filename/category/seed/condition identifier, GT mask, small flag, label, old error flags or GT-matched blob selector enters X. Only the blind peak and all-blob summaries. Near-duplicate/source-scene grouping unavailable.',
        feature_transforms='Area and blob count log1p; peak border distance /448; region/top means /raw peak. Blind-peak ring missing and no-blob values zero with explicit missing/count indicator. RGB context/center divided by sealed normal-fit medians; each witness min/median/max aggregated by maximum over blobs; third joint is max-over-blobs of third-smallest max(normalized context,center). No label-conditioned transformation.',
        learners={'LINEAR':'Training-only StandardScaler; LogisticRegression C=1,lbfgs,max_iter=2000,tol=1e-6.',
                  'TREE':'ExtraTreesClassifier 128 trees,max_depth=4,min_samples_leaf=20,max_features=1.0,n_jobs=2,seed20261026; no hyperparameter selection.',
                  'weights':'Equal total weight per source class/label; 12 replicas share each original contribution.',
                  'shuffle':'TREE_ALL with training labels permuted by whole original within source class, fixed seed; heldout true labels never shuffled.'},
        metrics='Per class/seed/condition full AUROC, small-versus-normal AUROC, standardized pAUROC@FPR0.05; oracle normal-test rank95% threshold used only to expose FP/FN and small-hit tradeoffs, NEVER a deployment threshold or normal-only result.',
        primary='TREE_ALL minus TREE_MAP on LOCO small AUROC; require >=0.01 with paired original-bootstrap95% lower>0, pAUROC gain>=0.01, no class small-AUROC drop below -0.02. This is information qualification, not baseline replacement.',
        secondary='TREE_MAP minus TREE_HF on both splits, and fixed linear controls; no changing primary or winner after results.',
        bootstrap='1000 paired class/label-stratified original resamples, same weights across 12 replicas; conditional on fitted probes, not retraining uncertainty.',
        stop='No feature/threshold/learner/seed sweep after results. No automatic GPU followup. Failure does not prove all full latent features information-theoretically insufficient.',
        resources={'GPU':0,'encoder':0,'CPU_threads':2,'fits':77,'wall_limit_seconds':600},
        artifacts={p.name:sha(p) for p in stage.iterdir()})
    save(stage/'protocol.json',protocol);print(json.dumps(dict(rows=len(records),originals=960,features=len(features),blocks=protocol['blocks'],protocol_sha256=sha(stage/'protocol.json'))))

def run(stage,out):
    assert not out.exists();started=time.monotonic();p=read(stage/'protocol.json');assert p['source_sha256']==sha(__file__)
    for n,h in p['artifacts'].items():assert sha(stage/n)==h
    X=np.load(stage/'matrix.npz')['X'];rr=read(stage/'rows.json');y=np.array([r['label'] for r in rr]);cls=np.array([r['class_name'] for r in rr]);fold=np.array([r['fold'] for r in rr]);images=np.array([r['image'] for r in rr]);classes=sorted(set(cls))
    warnings.simplefilter('error',ConvergenceWarning);predictions={};audits=[]
    for regime,groups in [('GROUP5',list(range(5))),('LOCO',classes)]:
        scores=np.full((len(rr),len(ARMS)),np.nan);scores[:,0]=X[:,0]
        for group in groups:
            test=(fold==group) if regime=='GROUP5' else (cls==group);train=~test
            train_names=set(images[train]);test_names=set(images[test]);assert not train_names&test_names
            if regime=='LOCO':assert set(cls[train]).isdisjoint(set(cls[test]))
            shuffled=y.copy();rng=np.random.default_rng(20261026)
            for c in sorted(set(cls[train])):
                names=sorted(set(images[train&(cls==c)]));labels=np.array([y[np.flatnonzero(images==n)[0]] for n in names]);permuted=rng.permutation(labels)
                for n,label in zip(names,permuted):shuffled[images==n]=label
            for ai,arm in enumerate(ARMS[1:],1):
                assert time.monotonic()-started<600,'CPU wall budget exceeded'
                block='ALL' if arm=='TREE_SHUFFLE' else arm.split('_')[1];xx=X[:,:p['blocks'][block]];yy=shuffled if arm=='TREE_SHUFFLE' else y
                weights=np.zeros(train.sum());source_cls=cls[train];source_y=yy[train]
                for c in sorted(set(source_cls)):
                    for label in (0,1):
                        loc=(source_cls==c)&(source_y==label);assert loc.any();weights[loc]=len(weights)/(2*len(set(source_cls))*loc.sum())
                if arm.startswith('LINEAR'):
                    scaler=StandardScaler().fit(xx[train]);a,b=scaler.transform(xx[train]),scaler.transform(xx[test]);model=LogisticRegression(C=1,solver='lbfgs',max_iter=2000,tol=1e-6)
                else:
                    a,b=xx[train],xx[test];model=ExtraTreesClassifier(n_estimators=128,max_depth=4,min_samples_leaf=20,max_features=1.,n_jobs=2,random_state=20261026)
                model.fit(a,source_y,sample_weight=weights);scores[test,ai]=model.predict_proba(b)[:,1]
            audits.append(dict(regime=regime,group=str(group),train_originals=sorted(train_names),test_originals=sorted(test_names),shared_originals=0,train_classes=sorted(set(cls[train])),test_classes=sorted(set(cls[test]))))
            print(json.dumps(dict(regime=regime,group=str(group),elapsed=time.monotonic()-started)),flush=True)
        assert np.isfinite(scores).all();predictions[regime]=scores
    # All folds finished and scores fixed before outcome metrics/diagnostic ROC thresholds.
    out.mkdir(parents=True);np.savez_compressed(out/'scores.npz',**predictions);save(out/'split_audit.json',audits)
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
        for a,b in [('TREE_ALL','TREE_MAP'),('TREE_MAP','TREE_HF')]:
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
    overall={(r['regime'],r['arm']):r for r in summaries if r['scope']=='all'};a=overall['LOCO','TREE_ALL'];b=overall['LOCO','TREE_MAP'];ci=next(r['CI95'] for r in intervals if r['regime']=='LOCO' and r['contrast']=='TREE_ALL-TREE_MAP')
    class_delta={c:next(r['small_AUROC'] for r in summaries if r['regime']=='LOCO' and r['arm']=='TREE_ALL' and r['scope']==c)-next(r['small_AUROC'] for r in summaries if r['regime']=='LOCO' and r['arm']=='TREE_MAP' and r['scope']==c) for c in classes}
    gates=dict(LOCO_small_gain_001=a['small_AUROC']-b['small_AUROC']>=.01,paired_small_CI_lower_positive=ci[0]>0,LOCO_pAUC_gain_001=a['pAUROC05']-b['pAUROC05']>=.01,no_class_small_drop_over_002=min(class_delta.values())>=-.02)
    csvsave(out/'metrics.csv',metrics);csvsave(out/'summary.csv',summaries);save(out/'bootstrap.json',dict(replicates=1000,seed=20261026,intervals=intervals,conditional_on_fitted_probes=True))
    save(out/'receipt.json',dict(status='QUALIFIED_INFORMATION_ONLY' if all(gates.values()) else 'NO_TRANSFERABLE_RGB_INFORMATION_GATE',gates=gates,LOCO_RGB_small_AUC_delta=class_delta,
        source_sha256=sha(__file__),protocol_sha256=sha(stage/'protocol.json'),rows=11520,originals=960,fits=77,features=X.shape[1],wall_seconds=time.monotonic()-started,
        GPU_calls=0,encoder_calls=0,uses_real_development_training_labels=True,normal_only_result=False,deployment_thresholds=False,independent_confirmation=False,
        label_shuffle_LOCO_AUROC=overall['LOCO','TREE_SHUFFLE']['AUROC'],library_versions={'numpy':np.__version__,'sklearn':sklearn.__version__},
        artifacts={x.name:sha(x) for x in out.iterdir()}))
    print(json.dumps(dict(gates=gates,overall=list(overall.values()),intervals=intervals),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['prepare','run']);p.add_argument('--stage',type=Path,required=True);p.add_argument('--repo',type=Path,default=Path('.'));p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.mode=='prepare':prepare(a.repo,a.stage)
    else:assert a.output is not None;run(a.stage,a.output)
