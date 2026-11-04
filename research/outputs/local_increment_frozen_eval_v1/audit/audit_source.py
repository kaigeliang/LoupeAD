"""Independent frozen-model inference audit. No producer imports or training/proxy replay.
Math inherited verbatim from independently written e4fdf335 auditor; new identity gate follows.
"""
import os

for _k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_k]='2'

os.environ['CUDA_VISIBLE_DEVICES']=''

os.environ['PYTHONDONTWRITEBYTECODE']='1'

import argparse, csv, gzip, hashlib, json, math, sys, time, traceback

from pathlib import Path

import numpy as np

from scipy.special import erf

from scipy.spatial.distance import cdist

CLASSES=('capsules','cashew')

CONDS=('clean','dim','bright','rotate_plus','rotate_minus','blur','combined')

TRAIN=('ordinary','protected','shuffled','synthetic')

ARMS=('official','raw_max','raw_two_layer','rotation_map_mean','rotation_score_mean')+tuple(a+'_'+r for a in TRAIN for r in ('top','max'))

SPLITS={'train':8,'validation':4,'heldout':4,'sham':1}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for x in iter(lambda:f.read(4<<20),b''):h.update(x)
    return h.hexdigest()

def read(path):return json.loads(Path(path).read_text())

def write(path,x):
    with Path(path).open('x') as f:json.dump(x,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')

def load(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}

def normalize(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)

def adapt(x,state):
    x=np.asarray(x,dtype=np.float64)
    h=x@state['down.weight'].T
    h=h*.5*(1+erf(h/math.sqrt(2)))
    return normalize(x+h@state['up.weight'].T)

def nearest(q,b,chunk=32):
    q=np.asarray(q,np.float64);b=np.asarray(b,np.float64)
    return np.concatenate([cdist(q[i:i+chunk],b,'sqeuclidean').min(1)*.5 for i in range(0,len(q),chunk)])

def top(v):
    v=np.asarray(v,np.float64).ravel();n=max(1,len(v)//100)
    return float(sum(sorted(v.tolist())[-n:])/n)

def quant(v,q):
    v=sorted(map(float,v));p=(len(v)-1)*q;i=math.floor(p);f=p-i
    return v[i]+f*(v[min(i+1,len(v)-1)]-v[i])

def official_mask(raw,hw):
    # Independent transcription of pinned official PCA, including its N x 1 morphology.
    import cv2
    from sklearn.decomposition import PCA
    np.random.seed(0)
    pc=PCA(n_components=1,svd_solver='randomized').fit_transform(raw.astype(np.float32))
    m=pc>10;gh,gw=map(int,hw)
    center=m.reshape(gh,gw)[int(gh*.2):int(gh*.8),int(gw*.2):int(gw*.8)]
    if center.sum()<=center.size*.35:m=-pc>10
    kernel=np.ones((3,3),np.uint8)
    m=cv2.dilate(m.astype(np.uint8),kernel)
    return cv2.morphologyEx(m,cv2.MORPH_CLOSE,kernel).astype(bool).ravel()

def auc(labels,scores):
    labels=np.asarray(labels);scores=np.asarray(scores)
    d=scores[labels==1,None]-scores[labels==0][None,:]
    return float(((d>0).sum()+.5*(d==0).sum())/d.size)

def roc(labels,scores):
    labels=np.asarray(labels);scores=np.asarray(scores)
    vals=sorted(set(map(float,scores)),reverse=True)
    return ([0.]+[float((scores[labels==0]>=v).mean()) for v in vals],
            [0.]+[float((scores[labels==1]>=v).mean()) for v in vals],[None]+vals)

class Audit:
    def __init__(self,output,seconds):
        self.out=Path(output);self.out.mkdir(parents=True,exist_ok=False)
        self.start=time.monotonic();self.seconds=seconds;self.checks=0;self.values=0
        self.max_error={};self.bound={};self.distance_samples=[]
    def check(self,v,msg):
        self.checks+=1
        if time.monotonic()-self.start>self.seconds:raise TimeoutError('audit CPU budget')
        if not bool(v):raise AssertionError(msg)
    def eq(self,a,b,msg):self.check(a==b,msg)
    def close(self,a,b,msg,tol=1e-12,kind='scalar'):
        a=np.asarray(a);b=np.asarray(b);self.check(a.shape==b.shape,msg+' shape')
        self.check(np.isfinite(a).all() and np.isfinite(b).all(),msg+' finite')
        error=float(np.max(abs(a-b))) if a.size else 0.
        self.values+=a.size;self.max_error[kind]=max(self.max_error.get(kind,0.),error)
        self.check(error<=tol,msg+' numerical '+str(error))
    def bind(self,path,h=None):
        path=Path(path).resolve();actual=sha(path)
        if h is not None:self.eq(actual,h,'hash '+str(path))
        if str(path) in self.bound:self.eq(actual,self.bound[str(path)],'stable input '+str(path))
        self.bound[str(path)]=actual;return path
    def finish(self,extra):
        for f,h in self.bound.items():self.eq(sha(f),h,'end rehash '+f)
        limits=['No independent optimizer replay; source/plan/logs/endpoint lineage only.',
                'Historically exposed K4/seed0 development protocol; no independent generalization claim.']
        if extra.get('audit_mode')=='PROXY_STOP':
            limits += ['Prediction/metric audit branch is prepared but NOT_RUN; no query array or GT grid loaded.',
                       'Stopped producer sealed proxy manifest identities but not individual proxy blob SHA; audit-start/end hashes establish observed stability only.',
                       'Checkpoint tensors and training/proxy JSON are bound by the original training seal.']
        else:
            limits += ['All saved map scores/decisions replayed; full-bank distances use predefined sampled tokens.',
                       'GT fractions are reused from pinned old evaluation, not new native-mask decoding.',
                       'PCA and OpenCV primitives shared with official definition; no producer imports.']
        receipt=dict(status='PASS',checks=self.checks,numeric_values=self.values,max_error=self.max_error,
            seconds=time.monotonic()-self.start,input_files=len(self.bound),input_sha256=self.bound,
            auditor_sha256=sha(__file__),new_encoder_forwards=0,new_GT_decodes=0,GPU_calls=0,
            limits=limits,**extra)
        write(self.out/'receipt.json',receipt);print(json.dumps({k:receipt[k] for k in ('status','checks','numeric_values','max_error','seconds','input_files')}),flush=True)

def audit_maps(ctx,a):
    run,old=ctx['run'],ctx['old'];records=ctx['records'];tau=read(run/'thresholds.json');raw=read(ctx['root']/'raw_control.json')
    a.eq(len(raw['scores']),168,'raw control scores');allrows={};sample_candidates={}
    for c in CLASSES:
        for cond in CONDS:
            # Fixed 8 image IDs x 4 evenly spaced kept tokens = 32 tokens/group, before scores.
            rr=sorted([r for r in records if r['class_name']==c and r['condition']==cond and r['role']=='query'],key=lambda r:r['id'])
            positions=np.linspace(0,len(rr)-1,8,dtype=int)
            sample_candidates[c,cond]={rr[i]['id'] for i in positions}
    adapted_banks={(c,t):adapt(ctx['banks'][c]['deep'],ctx['states'][c,t]) for c in CLASSES for t in TRAIN}
    recomputed=[];pca_count=0
    for r in records:
        z=load(run/r['file']);f=load(run/r['feature_file']);m=np.asarray(z['maps']);keep=np.asarray(z['keep']);hw=tuple(r['grid_hw']);n=int(np.prod(hw))
        a.eq(m.shape,(13,n),'map shape');a.eq(keep.shape,(n,),'mask shape');a.check(keep.dtype==np.bool_ and keep.any(),'keep valid')
        a.check(np.isfinite(m).all() and m.min()>=0 and m.max()<=2+1e-6,'map domain');a.close(m[:,~keep],np.zeros_like(m[:,~keep]),'mask zeros',0)
        a.eq(f['deep'].shape,(n,384),'deep shape');a.eq(f['mid'].shape,(n,384),'mid shape')
        a.close(np.linalg.norm(f['deep'],axis=1),np.ones(n),'unit deep',1e-6,'unit_norm')
        a.close(normalize(f['raw_deep']),f['deep'],'raw unit consistency',3e-7,'raw_unit')
        a.eq(official_mask(f['raw_deep'],hw).tolist(),keep.tolist(),'independent observed PCA keep');pca_count+=1
        oldr=ctx['oldrec'][r['id'],r['condition']];oz=load(old/oldr['file']);views=oz['views'][:,0].reshape(4,-1).astype(np.float64);views[:,~keep]=0
        a.eq(oz['keep'].ravel().tolist(),keep.tolist(),'old keep exact')
        a.close(m[0],views[0],'official map exact',0,'inherited_map');a.close(m[1],m[0],'raw max shares official map',0)
        a.close(m[3],views.mean(0),'rotation map exact',0,'inherited_map');a.close(m[4],m[3],'rotation scores map same',0)
        for j in (5,7,9,11):a.close(m[j],m[j+1],'readouts share representation',0)
        scores=[top(m[0]),float(m[1].max()),float(m[2].max()),top(m[3]),float(np.mean([top(v) for v in views]))]
        for j in (5,7,9,11):scores.extend((top(m[j]),float(m[j].max())))
        a.close(scores,r['scores'],'all thirteen scores',1e-12,'scores')
        for j,oldj in ((0,0),(3,1),(4,8)):a.close(scores[j],oldr['scores'][oldj],'inherited score',1e-12)
        if r['condition']=='clean':a.close(scores[2],raw['scores'][r['id']],'historical rawdual clean',1e-12)
        recomputed.append(dict(id=r['id'],class_name=r['class_name'],role=r['role'],condition=r['condition'],scores=scores))
        if r['role']=='query' and r['id'] in sample_candidates[r['class_name'],r['condition']]:
            kept=np.flatnonzero(keep);idx=kept[np.linspace(0,len(kept)-1,4,dtype=int)];c=r['class_name']
            d=nearest(f['deep'][idx],ctx['banks'][c]['deep']);mid=nearest(f['mid'][idx],ctx['banks'][c]['mid'])
            a.close(d,m[0,idx],'FP64 fullbank official',2e-5,'NN_official')
            a.close(np.sqrt(m[0,idx]*mid),m[2,idx],'FP64 rawdual',2e-5,'NN_rawdual')
            for j,t in enumerate(TRAIN):
                v=nearest(adapt(f['deep'][idx],ctx['states'][c,t]),adapted_banks[c,t])
                a.close(v,m[5+2*j,idx],'FP64 adapted NN '+t,2e-5,'NN_'+t)
            a.distance_samples.append(dict(id=r['id'],condition=r['condition'],indices=idx.tolist(),arms=['official','raw_two_layer']+list(TRAIN),full_bank_rows=len(ctx['banks'][c]['deep'])))
        allrows[r['id'],r['condition']]=(m,keep,scores)
    for c in CLASSES:
        cal=[r for r in recomputed if r['class_name']==c and r['role']=='cal'];a.eq(len(cal),20,'cal score count')
        for j,arm in enumerate(ARMS):
            values=[r['scores'][j] for r in cal];v=max(values) if arm=='raw_two_layer' else quant(values,.95)
            a.close(v,tau[c][arm],'independent calibration',1e-12,'thresholds')
        a.close(tau[c]['raw_two_layer'],raw['thresholds'][c],'old max20 threshold',1e-12)
    ctx.update(maps=allrows,tau=tau)
    write(a.out/'distance_samples.json',a.distance_samples)
    return dict(scores=936*13,PCA_masks=pca_count,distance_sample_images=len(a.distance_samples),distance_sample_tokens=sum(len(x['indices']) for x in a.distance_samples),distance_arms_per_token=6)

def audit_metrics(ctx,a):
    run,old=ctx['run'],ctx['old'];src=ctx['src'];tau=ctx['tau'];rows=[];supports={}
    for record in ctx['records']:
        if record['role']!='query':continue
        i,c=record['id'],record['condition'];s=src[i];cls=s['class_name'];m,keep,scores=ctx['maps'][i,c]
        oldr=ctx['oldrec'][i,c];z=load(old/'evaluation/masks'/Path(oldr['file']).name)
        frac=z['gt_fraction'].ravel();valid=z['valid_fraction'].ravel();n=m.shape[1];k=max(1,n//100)
        a.eq(len(frac),n,'GT geometry');a.check(np.isfinite(frac).all() and np.isfinite(valid).all(),'GT finite')
        official=scores[0]>tau[cls]['official']
        order0=np.lexsort((np.arange(n),-m[0]))[:k]
        for j,arm in enumerate(ARMS):
            threshold=tau[cls][arm];score=scores[j];alarm=score>threshold;peak=int(np.argmax(m[j]))
            curve_score=score
            if arm=='raw_two_layer':
                alarm=alarm or official;idx=np.flatnonzero(m[j]>threshold)
                if official:idx=np.unique(np.r_[idx,order0])
                a.check(threshold>0 and tau[cls]['official']>0,'OR thresholds positive')
                curve_score=max(score/threshold,scores[0]/tau[cls]['official'])
            elif arm=='rotation_score_mean':
                v=load(old/oldr['file'])['views'][:,0].reshape(4,-1).astype(np.float64);v[:,~keep]=0
                idx=np.unique(np.concatenate([np.lexsort((np.arange(n),-x))[:k] for x in v]))
            elif arm.endswith('_max') or arm=='raw_max':idx=np.flatnonzero(m[j]>threshold) if alarm else np.array([peak])
            else:idx=np.lexsort((np.arange(n),-m[j]))[:k]
            row=dict(id=i,class_name=cls,condition=c,arm=arm,label=int(s['label']),score=score,threshold=threshold,
                curve_score=curve_score,alarm=bool(alarm),peak=peak,peak_GT=bool(frac[peak]>0),peak_valid=bool(valid[peak]==1),
                GT_assessable=bool(s['label']==0 or np.any(frac>0)),support_GT=bool(np.any(frac[idx]>0)),
                valid_support_GT=bool(np.any((frac[idx]>0)&(valid[idx]==1))),any_incomplete_support=bool(np.any(valid[idx]<1)),
                contributing_cells=len(idx))
            rows.append(row);supports[i,c,arm]=dict(indices=idx.tolist(),gt_fraction=frac[idx].tolist(),valid_fraction=valid[idx].tolist())
    keys={(r['id'],r['condition'],r['arm']):r for r in rows};a.eq(len(keys),11648,'query rows128x7x13')
    for r in rows:
        clean=keys[r['id'],'clean',r['arm']];oc=keys[r['id'],'clean','official'];y=bool(r['label'])
        r['new_FP_vs_clean']=r['label']==0 and r['alarm'] and not clean['alarm']
        r['new_FN_vs_clean']=r['label']==1 and not r['alarm'] and clean['alarm']
        r['harm_on_official_clean_correct']=oc['alarm']==y and r['alarm']!=y
    with gzip.open(run/'evaluation/per_image.csv.gz','rt',newline='') as f:csvrows=list(csv.DictReader(f))
    a.eq(len(csvrows),11648,'saved CSV size');a.eq(len({(r['id'],r['condition'],r['arm']) for r in csvrows}),11648,'saved CSV unique')
    for r in csvrows:
        exp=keys[r['id'],r['condition'],r['arm']];a.eq(set(r),set(exp),'CSV fields')
        for k,v in exp.items():
            if isinstance(v,(bool,np.bool_)):a.eq(r[k],str(bool(v)),'CSV bool '+k)
            elif isinstance(v,(int,np.integer)):a.eq(int(r[k]),int(v),'CSV integer '+k)
            elif isinstance(v,(float,np.floating)):a.close(float(r[k]),v,'CSV scalar '+k,1e-12,'CSV')
            else:a.eq(r[k],v,'CSV identity '+k)
    saved=read(run/'evaluation/summary.json');summaries={}
    for cls in CLASSES+('pooled',):
        for cond in CONDS+('nonclean',):
            for arm in ARMS:
                rr=[r for r in rows if r['arm']==arm and (cls=='pooled' or cls==r['class_name']) and (r['condition']!='clean' if cond=='nonclean' else r['condition']==cond)]
                d=dict(class_name=cls,condition=cond,arm=arm,normal=sum(r['label']==0 for r in rr),anomaly=sum(r['label']==1 for r in rr),
                    FP=sum(r['label']==0 and r['alarm'] for r in rr),FN=sum(r['label']==1 and not r['alarm'] for r in rr),
                    new_FP=sum(r['new_FP_vs_clean'] for r in rr),new_FN=sum(r['new_FN_vs_clean'] for r in rr),
                    harm_official_clean_correct=sum(r['harm_on_official_clean_correct'] for r in rr))
                summaries[cls,cond,arm]=d
    a.eq(len(saved['by_condition']),len(summaries),'summary count')
    for r in saved['by_condition']:a.eq(r,summaries[r['class_name'],r['condition'],r['arm']],'summary group exact')
    ids=sorted({r['id'] for r in rows});worst={}
    for arm in ARMS:
        worst[arm]={k:sum(any(keys[i,c,arm]['alarm']!=bool(y) for c in CONDS) for i in ids if src[i]['label']==y) for k,y in (('FP_sources',0),('FN_sources',1))}
    a.eq(worst,saved['worst'],'worst source')
    comparisons={};gates={};changes={};boots={}
    for candidate in ('protected_top','protected_max'):
        suffix=candidate.split('_')[-1]
        controls=['official','raw_max','raw_two_layer','rotation_map_mean','rotation_score_mean','ordinary_'+suffix,'synthetic_'+suffix,'shuffled_'+suffix]
        for control in controls:
            for cond in ('clean','nonclean','all'):
                d=dict(candidate=candidate,control=control,condition=cond,rescued_FN=0,new_FN=0,new_FP=0,removed_FP=0,
                    GT_supported_rescues=0,GT_supported_losses=0,nonGT_rescues=0,GT_unassessable_rescues=0)
                for i in ids:
                    for c in CONDS:
                        if cond=='clean' and c!='clean' or cond=='nonclean' and c=='clean':continue
                        r,q=keys[i,c,candidate],keys[i,c,control]
                        if r['alarm']==q['alarm']:continue
                        if r['label']==1:
                            if r['alarm']:
                                d['rescued_FN']+=1;d['GT_supported_rescues']+=int(r['support_GT'])
                                d['nonGT_rescues']+=int(r['GT_assessable'] and not r['support_GT'])
                                d['GT_unassessable_rescues']+=int(not r['GT_assessable'])
                            else:d['new_FN']+=1;d['GT_supported_losses']+=int(q['support_GT'])
                        elif r['alarm']:d['new_FP']+=1
                        else:d['removed_FP']+=1
                        if cond=='all':changes[candidate,control,i,c]=dict(candidate=candidate,control=control,row=r,control_row=q,
                            support=supports[i,c,candidate],control_support=supports[i,c,control])
                comparisons[candidate,control,cond]=d
            ac,bc=summaries['pooled','clean',candidate],summaries['pooled','clean',control]
            an,bn=summaries['pooled','nonclean',candidate],summaries['pooled','nonclean',control]
            d=comparisons[candidate,control,'nonclean'];name=candidate+'_vs_'+control
            gates[name]=dict(clean_FP=ac['FP']<=bc['FP'],clean_FN=ac['FN']<=bc['FN'],shift_FP=an['FP']<=bn['FP'],shift_FN_gain=an['FN']<bn['FN'],
                normal_worst=worst[candidate]['FP_sources']<=worst[control]['FP_sources'],GT_net_positive=d['GT_supported_rescues']>d['GT_supported_losses'])
            vec=np.zeros((len(ids),2),int)
            for j,i in enumerate(ids):
                y=src[i]['label']
                vec[j,y]=sum(int(keys[i,c,candidate]['alarm']!=bool(y))-int(keys[i,c,control]['alarm']!=bool(y)) for c in CONDS[1:])
            strata=[[j for j,i in enumerate(ids) if src[i]['class_name']==cls and src[i]['label']==y] for cls in CLASSES for y in (0,1)]
            rng=np.random.default_rng(20261104);boot=[]
            for _ in range(2000):
                draw=np.concatenate([rng.choice(st,len(st),replace=True) for st in strata]);boot.append(vec[draw].sum(0))
            boot=np.asarray(boot);ci=[[quant(boot[:,k],q) for k in range(2)] for q in (.025,.975)]
            a.close(ci,saved['paired_count_ci95'][name],'source bootstrap count CI',1e-12,'bootstrap');boots[name]=ci
    a.eq(gates,saved['gates'],'all96 gate booleans');a.eq(len(saved['comparisons']),48,'comparison count')
    for r in saved['comparisons']:a.eq(r,comparisons[r['candidate'],r['control'],r['condition']],'paired counts')
    oldchanges=read(run/'evaluation/changes.json')
    a.eq(len(oldchanges),len(changes),'changed decisions count')
    seen=set()
    for r in oldchanges:
        key=(r['candidate'],r['control'],r['row']['id'],r['row']['condition']);a.check(key not in seen,'changed unique');seen.add(key)
        exp=changes[key]
        for k in ('candidate','control'):a.eq(r[k],exp[k],'changed contrast')
        for side in ('row','control_row'):
            a.eq(set(r[side]),set(exp[side]),'changed row fields')
            for k,v in exp[side].items():
                if isinstance(v,(float,np.floating)):a.close(r[side][k],v,'changed scalar',1e-12,'changes')
                else:a.eq(r[side][k],v,'changed exact field '+k)
        for side in ('support','control_support'):
            a.eq(r[side]['indices'],exp[side]['indices'],'changed contributing indices')
            for k in ('gt_fraction','valid_fraction'):a.close(r[side][k],exp[side][k],'changed support '+k,0,'support')
    required=['official','ordinary_max','synthetic_max','raw_max','raw_two_layer','rotation_map_mean','rotation_score_mean']
    decision='DEVELOPMENT_SIGNAL' if all(all(gates['protected_max_vs_'+c].values()) for c in required) else 'NO_GO_FIXED_RECIPE'
    a.eq(saved['status'],decision,'scientific decision')
    curves=read(run/'evaluation/roc_curves.json');a.eq(len(curves),2*7*13,'ROC coverage')
    for r in curves:
        rr=[keys[i,r['condition'],r['arm']] for i in ids if src[i]['class_name']==r['class_name']]
        labels=[x['label'] for x in rr];scores=[x['curve_score'] for x in rr]
        a.close(auc(labels,scores),r['auc'],'AUROC pair wins',1e-12,'AUROC')
        fpr,tpr,thresholds=roc(labels,scores)
        a.close(fpr,r['fpr'],'ROC FPR',1e-12,'ROC');a.close(tpr,r['tpr'],'ROC TPR',1e-12,'ROC')
        a.eq(r['thresholds'][0],None,'ROC infinity endpoint');a.close(thresholds[1:],r['thresholds'][1:],'ROC thresholds',1e-12,'ROC')
    compact=dict(status=decision,pooled=[summaries['pooled',c,t] for c in ('clean','nonclean') for t in ARMS],worst=worst,gates=gates,
        paired_comparisons=list(comparisons.values()),paired_count_ci95=boots,changes=len(changes),
        GT_unassessable_observations=sum(not keys[i,c,'official']['GT_assessable'] for i in ids for c in CONDS))
    write(a.out/'metrics_recompute.json',compact)
    return dict(query_rows=len(rows),changed_decisions=len(changes),gates=len(gates)*6,scientific_status=decision,
                pooled_nonclean={t:{k:summaries['pooled','nonclean',t][k] for k in ('FP','FN')} for t in ARMS})

def selftest():
    import tempfile
    with tempfile.TemporaryDirectory(prefix='ab010-audit-selftest-') as temp:
        a=Audit(Path(temp)/'audit',60);rng=np.random.default_rng(4)
        x=normalize(rng.normal(size=(13,17)));state={'down.weight':rng.normal(size=(3,17)),'up.weight':np.zeros((17,3))}
        a.close(adapt(x,state),x,'identity',1e-14)
        state['up.weight']=rng.normal(size=(17,3))*.03;y=adapt(x,state)
        a.close(np.linalg.norm(y,axis=1),np.ones(13),'unit',1e-14)
        b=normalize(rng.normal(size=(19,17)));manual=np.array([min(sum((q-v)**2)/2 for v in b) for q in x])
        a.close(nearest(x,b),manual,'cdist/direct',1e-14)
        for n in (1,2,20,127):
            v=rng.normal(size=n)
            for q in (0,.025,.5,.95,.975,1):a.close(quant(v,q),np.quantile(v,q),'quantile',1e-14)
        a.close(top(np.r_[3.,2.,np.zeros(298)]),5/3,'full-grid floor1%',0)
        a.close(auc([0,0,1,1],[1,1,1,2]),.75,'tied AUROC',0)
        f,t,th=roc([0,0,1,1],[1,1,1,2]);a.eq(f,[0.,0.,1.],'tied ROC fpr');a.eq(t,[0.,.5,1.],'tied ROC tpr')
        a.eq(ARMS.index('protected_max'),8,'candidate not final trap')
        rejects=0
        for aa,bb,tol in ((1.,2.,1e-12),(np.array([1]),np.array([1,2]),0),(float('nan'),0,1)):
            try:a.close(aa,bb,'intentional reject',tol)
            except AssertionError:rejects+=1
        a.eq(rejects,3,'reject coverage')
        result=dict(status='PASS',checks=a.checks,numeric_values=a.values,deliberate_rejections=rejects,auditor_sha256=sha(__file__))
        print(json.dumps(result));return result

def verify_frozen(root,a):
    root=Path(root);run=root/'attempt01'
    p=read(a.bind(root/'protocol.json'));a.eq(p['status'],'FROZEN','protocol frozen')
    a.eq(p['stage'],'FROZEN_CHECKPOINT_DIAGNOSTIC','authorized diagnostic stage')
    a.eq(p['new_optimizer_updates'],0,'new optimizer updates forbidden')
    a.eq(p['classes'],list(CLASSES),'classes');a.eq(p['arms'],list(ARMS),'arms')
    a.eq((p['seed'],p['rank'],p['updates']),(0,8,600),'original setting')
    a.eq((p['forward_cap'],p['expected_forwards'],p['wall_seconds']),(800,772,1500),'new fixed budget')
    a.eq(p['candidate'],'protected_max','fixed primary')
    status=read(a.bind(root/'pipeline_status.json'));a.eq(status['status'],'COMPLETE','pipeline complete')
    seal=read(a.bind(run/'prediction_seal.json'));a.eq(seal['status'],'SEALED_PRE_GT','prediction sealed')
    a.eq(seal['GT_decodes'],0,'no GT before prediction seal');a.eq(seal['updates'],0,'no training')
    a.eq(seal['original_training_updates'],4800,'historical updates distinct')
    a.bind(root/'protocol.json',seal['protocol_sha256'])
    contract=read(a.bind(root/'contract.json',seal['contract_sha256']))
    for f,h in contract['files'].items():a.bind(root/f,h)
    for f,h in seal['files'].items():a.bind(run/f,h)
    for f,h in seal['bindings'].items():a.bind(f,h)
    parent=Path(p['parent']);old=Path(p['acquisition']);training_root=Path(p['training_root']);oldtrain=training_root/'attempt01'
    for f,h in p['parent_sha256'].items():a.bind(parent/f,h)
    for f,h in p['acquisition_sha256'].items():a.bind(old/f,h)
    for f,h in p['training_bindings'].items():a.bind(training_root/f,h)
    for f,h in read(training_root/'contract.json')['files'].items():a.bind(training_root/f,h)
    original_p=read(training_root/'protocol.json')
    for key in ('classes','seed','rank','updates','lr','tail_weight','anchor_weight','preserve_weight','classification_weight','train_bank_per_source','train_normal_tokens','train_transforms','parent','parent_sha256','acquisition','acquisition_sha256','data_root','arms','candidate','threshold'):
        a.eq(p[key],original_p[key],'unchanged scientific setting '+key)
    trseal=read(oldtrain/'training_seal.json');a.eq(trseal['status'],'PROXY_COLLAPSE_STOP','old proxy stop unchanged')
    a.bind(oldtrain/'training.json',trseal['training_sha256'])
    a.check(not(oldtrain/'prediction_seal.json').exists(),'old run not retroactively completed')
    for forbidden in ('training.json','training_seal.json','proxy_manifest.json','proxy_metrics.json','proxies','checkpoints'):
        a.check(not(run/forbidden).exists(),'new run has no training/proxy output '+forbidden)
    cr=read(run/'checkpoint_receipt.json');a.eq(cr['status'],'FROZEN_CHECKPOINTS_LOADED_BEFORE_QUERY','weights loaded prequery')
    a.eq(cr['new_optimizer_updates'],0,'checkpoint no updates');a.eq(cr['original_training_status'],'PROXY_COLLAPSE_STOP','receipt old STOP')
    a.eq(Path(cr['training_root']).resolve(),training_root.resolve(),'training root identity')
    a.bind(oldtrain/'training_seal.json',cr['training_seal_sha256']);a.bind(oldtrain/'training.json',cr['training_sha256'])
    training=read(oldtrain/'training.json');expected={(c,t) for c in CLASSES for t in TRAIN}
    a.eq(len(training),8,'old8checkpoints');a.eq({(r['class_name'],r['arm']) for r in training},expected,'old weights coverage')
    a.eq(len(cr['checkpoints']),8,'new8weights');a.eq({(r['class_name'],r['arm']) for r in cr['checkpoints']},expected,'new receipt weights coverage')
    crows={(r['class_name'],r['arm']):r for r in cr['checkpoints']}
    import torch
    torch.set_num_threads(2);states={}
    for r in training:
        c,t=r['class_name'],r['arm'];f=oldtrain/r['checkpoint'];h=p['checkpoint_sha256'][c+'/'+t]
        a.eq(r['sha256'],h,'explicit selected weight');a.bind(f,h)
        a.eq(Path(crows[c,t]['file']).resolve(),f.resolve(),'loaded checkpoint path')
        a.eq(crows[c,t]['sha256'],h,'loaded weight hash');a.eq(crows[c,t]['original_updates'],600,'loaded endpoint')
        ck=torch.load(f,map_location='cpu',weights_only=True);a.eq(ck['updates'],600,'old endpoint updates')
        a.eq(r['history'][-1]['step'],599,'old last step unchanged')
        states[c,t]={k:v.detach().numpy().astype(np.float64) for k,v in ck['adapter'].items()}
        a.eq(set(states[c,t]),{'down.weight','up.weight'},'state keys')
        a.eq(states[c,t]['down.weight'].shape,(8,384),'down weight');a.eq(states[c,t]['up.weight'].shape,(384,8),'up weight')
        a.check(all(np.isfinite(v).all() for v in states[c,t].values()),'finite weights')
    co=read(parent/'cohort.json');src={r['id']:r for r in co['samples']};a.eq(len(src),168,'source inventory')
    refs={c:co['references'][c]['0'] for c in CLASSES}
    for r in src.values():a.eq(r['id'],r['image'],'canonical source identity')
    for c in CLASSES:
        a.eq(len(set(refs[c])),4,'K4');a.check(set(refs[c]).isdisjoint(src),'reference/cal/query isolation')
        for role,y,n in (('cal',0,20),('query',0,32),('query',1,32)):
            a.eq(sum(r['class_name']==c and r['role']==role and r['label']==y for r in src.values()),n,'cohort stratum')
    arrays=read(run/'array_manifest.json');a.eq(len(arrays),1872,'only936feature/map pairs')
    a.eq(len({r['file'] for r in arrays}),1872,'unique saved arrays')
    hashes={r['file']:r['sha256'] for r in arrays}
    for r in arrays:a.bind(run/r['file'],r['sha256'])
    records=read(run/'predictions.json');expected={(i,c) for i,r in src.items() for c in (('clean',) if r['role']=='cal' else CONDS)}
    a.eq(len(records),936,'936observations');a.eq(len({(r['id'],r['condition']) for r in records}),936,'unique observations')
    a.eq({(r['id'],r['condition']) for r in records},expected,'complete observations')
    for r in records:
        a.eq((r['role'],r['class_name']),(src[r['id']]['role'],src[r['id']]['class_name']),'role/class')
        a.eq(r['sha256'],hashes[r['file']],'map bound');a.eq(r['feature_sha256'],hashes[r['feature_file']],'feature bound')
        a.eq(len(r['scores']),13,'score arms')
    a.eq(set(run.glob('maps/*.npz')),{run/r['file'] for r in records},'exact maps inventory')
    a.eq(set(run.glob('features/*.npz')),{run/r['feature_file'] for r in records},'exact features inventory')
    expected_qual=[i for c in CLASSES for i in sorted(i for i,r in src.items() if r['class_name']==c and r['role']=='cal')[:2]]
    qual=read(a.bind(run/'qualification.json'));a.eq(qual['status'],'PASS','producer qualification')
    a.eq([r['id'] for r in qual['checks']],expected_qual,'qualification fixed normal IDs')
    for r in qual['checks']:a.check(np.isfinite(r['error']) and 0<=r['error']<=2e-5,'reported encoder parity')
    ledger=[json.loads(s) for s in (run/'forwards.jsonl').read_text().splitlines()]
    expected_reasons=['qualification|'+i for i in expected_qual]
    for c in CLASSES:
        for i in sorted(i for i,r in src.items() if r['class_name']==c and r['role']=='query'):
            expected_reasons.extend(i+'|'+cond for cond in CONDS[1:])
    a.eq(len(ledger),772,'772newforwards');a.eq([r['n'] for r in ledger],list(range(1,773)),'ledger sequence')
    a.eq([r['reason'] for r in ledger],expected_reasons,'exact4qualification+768queryplan')
    a.eq(seal['forwards'],772,'sealed forwardcount');a.check(seal['seconds']<p['wall_seconds'] and seal['peak_allocated_bytes']<p['gpu_bytes'],'resource caps')
    parity=read(run/'parity.json');a.eq(len(parity),936,'parity coverage')
    a.eq({(r['id'],r['condition']) for r in parity},expected,'parity identities')
    for r in parity:a.check(np.isfinite(r['error']) and 0<=r['error']<=2e-5,'reported original NN parity')
    costs=read(run/'costs.json');a.eq(len(costs),936,'936costs');a.eq({(r['id'],r['condition']) for r in costs},expected,'cost identities')
    a.eq(sum(r['fresh_encoder'] for r in costs),768,'fresh encoder bookkeeping')
    for r in costs:a.check(np.isfinite(r['seconds']) and r['seconds']>=0 and r['fresh_encoder']==(r['condition']!='clean'),'cost semantics')
    oldrec={(r['id'],r['condition']):r for r in read(old/'predictions.json')};oldeval=read(old/'evaluation/receipt.json')
    for r in records:
        rr=oldrec[r['id'],r['condition']];a.bind(old/rr['file'],rr['sha256'])
        if r['role']=='query':
            f='masks/'+Path(rr['file']).name;a.bind(old/'evaluation'/f,oldeval['outputs'][f])
    receipt=read(a.bind(run/'evaluation/receipt.json'));a.eq(receipt['status'],'COMPLETE','evaluation completed')
    a.bind(run/'prediction_seal.json',receipt['seal_sha256'])
    for f,h in receipt['outputs'].items():a.bind(run/'evaluation'/f,h)
    # Exact old bank/reference reconstruction only, no proxy data or training replay.
    fm={r['file']:r['sha256'] for r in read(parent/'feature_manifest.json')}
    bm={r['class_name']:r for r in read(parent/'bank_manifest.json') if r['seed']==0};banks={}
    for c in CLASSES:
        br=bm[c];a.bind(parent/br['file'],br['sha256']);banks[c]=load(parent/br['file'])
        a.eq([(r['image'],r['angle']) for r in br['blocks']],[(i,d) for i in refs[c] for d in range(0,360,45)],'original bank order')
        parts={'deep':[],'mid':[]}
        for b in br['blocks']:
            a.bind(parent/b['feature_file'],fm[b['feature_file']]);z=load(parent/b['feature_file'])
            for k in parts:parts[k].append(z[k])
        for k in parts:a.close(banks[c][k],np.concatenate(parts[k]),'original '+k+' bank exact',0,'bank_identity')
    return dict(root=root,run=run,p=p,seal=seal,src=src,refs=refs,records=records,parent=parent,old=old,oldrec=oldrec,states=states,banks=banks,training_root=str(training_root))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path);parser.add_argument('--output',type=Path)
    parser.add_argument('--seconds',type=int,default=1800);parser.add_argument('--selftest',action='store_true');args=parser.parse_args()
    if args.selftest:selftest();return
    if args.root is None or args.output is None:parser.error('--root and --output required')
    if not 60<=args.seconds<=2400:parser.error('CPU seconds must be60..2400')
    a=Audit(args.output,args.seconds)
    try:
        (a.out/'audit_source.py').write_bytes(Path(__file__).read_bytes())
        ctx=verify_frozen(args.root,a);print('FROZEN_SOURCE_IDENTITY_PASS',flush=True)
        maps=audit_maps(ctx,a);print('MAPS_SCORES_MASKS_PASS',flush=True)
        metrics=audit_metrics(ctx,a);print('METRICS_PASS',flush=True)
        a.finish(dict(audit_mode='FROZEN_INFERENCE_ONLY',map_audit=maps,metric_audit=metrics,
            original_training_status='PROXY_COLLAPSE_STOP',training_root=ctx['training_root'],
            new_optimizer_updates=0,new_encoder_forwards_in_production=772,old_checkpoint_count=8,
            old_proxy_reaudit=False,qualification_scope='Fresh encoder parity is frozen-producer reported; this audit does not re-encode.',
            efficiency_scope='Recorded timings are shared all-arm/cache pipeline costs, not isolated single-candidate latency.'))
    except BaseException as e:
        write(a.out/'failure.json',dict(status='FAIL',error=repr(e),traceback=traceback.format_exc(),checks=a.checks,
            numeric_values=a.values,max_error=a.max_error,seconds=time.monotonic()-a.start,auditor_sha256=sha(__file__)))
        raise

if __name__=='__main__':main()
