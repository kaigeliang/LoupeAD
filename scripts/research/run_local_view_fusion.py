"""Frozen normal-only local view pooling: preflight, bounded rebuild, fit/score, evaluate.

Each stage writes a NEW directory. Upstream frozen source/cache remains read-only.
"""
import argparse, hashlib, importlib.util, itertools, json, os, sys, time
from pathlib import Path
for _key in ["OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS"]:
    os.environ[_key]="2"
import numpy as np

ARMS=['single','score_mean','map_mean','median','max','zmean','global_cov','global_image_cov','local_diag','local_cov','support_shuffle','view_shuffle']
SIMPLE=['score_mean','map_mean','median','max','zmean','global_cov','global_image_cov','local_diag']
PIXEL=['pixel_auroc','pixel_ap','aupro_005','aupro_030']

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(p,x):
    with Path(p).open('x') as f:json.dump(x,f,indent=2,sort_keys=True,allow_nan=False)
def token(s):return hashlib.sha256(s.encode()).hexdigest()[:16]
def rng(s):return np.random.default_rng(int(hashlib.sha256(s.encode()).hexdigest()[:16],16))
def load_module(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def setup(protocol):
    p=read(protocol);assert p['status']=='FROZEN'
    assert sha(__file__)==p['runner_sha256']
    root=Path(p['source_root'])
    for path,h in p['inputs'].items():assert sha(root/path)==h,path
    sel=read(root/'research/outputs/p1_cpu_prep/selection_manifest.json')
    rows=[]
    for c in p['classes']:
        sp=sel['classes'][c];ordered=sorted(sp['calibration'],key=lambda x:hashlib.sha256(x.encode()).hexdigest())
        for role,ids in [('fit',ordered[:16]),('cal',ordered[16:]),('query',sp['queries']['normal']+sp['queries']['anomaly'])]:
            for image in ids:rows.append(dict(image=image,class_name=c,role=role,token=token(image)))
    assert len(rows)==224 and len({r['image'] for r in rows})==224
    return p,root,sel,rows

def preflight(p,root,sel,rows,out):
    prep=read(root/'research/outputs/p1_cpu_prep/prepared_files.json');items={x['source_path']:x for x in prep['files']}
    refs={r for c in p['classes'] for s in p['seeds'] for r in sel['classes'][c]['references'][str(s)]['4']}
    assert len(refs)==47 and not refs&{r['image'] for r in rows}
    hashes={};imagehashes=[]
    for path in sorted(refs|{r['image'] for r in rows}):
        item=items[path];actual=sha(root/item['local_path']);assert actual==item['sha256'];hashes[path]=actual;imagehashes.append(actual)
    assert len(set(imagehashes))==271
    # Verify encoder/source pins but do not load a model or read GT pixels.
    sys.path.insert(0,str(root/'scripts/p1'))
    from run_rotref_minimal import verify_transferred_pins
    verify_transferred_pins()
    audit={'status':'ASSETS_PASS_CACHE_INSUFFICIENT','image_sha256':hashes,'unique_rgb':271,'references':47,'normal_fit':64,'normal_cal':64,'query':96,'forwards_required':1272,'model_forwards':0,'gt_decodes':0,'old_view_scores':{'path':str(root/p['old_scores']),'sha256':sha(root/p['old_scores']),'contains':'scalar image scores only, no per-view patch grids/features'},'producer_evidence':'run_rotation_gamma_tta_v1 saves scalar view_rows; run_query_rotation_screen only saves masked fused maps for anomaly queries, no normal grids or individual4view grids. Cannot invert mean into4views.'}
    save(out/'cache_audit.json',audit);print(json.dumps({k:v for k,v in audit.items() if k!='image_sha256'}),flush=True)

def rebuild(p,root,sel,rows,out):
    sys.path.insert(0,str(root/'scripts/p1'))
    from run_rotref_minimal import load_frozen_model, nearest_gpu
    from trace_core import normalize_features, nearest, official_image_score
    import cv2,torch,faiss
    assert torch.cuda.is_available();os.environ['XFORMERS_DISABLED']='1'
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_num_threads(2);faiss.omp_set_num_threads(2)
    config=read(root/'research/p1/configs/rotation_diagnostic.json');model=load_frozen_model('cuda:0',config)
    from src.utils import rotate_image
    expected={(r['image'],r['seed'],r['rotation_k']):r['score'] for r in read(root/p['old_scores']) if r['gamma']==1.}
    start=time.monotonic();count=0;parity=[];replay=[];manifest=[]
    def feat(t):
        nonlocal count
        assert count<p['resources']['encoder_forwards_cap'];assert time.monotonic()-start<p['resources']['gpu_seconds_cap'];count+=1
        v=model.extract_features(t);assert np.isfinite(v).all()
        assert torch.cuda.max_memory_allocated()<=p['resources']['gpu_allocated_bytes_cap'];return v
    def rgb(path):
        x=cv2.imread(str(root/'data/visa_p1/raw'/path));assert x is not None;return cv2.cvtColor(x,cv2.COLOR_BGR2RGB)
    try:
        for c in p['classes']:
            refs=sorted({r for seed in p['seeds'] for r in sel['classes'][c]['references'][str(seed)]['4']});cache={}
            for r in refs:
                im=rgb(r)
                for a in range(0,360,45):
                    t,_=model.prepare_image(rotate_image(im,a) if a else im);cache[r,a]=feat(t)
            banks={}
            for seed in p['seeds']:
                refset=sel['classes'][c]['references'][str(seed)]['4'];b=normalize_features(np.concatenate([cache[r,a] for r in refset for a in range(0,360,45)]));bt=torch.from_numpy(b).cuda();banks[seed]=(b,bt,(bt*bt).sum(1))
            for i,row in enumerate(r for r in rows if r['class_name']==c):
                im=rgb(row['image']);t,grid=model.prepare_image(im);fs=[feat(torch.rot90(t,k,(1,2)).contiguous()) for k in range(4)]
                np.random.seed(0);keep=np.asarray(model.compute_background_mask(fs[0],grid,threshold=10,masking_type=True),bool).reshape(grid);assert keep.sum()>=64
                xs=[normalize_features(f) for f in fs];views=[]
                for seed,(b,bt,bn) in banks.items():
                    maps=[]
                    for k,x in enumerate(xs):
                        qt=torch.from_numpy(x).cuda();d,idx=nearest_gpu(bt,bn,qt,(qt*qt).sum(1,keepdim=True),torch)
                        if i==0:
                            rd,ri=nearest(b,x);err=float(np.max(np.abs(rd-d)));assert err<=2e-5;parity.append(dict(class_name=c,seed=seed,view=k,max_error=err,index_disagreements=int((ri!=idx).sum())))
                        sh=grid if k%2==0 else grid[::-1];g=np.ascontiguousarray(np.rot90(d.reshape(sh),-k));assert g.shape==tuple(grid);maps.append(g)
                        val=official_image_score(g,keep);err=abs(val-expected[row['image'],seed,k]);assert err<=2e-5,('SCORE_REPLAY',row['image'],seed,k,err)
                        replay.append(err)
                    views.append(maps)
                path=out/(row['token']+'.npz');np.savez_compressed(path,views=np.array(views),features=xs[0],keep=keep,original_hw=np.array(im.shape[:2]),grid_hw=np.array(grid))
                manifest.append(dict(**row,file=path.name,sha256=sha(path),rgb_sha256=sha(root/'data/visa_p1/raw'/row['image'])))
                if (i+1)%8==0:print('REBUILD',c,i+1,'forwards',count,'seconds',round(time.monotonic()-start,1),flush=True)
            del banks,cache
        assert count==1272 and len(manifest)==224 and len(replay)==2688
        save(out/'manifest.json',manifest);save(out/'receipt.json',dict(status='CACHE_REBUILT',forwards=count,elapsed_seconds=time.monotonic()-start,peak_gpu_bytes=torch.cuda.max_memory_allocated(),parity=parity,replay_count=len(replay),max_score_replay_error=max(replay),manifest_sha256=sha(out/'manifest.json'),gt_decodes=0))
    except Exception as e:
        save(out/'failure.json',dict(status='ENGINEERING_FAILURE',error=str(e),forwards=count,elapsed_seconds=time.monotonic()-start));raise

def weights(x,diagonal=False):
    cov=np.cov(np.asarray(x,dtype=np.float64),rowvar=False,ddof=1)
    v=np.diag(cov);ridge=max(float(np.trace(cov))/4*1e-8,1e-12)
    S=(np.diag(v) if diagonal else .5*cov+.5*np.diag(v))+ridge*np.eye(4)
    best=None
    for n in range(1,5):
        for ids in itertools.combinations(range(4),n):
            ix=list(ids);u=np.linalg.solve(S[np.ix_(ix,ix)],np.ones(n));u/=u.sum()
            if np.min(u)<-1e-10:continue
            w=np.zeros(4);w[ix]=np.maximum(u,0);w/=w.sum();val=float(w@S@w)
            if best is None or val<best[0]:best=(val,w)
    assert best is not None
    return .125+.5*best[1]

def render(grid,hw):
    import torch
    from scipy.ndimage import gaussian_filter
    x=torch.from_numpy(np.asarray(grid,dtype=np.float32).copy())[None,None]
    return gaussian_filter(torch.nn.functional.interpolate(x,size=tuple(int(v) for v in hw),mode='bilinear',align_corners=False)[0,0].numpy(),sigma=4)

def score(grid,keep):
    x=np.where(keep,grid,0).ravel().astype(np.float64);n=int(len(x)*.01)
    return float(np.sort(x)[-max(1,n):].mean())

def check_stage(path,stage,out,receipt_name,status):
    upstream=read(path/'execution.json');current=read(out/'execution.json')
    assert upstream['stage']==stage
    assert upstream['protocol_sha256']==current['protocol_sha256']
    assert upstream['script_sha256']==current['script_sha256']
    assert read(path/receipt_name)['status']==status


def fit_score(p,root,sel,rows,cache,out):
    from sklearn.cluster import KMeans
    import torch
    torch.set_num_threads(2)
    check_stage(cache,'rebuild',out,'receipt.json','CACHE_REBUILT')
    start=time.monotonic();manifest=read(cache/'manifest.json');assert sha(cache/'manifest.json')==read(cache/'receipt.json')['manifest_sha256']
    assert len(manifest)==len(rows) and {(r['image'],r['token'],r['role'],r['class_name']) for r in manifest}=={(r['image'],r['token'],r['role'],r['class_name']) for r in rows}
    for r in manifest:
        assert r['file']==r['token']+'.npz'
        assert sha(cache/r['file'])==r['sha256']
    records=[];params={};outputs=[]
    for c in p['classes']:
        fit=[r for r in rows if r['class_name']==c and r['role']=='fit'];F=[];D=[];owners=[];fit_image_scores=[]
        for j,r in enumerate(fit):
            with np.load(cache/(r['token']+'.npz')) as z:
                ids=rng('sample|'+r['image']).choice(np.flatnonzero(z['keep']),64,replace=False);F.append(z['features'][ids].astype(np.float64));D.append(z['views'].reshape(3,4,-1)[:,:,ids].transpose(2,0,1));owners.extend([j]*64)
                fit_image_scores.append([[score(v,z['keep']) for v in vv] for vv in z['views']])
        F=np.concatenate(F);D=np.concatenate(D);owners=np.array(owners)
        km=KMeans(n_clusters=8,n_init=1,random_state=0,max_iter=100,algorithm='lloyd').fit(F);labels=km.labels_;centers=km.cluster_centers_
        cluster_info=[dict(tokens=int((labels==k).sum()),sources=int(len(set(owners[labels==k])))) for k in range(8)]
        clparams=[]
        for si,seed in enumerate(p['seeds']):
            base=weights(D[:,si]);iw=weights(np.array(fit_image_scores)[:,si]);med=np.median(D[:,si],axis=0);iqr=np.maximum(np.diff(np.quantile(D[:,si],[.25,.75],axis=0),axis=0)[0],1e-8)
            lc=[];ld=[];fallback=[]
            for k,info in enumerate(cluster_info):
                fb=info['tokens']<32 or info['sources']<4;fallback.append(fb);selD=D[labels==k,si]
                lc.append(base if fb else weights(selD));ld.append(weights(D[:,si],True) if fb else weights(selD,True))
            clparams.append(dict(global_cov=base.tolist(),global_image_cov=iw.tolist(),local_cov=np.array(lc).tolist(),local_diag=np.array(ld).tolist(),median=med.tolist(),iqr=iqr.tolist(),fallback=fallback))
        params[c]=dict(centers=centers.tolist(),clusters=cluster_info,per_seed=clparams,fit_sources=[r['image'] for r in fit])
        for r in (r for r in rows if r['class_name']==c):
            with np.load(cache/(r['token']+'.npz')) as z:
                X=z['features'].astype(np.float64);dist=((X[:,None]-centers[None])**2).sum(2);cl=dist.argmin(1);keep=z['keep'];hw=z['original_hw'];allmaps=[];allweights=[]
                ids=np.flatnonzero(keep);perm=rng('shuffle|'+r['image']).permutation(len(ids))
                for si,seed in enumerate(p['seeds']):
                    par=clparams[si];v=z['views'][si].astype(np.float64);w=np.array(par['local_cov'])[cl].T.reshape(v.shape);wd=np.array(par['local_diag'])[cl].T.reshape(v.shape);sh=w.reshape(4,-1).copy();sh[:,ids]=sh[:,ids[perm]];sh=sh.reshape(w.shape)
                    assert np.array_equal(np.sort(w.reshape(4,-1)[:,ids],axis=1),np.sort(sh.reshape(4,-1)[:,ids],axis=1))
                    d={'single':v[0],'score_mean':v[0],'map_mean':v.mean(0),'median':np.median(v,axis=0),'max':v.max(0),'zmean':np.maximum((v-np.array(par['median'])[:,None,None])/np.array(par['iqr'])[:,None,None],0).mean(0),'global_cov':np.einsum('v,vhw->hw',par['global_cov'],v),'global_image_cov':np.einsum('v,vhw->hw',par['global_image_cov'],v),'local_diag':(wd*v).sum(0),'local_cov':(w*v).sum(0),'support_shuffle':(sh*v).sum(0),'view_shuffle':(np.roll(w,1,axis=0)*v).sum(0)}
                    gs=np.array([np.where(keep,d[a],0) for a in ARMS],dtype=np.float32);assert np.isfinite(gs).all()
                    for ai,a in enumerate(ARMS):
                        val=np.mean([score(x,keep) for x in v]) if a=='score_mean' else score(d[a],keep)
                        pixq=float(np.quantile(render(gs[ai],hw),.999)) if r['role']=='cal' else None
                        records.append(dict(**r,seed=seed,arm=a,score=float(val),pixel_cal_q999=pixq,fallback_fraction=float(np.mean(np.array(par['fallback'])[cl[ids]])),mean_centroid_distance=float(dist.min(1)[ids].mean())))
                    allmaps.append(gs);allweights.append(w.astype(np.float32))
                file=out/(r['token']+'.npz');np.savez_compressed(file,maps=np.array(allmaps),weights=np.array(allweights),cluster=cl,keep=keep,original_hw=hw)
                outputs.append(dict(file=file.name,sha256=sha(file)))
            assert time.monotonic()-start<p['resources']['cpu_seconds_cap']
        print('SCORED',c,round(time.monotonic()-start,1),flush=True)
    assert len(records)==224*3*len(ARMS)
    save(out/'parameters.json',params);save(out/'scores.json',records);save(out/'artifacts.json',outputs)
    save(out/'seal.json',dict(status='SCORES_SEALED_BEFORE_GT',gt_decodes=0,parameters_sha256=sha(out/'parameters.json'),scores_sha256=sha(out/'scores.json'),artifacts_sha256=sha(out/'artifacts.json'),elapsed_seconds=time.monotonic()-start,model_forwards=0))

def exact_metrics(maps,gts):
    from scipy.integrate import trapezoid
    from scipy.ndimage import label
    ss=[];ys=[];ms=[];regions=0
    for s,g in zip(maps,gts):
        cc,n=label(g,np.ones((3,3)));areas=np.bincount(cc.ravel());mass=np.zeros(g.shape);mass[g]=1/areas[cc[g]];regions+=n;ss.append(s.ravel());ys.append(g.ravel());ms.append(mass.ravel())
    s=np.concatenate(ss);y=np.concatenate(ys);m=np.concatenate(ms);ix=np.argsort(-s,kind='stable');ends=np.r_[np.flatnonzero(np.diff(s[ix])!=0),len(s)-1];tp=np.cumsum(y[ix])[ends];fp=ends+1-tp
    tpr=np.r_[0,tp/y.sum()];fpr=np.r_[0,fp/(len(y)-y.sum())];pro=np.r_[0,np.cumsum(m[ix])[ends]/regions]
    def area(limit):
        dx=np.diff(fpr);k=(dx>0)&(fpr[:-1]<limit);x0=fpr[:-1][k];x1=np.minimum(fpr[1:][k],limit);y0=pro[:-1][k];y1=y0+np.diff(pro)[k]*(x1-x0)/dx[k];return float(np.sum((x1-x0)*(y0+y1)/2)/limit)
    return dict(pixel_ap=float(np.sum(np.diff(np.r_[0,tp])/y.sum()*tp/(tp+fp))),pixel_auroc=float(trapezoid(tpr,fpr)),aupro_005=area(.05),aupro_030=area(.3))

def hist_ap(pos,neg):
    tp=np.cumsum(pos[...,::-1],axis=-1,dtype=np.float64);fp=np.cumsum(neg[...,::-1],axis=-1,dtype=np.float64)
    return np.sum(pos[...,::-1]/np.maximum(pos.sum(-1,keepdims=True),1)*np.divide(tp,tp+fp,out=np.zeros_like(tp),where=(tp+fp)>0),axis=-1)

def evaluate(p,root,sel,rows,scored,out):
    import cv2,torch
    from scipy.ndimage import label
    from sklearn.metrics import roc_auc_score,average_precision_score
    torch.set_num_threads(2)
    metricpath=Path(__file__).resolve().parents[2]/'research/course/metrics.py';assert sha(metricpath)==p['metric_sha256'];kernel=load_module('pixel_metrics',metricpath)
    # Preserve the frozen kernel on disk; provide its removed NumPy alias in memory.
    if not hasattr(kernel.np,'trapz'):
        from scipy.integrate import trapezoid
        kernel.np.trapz=trapezoid
    H=kernel.PixelHistogram
    check_stage(scored,'score',out,'seal.json','SCORES_SEALED_BEFORE_GT')
    seal=read(scored/'seal.json');assert seal['status']=='SCORES_SEALED_BEFORE_GT';assert sha(scored/'scores.json')==seal['scores_sha256'];assert sha(scored/'parameters.json')==seal['parameters_sha256'];assert sha(scored/'artifacts.json')==seal['artifacts_sha256']
    for a in read(scored/'artifacts.json'):assert sha(scored/a['file'])==a['sha256']
    sr=read(scored/'scores.json');lookup={(r['image'],r['seed'],r['arm']):r for r in sr};sample={s['image']:s for s in sel['samples']};prep={x['source_path']:x for x in read(root/'research/outputs/p1_cpu_prep/prepared_files.json')['files']}
    start=time.monotonic();metrics=[];numeric=[];decisions=[];bootstrap={};components=[]
    for c in p['classes']:
        rr=[r for r in rows if r['class_name']==c and r['role']=='query'];y=np.array([sample[r['image']]['label']=='anomaly' for r in rr]);gts=[];labs=[];small=[];hw=[]
        for r in rr:
            with np.load(scored/(r['token']+'.npz')) as z:shape=tuple(z['original_hw'])
            mp=sample[r['image']]['mask']
            if mp:
                assert sha(root/'data/visa_p1/raw'/mp)==prep[mp]['sha256'];g=cv2.imread(str(root/'data/visa_p1/raw'/mp),0)>0
            else:g=np.zeros(shape,bool)
            assert g.shape==shape;cc,n=label(g,np.ones((3,3)));areas=np.bincount(cc.ravel());sm=[k for k in range(1,n+1) if areas[k]*(448/min(shape))**2<=196];gts.append(g);labs.append(cc);small.append(sm);hw.append(shape)
        bs=rng('bootstrap|'+c);counts=np.zeros((2000,24),dtype=np.int32)
        for b in range(2000):counts[b]=np.bincount(np.r_[bs.choice(12,12),12+bs.choice(12,12)],minlength=24)
        bootstrap[c]={}
        for si,seed in enumerate(p['seeds']):
            for ai,arm in enumerate(ARMS):
                maps=[]
                for r,shape in zip(rr,hw):
                    with np.load(scored/(r['token']+'.npz')) as z:maps.append(render(z['maps'][si,ai],shape))
                lo=min(float(x.min()) for x in maps);hi=max(float(x.max()) for x in maps);h1=H(lo,hi,65536);h2=H(lo,hi,131072);sub=H(lo,hi,131072);hp=[];hn=[]
                subset=[0,1,12,13]
                for i,(m,g) in enumerate(zip(maps,gts)):
                    h1.add(m,g);h2.add(m,g)
                    if i in subset:sub.add(m,g)
                    idx=np.clip(((m.astype(float)-lo)*(8191/(hi-lo) if hi>lo else 0)).astype(int),0,8191);hp.append(np.bincount(idx[g],minlength=8192));hn.append(np.bincount(idx[~g],minlength=8192))
                a1=h1.result();a2=h2.result();ex=exact_metrics([maps[i] for i in subset],[gts[i] for i in subset]);er=max(abs(sub.result()[k]-ex[k]) for k in PIXEL);bd=max(abs(a1[k]-a2[k]) for k in PIXEL);full=False
                if max(er,bd)>.001:a2.update(exact_metrics(maps,gts));full=True
                hp=np.array(hp);hn=np.array(hn);bp=float(hist_ap(hp.sum(0),hn.sum(0)));approxerr=abs(bp-a2['pixel_ap'])
                # Fixed bootstrap approximation; numerical failure does not mutate bins.
                assert approxerr<=.001,('BOOTSTRAP_BIN_ERROR',c,seed,arm,approxerr)
                boot=np.empty(2000)
                for j in range(0,2000,100):boot[j:j+100]=hist_ap(counts[j:j+100]@hp,counts[j:j+100]@hn)
                bootstrap[c][seed,arm]=boot
                np.savez_compressed(out/f'hist_{c}_{seed}_{arm}.npz',positive=hp,negative=hn,lo=lo,hi=hi)
                cal=[r for r in sr if r['class_name']==c and r['seed']==seed and r['arm']==arm and r['role']=='cal'];tau=max(r['score'] for r in cal);pt=max(r['pixel_cal_q999'] for r in cal);s=np.array([lookup[r['image'],seed,arm]['score'] for r in rr]);pred=s>tau
                hit=joint=ns=0
                for i,r in enumerate(rr):
                    nh=sum(np.mean(maps[i][labs[i]==k]>pt)>=.1 for k in small[i]);ns+=len(small[i]);hit+=nh;joint+=nh*int(pred[i])
                    decisions.append(dict(class_name=c,seed=seed,arm=arm,image=r['image'],label=int(y[i]),score=float(s[i]),threshold=tau,decision=bool(pred[i]),small_components=len(small[i]),small_hits=int(nh),small_joint_hits=int(nh*pred[i])))
                metrics.append(dict(class_name=c,seed=seed,arm=arm,image_auroc=float(roc_auc_score(y,s)),image_ap=float(average_precision_score(y,s)),fpr=float(pred[~y].mean()),recall=float(pred[y].mean()),fp=int(pred[~y].sum()),fn=int((~pred[y]).sum()),pixel_threshold=pt,small_components=ns,small_hits=int(hit),small_joint_hits=int(joint),small_joint_rate=joint/ns if ns else None,**{k:a2[k] for k in PIXEL}))
                numeric.append(dict(class_name=c,seed=seed,arm=arm,histogram_delta=bd,exact_subset_delta=er,full_exact=full,bootstrap_ap_delta=approxerr,pixel_ap_histogram_delta=abs(a1['pixel_ap']-a2['pixel_ap']),pixel_ap_exact_subset_delta=abs(sub.result()['pixel_ap']-ex['pixel_ap'])))
                print('EVAL',c,seed,arm,'sec',round(time.monotonic()-start),flush=True);assert time.monotonic()-start<p['resources']['cpu_seconds_cap']
    keys=PIXEL+['image_auroc','image_ap','fpr','recall'];macro={a:{k:float(np.mean([r[k] for r in metrics if r['arm']==a])) for k in keys} for a in ARMS}
    for a in ARMS:
        mm=[r for r in metrics if r['arm']==a];total=sum(r['small_components'] for r in mm)
        macro[a]['small_joint_rate']=sum(r['small_joint_hits'] for r in mm)/total if total else None
    bootmacro={a:np.mean([bootstrap[c][s,a] for c in p['classes'] for s in p['seeds']],axis=0) for a in ARMS};contrasts={}
    for a in ARMS:
        if a=='local_cov':continue
        delta=bootmacro['local_cov']-bootmacro[a];ci=np.quantile(delta,[.025,.975]);sim=np.quantile(delta,[.05/(2*len(SIMPLE)),1-.05/(2*len(SIMPLE))]) if a in SIMPLE else None
        contrasts[a]=dict(delta=macro['local_cov']['pixel_ap']-macro[a]['pixel_ap'],ci95=ci.tolist(),simultaneous_ci95=None if sim is None else sim.tolist(),seed_deltas=[float(np.mean([r['pixel_ap'] for r in metrics if r['arm']=='local_cov' and r['seed']==s])-np.mean([r['pixel_ap'] for r in metrics if r['arm']==a and r['seed']==s])) for s in p['seeds']])
    numerical_band={a:float(np.mean([max(r['pixel_ap_histogram_delta'],r['pixel_ap_exact_subset_delta'])+r['bootstrap_ap_delta'] for r in numeric if r['arm']==a])) for a in ARMS}
    for a in contrasts:contrasts[a]['empirical_numerical_band']=numerical_band['local_cov']+numerical_band[a]
    classify=lambda ci,band:'SUPPORTED_CONDITIONAL_DEVELOPMENT' if ci[0]>band else ('NO_POSITIVE_EFFECT_SUPPORTED' if ci[1]<-band else ('NUMERICALLY_UNCERTAIN' if ci[0]>0 or ci[1]<0 else 'UNCERTAIN'))
    decision=dict(primary_gain=classify(contrasts['map_mean']['ci95'],contrasts['map_mean']['empirical_numerical_band']),mechanism_global=classify(contrasts['global_cov']['ci95'],contrasts['global_cov']['empirical_numerical_band']),mechanism_shuffle=classify(contrasts['support_shuffle']['ci95'],contrasts['support_shuffle']['empirical_numerical_band']),strong_control_gain={a:classify(contrasts[a]['simultaneous_ci95'],contrasts[a]['empirical_numerical_band']) for a in SIMPLE},baseline_replacement='NOT_ESTABLISHED_EXPOSED_FOUR_CLASS_PILOT',fixed_version_stop=contrasts['map_mean']['delta'] < -contrasts['map_mean']['empirical_numerical_band'] and (contrasts['global_cov']['delta'] < -contrasts['global_cov']['empirical_numerical_band'] or contrasts['support_shuffle']['delta'] < -contrasts['support_shuffle']['empirical_numerical_band']))
    best=max(SIMPLE,key=lambda a:macro[a]['pixel_ap'])
    decision['priority_flag']=contrasts[best]['delta']>=.01 and sum(d>0 for d in contrasts[best]['seed_deltas'])>=2
    decision['strongest_simple_pixel_ap_arm']=best
    tradeoffs={}
    for a in SIMPLE:
        d={k:macro['local_cov'][k]-macro[a][k] for k in ['aupro_005','recall','fpr']}
        d['small_joint_rate']=None if macro[a]['small_joint_rate'] is None else macro['local_cov']['small_joint_rate']-macro[a]['small_joint_rate']
        d['practical_protection']=d['aupro_005']>=-.005 and d['recall']>=-1/48 and d['fpr']<=1/48 and (d['small_joint_rate'] is None or d['small_joint_rate']>=-.02)
        tradeoffs[a]=d
    decision['replacement_candidate_screen']=all(contrasts[a]['delta']>0 and tradeoffs[a]['practical_protection'] for a in SIMPLE)
    decision['tradeoffs']=tradeoffs
    save(out/'metrics.json',metrics);save(out/'numeric.json',numeric);save(out/'decisions.json',decisions);save(out/'summary.json',dict(macro=macro,contrasts=contrasts,decision=decision,elapsed_seconds=time.monotonic()-start,forwards=0,pixel_resolution='ORIGINAL_IMAGE_HW',bootstrap='conditional paired source-image bootstrap, fixed fit/cal;8192bins approximation;2000draws;not independent confirmation'))
    save(out/'receipt.json',dict(status='EVALUATED',score_seal_sha256=sha(scored/'seal.json'),artifacts={f.name:sha(f) for f in out.iterdir() if f.is_file()},gt_images_decoded=48,model_forwards=0))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['preflight','rebuild','score','evaluate']);ap.add_argument('--protocol',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--cache',type=Path);ap.add_argument('--scored',type=Path);args=ap.parse_args()
    p,root,sel,rows=setup(args.protocol);args.output.mkdir(parents=True,exist_ok=False)
    save(args.output/'execution.json',dict(stage=args.stage,protocol_sha256=sha(args.protocol),script_sha256=sha(__file__),started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    try:
        if args.stage=='preflight':preflight(p,root,sel,rows,args.output)
        elif args.stage=='rebuild':rebuild(p,root,sel,rows,args.output)
        elif args.stage=='score':fit_score(p,root,sel,rows,args.cache,args.output)
        else:evaluate(p,root,sel,rows,args.scored,args.output)
    except Exception as e:
        if not (args.output/'failure.json').exists():save(args.output/'failure.json',dict(status='ENGINEERING_FAILURE_NOT_METHOD_RESULT',error=f'{type(e).__name__}: {e}'))
        raise
if __name__=='__main__':main()
