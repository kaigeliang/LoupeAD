#!/usr/bin/env python3
"""Logical-group exploratory M2AD illumination pilot; never physical confirmation."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
os.environ['XFORMERS_DISABLED']='1'
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from pnq_visa_proxy import basis,projected,top,sha,read,save
ARMS=['baseline','reference_pca','unpaired_cov','paired_cov','shuffled_cov']

def paired_covariance(x):
    x=np.asarray(x,np.float64);g,l,p,d=x.shape;assert l>=2
    centered=x-x.mean(axis=1,keepdims=True)
    return sum(c.reshape(l*p,d).T@c.reshape(l*p,d)*(2/((l-1)*p)) for c in centered)/g

def covariance_basis(c,rank):
    w,v=np.linalg.eigh(c);order=np.argsort(w)[::-1]
    assert np.isfinite(w).all() and w[order[rank-1]]>1e-12
    return v[:,order[:rank]],w[order]

def shuffled_groups(x,offsets):
    g,l=x.shape[:2];assert g==l==len(offsets) and sorted(offsets)==list(range(g))
    return np.stack([np.stack([x[(i+offsets[j])%g,j] for j in range(l)]) for i in range(g)])

def validate_cohort(c):
    assert c['status']=='FROZEN_QUALIFIED_LOGICAL_COHORT'
    roles=c['roles'];assert {k:len(v) for k,v in roles.items()}=={'reference':4,'fit':10,'cal':8,'query':16}
    flattened=sum(roles.values(),[]);assert len(flattened)==len(set(flattened))
    rows=c['references']+c['samples'];assert len(rows)==344
    assert len({r['image'] for r in rows})==len(rows)
    lights={f'{i:02d}' for i in range(1,11)}
    for role,groups in roles.items():
        rr=[r for r in rows if r['role']==role]
        assert {r['group'] for r in rr}==set(groups)
        for g in groups:
            stack=[r for r in rr if r['group']==g]
            assert {r['light'] for r in stack}==({'01'} if role=='reference' else lights)
            assert len(stack)==(1 if role=='reference' else 10)
            for r in stack:
                assert r['id']==r['image']==g+'/A000_I'+r['light']+'.png' and r['view']=='000'
                assert r['official_split']==('test' if role=='query' else 'train')
                assert r['label']==int('/NG/' in g) and (role=='query' or r['label']==0)
                assert len(r['image_sha256'])==64
                assert not r['label'] or (r['mask'] and len(r['mask_sha256'])==64)
    assert sum('/NG/' in g for g in roles['query'])==8

def infer(pp,cohort_path,run):
    import cv2,faiss,torch
    from evaluate_bnm import render_map
    p=read(pp);cohort=read(cohort_path);assert p['status']=='FROZEN';validate_cohort(cohort);assert sha(__file__)==p['runner_sha256'] and sha(cohort_path)==p['cohort_sha256']
    assert sha(Path(__file__).with_name('pnq_visa_proxy.py'))==p['math_helper_sha256']
    assert sha(Path(__file__).with_name('evaluate_bnm.py'))==p['evaluation_helper_sha256']
    assert sha(p['asset_protocol'])==p['asset_protocol_sha256'];assetp=read(p['asset_protocol']);asset=Path(assetp['asset_root'])
    for rel,h in assetp['asset_sha256'].items():assert sha(asset/rel)==h,rel
    sys.path.insert(0,str(asset/'scripts/p1'));from run_rotref_minimal import load_frozen_model
    torch.set_num_threads(2);faiss.omp_set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=load_frozen_model('cuda:0',dict(smaller_edge=448))
    from src.utils import augment_image
    run.mkdir();(run/'features').mkdir();(run/'predictions').mkdir()
    (run/'protocol.json').write_bytes(Path(pp).read_bytes());(run/'cohort.json').write_bytes(Path(cohort_path).read_bytes())
    root=Path(p['data_root']);start=time.monotonic();count=0;features=[];records=[];parity=[];torch.cuda.reset_peak_memory_stats()
    def guard():
        assert time.monotonic()-start<p['seconds_cap'],'TIME_CAP';assert torch.cuda.max_memory_allocated()<p['gpu_bytes_cap'],'MEMORY_CAP'
    def reserve(reason):
        nonlocal count
        guard();assert count<p['forward_cap'];count+=1
        with (run/'forward_ledger.jsonl').open('a') as f:f.write(json.dumps({'n':count,'reason':reason})+'\n')
    def rgb(row):
        assert sha(root/row['image'])==row['image_sha256'];im=cv2.cvtColor(cv2.imread(str(root/row['image'])),cv2.COLOR_BGR2RGB);assert im.shape==(1024,1024,3);return im
    def extract(image,key,check=False):
        tensor,grid=model.prepare_image(image);reserve(key)
        with torch.inference_mode():raw=model.model.get_intermediate_layers(tensor.unsqueeze(0).cuda(),n=[11],norm=True)[0][0].cpu().numpy()
        if check:
            reserve('api_parity|'+key);legacy=model.extract_features(tensor);e=float(np.max(np.abs(raw-legacy)));assert e<2e-5;parity.append(e)
        unit=raw.copy();faiss.normalize_L2(unit);assert unit.shape==(1024,384) and tuple(grid)==(32,32)
        filename=hashlib.sha256(key.encode()).hexdigest()[:24]+'.npz';np.savez(run/'features'/filename,deep=unit)
        features.append({'reason':key,'file':filename,'sha256':sha(run/'features'/filename)})
        return unit,raw,grid,filename
    banks=[];clean=[]
    for r in cohort['references']:
        im=rgb(r)
        for i,image in enumerate(augment_image(im)):
            unit,_,_,_=extract(image,'reference|'+r['image']+'|'+str(i),check=i==0);banks.append(unit)
            if i==0:clean.append(unit)
    bank=np.concatenate(banks);np.savez(run/'bank.npz',deep=bank);index=faiss.IndexFlatL2(384);index.add(bank)
    fit={}
    for r in cohort['samples']:
        if r['role']=='fit':
            unit,_,_,_=extract(rgb(r),r['image']);fit[r['group'],r['light']]=unit
    x=np.stack([np.stack([fit[g,l] for l in p['lights']]) for g in cohort['roles']['fit']]);assert x.shape==(10,10,1024,384)
    covs={'paired_cov':paired_covariance(x),'shuffled_cov':paired_covariance(shuffled_groups(x,p['shuffle_offsets']))}
    bases={};eigen={}
    for arm,values in [('reference_pca',np.concatenate(clean)),('unpaired_cov',x.reshape(-1,384))]:bases[arm],eigen[arm]=basis(values,p['rank'],True)
    for arm,c in covs.items():bases[arm],eigen[arm]=covariance_basis(c,p['rank'])
    np.savez(run/'bases.npz',**bases,**{a+'_eigenvalues':v for a,v in eigen.items()},**{a+'_covariance':v for a,v in covs.items()},fit=x,reference=np.stack(clean))
    del fit,x,banks
    for row in cohort['samples']:
        if row['role']=='fit':continue
        image=rgb(row);q,raw,grid,featurefile=extract(image,row['image']);np.random.seed(0);keep=np.asarray(model.compute_background_mask(raw,grid,threshold=10,masking_type=True),bool);assert keep.any()
        distance,indices=index.search(q[keep].copy(),1);d=q[keep].astype(np.float64)-bank[indices[:,0]].astype(np.float64);assert np.max(np.abs((d*d).sum(1)/2-distance[:,0]/2))<2e-6
        grids=[];observability=[];v=np.zeros(len(q));v[keep]=distance[:,0]/2;grids.append(v.reshape(grid))
        for arm in ARMS[1:]:
            values,o=projected(d,bases[arm]);full=np.zeros(len(q));full[keep]=values;grids.append(full.reshape(grid));full=np.full(len(q),np.nan);full[keep]=o;observability.append(full.reshape(grid))
        scores=[top(g) for g in grids];native_max=[float(render_map(g,image.shape[:2]).max()) for g in grids] if row['role']=='cal' else None
        file=hashlib.sha256(row['image'].encode()).hexdigest()[:24]+'.npz';np.savez_compressed(run/'predictions'/file,grid_scores=np.stack(grids),image_scores=scores,observability=np.stack(observability),keep=keep,grid_hw=grid,native_hw=image.shape[:2],nn_indices=indices[:,0])
        records.append({**row,'file':file,'sha256':sha(run/'predictions'/file),'feature_file':featurefile,'native_max':native_max})
        if len(records)%40==0:print(json.dumps({'predictions':len(records),'forwards':count,'seconds':time.monotonic()-start}),flush=True)
    cal=[r for r in records if r['role']=='cal'];im=[];px=[]
    for group in cohort['roles']['cal']:
        rows=[r for r in cal if r['group']==group];assert len(rows)==10
        im.append(np.max([np.load(run/'predictions'/r['file'])['image_scores'] for r in rows],axis=0));px.append(np.max([r['native_max'] for r in rows],axis=0))
    thresholds={'image':np.quantile(im,.95,axis=0,method='linear').tolist(),'pixel':np.quantile(px,.95,axis=0,method='linear').tolist(),'rule':'8 calibration logical-group ten-light maxima, empirical q95, no 5% FPR guarantee'}
    guard();assert count==376 and len(features)==372 and len(records)==240
    save(run/'thresholds.json',thresholds);save(run/'predictions/manifest.json',records);save(run/'feature_manifest.json',features)
    save(run/'execution.json',{'forwards':count,'seconds':time.monotonic()-start,'peak_gpu_bytes':torch.cuda.max_memory_allocated(),'api_parity_max':max(parity),'gt_masks_decoded':0,'training_updates':0,'shared':True,'numpy_version':np.__version__,'torch_version':torch.__version__,'opencv_version':cv2.__version__,'faiss_version':faiss.__version__})
    files=list((run/'predictions').glob('*'))+list((run/'features').glob('*'))+[run/n for n in ('bank.npz','bases.npz','protocol.json','cohort.json','thresholds.json','execution.json','feature_manifest.json')]
    save(run/'prediction_seal.json',{'files':{str(f.relative_to(run)):sha(f) for f in files},'gt_masks_decoded':0,'runner_sha256':sha(__file__)})

def evaluate(pp,run):
    import cv2
    from scipy.ndimage import label
    from evaluate_bnm import render_map,load_mask,score_histogram,histogram_metrics,exact_metrics
    p=read(pp);assert p['status']=='FROZEN';assert sha(Path(__file__).with_name('pnq_visa_proxy.py'))==p['math_helper_sha256'];assert sha(__file__)==p['runner_sha256'] and sha(pp)==sha(run/'protocol.json');assert sha(Path(__file__).with_name('evaluate_bnm.py'))==p['evaluation_helper_sha256']
    seal=read(run/'prediction_seal.json');assert seal['gt_masks_decoded']==0
    for f,h in seal['files'].items():assert sha(run/f)==h,f
    rows=[r for r in read(run/'predictions/manifest.json') if r['role']=='query'];assert len(rows)==160
    thresholds=read(run/'thresholds.json');root=Path(p['data_root']);out=run/'evaluation';out.mkdir();per=[];components=[];hist=np.zeros((5,2,131072),np.int64);pro=np.zeros((5,131072));nregions=0
    for row in rows:
        z=np.load(run/'predictions'/row['file']);hw=z['native_hw']
        if row['mask']:assert sha(root/row['mask'])==row['mask_sha256']
        mask=load_mask(row,root,hw);cc,n=label(mask,structure=np.ones((3,3)));nregions+=n
        gtgrid=cv2.resize(mask.astype(np.uint8),(448,448),interpolation=cv2.INTER_NEAREST).reshape(32,14,32,14).max(axis=(1,3))>0;keep=z['keep'].reshape(32,32)
        for a,arm in enumerate(ARMS):
            native=render_map(z['grid_scores'][a],hw);hp,hn=score_histogram(native,mask,131072);hist[a,0]+=hp;hist[a,1]+=hn;score=float(z['image_scores'][a]);alarm=score>thresholds['image'][a]
            r={'id':row['id'],'group':row['group'],'light':row['light'],'label':row['label'],'arm':arm,'score':score,'alarm':alarm}
            if a:
                o=z['observability'][a-1];valid=gtgrid&keep&np.isfinite(o);r['gt_energy_retention']=float(np.sqrt(o[valid]).mean()) if valid.any() else None
            per.append(r)
            for i in range(1,n+1):
                select=cc==i;values=native[select];idx=np.minimum((values*65536).astype(np.int64),131071);pro[a]+=np.bincount(idx,minlength=131072)/len(values);coverage=float((values>thresholds['pixel'][a]).mean())
                components.append({'group':row['group'],'light':row['light'],'component':i,'arm':arm,'pixels':len(values),'small':len(values)<=int(np.prod(hw)*.001),'coverage':coverage,'hit':coverage>=.1,'joint_hit':alarm and coverage>=.1})
    groups=[];metrics=[]
    for arm in ARMS:
        local=[r for r in per if r['arm']==arm]
        for group in sorted({r['group'] for r in local}):
            rr=[r for r in local if r['group']==group];assert len(rr)==10
            groups.append({'group':group,'arm':arm,'label':rr[0]['label'],'score':max(r['score'] for r in rr),'any_alarm':any(r['alarm'] for r in rr),'any_miss':any(not r['alarm'] for r in rr),'zero_alarm':not any(r['alarm'] for r in rr),'frame_fp':sum(r['alarm'] and not r['label'] for r in rr),'frame_fn':sum(not r['alarm'] and r['label'] for r in rr)})
        a=ARMS.index(arm);y=np.array([r['label'] for r in local]);scores=np.array([r['score'] for r in local]);alarms=scores>thresholds['image'][a];gg=[r for r in groups if r['arm']==arm]
        fpr=np.r_[0,np.cumsum(hist[a,1,::-1])/hist[a,1].sum()];curve=np.r_[0,np.cumsum(pro[a,::-1])/nregions];j=np.searchsorted(fpr,.3);xp=np.r_[fpr[:j],.3];yp=np.r_[curve[:j],np.interp(.3,fpr,curve)];trap=getattr(np,'trapezoid',None) or np.trapz
        unique={}
        for c in [r for r in components if r['arm']==arm]:unique.setdefault((c['group'],c['component']),[]).append(c)
        metrics.append({'arm':arm,'fp':int(np.sum(alarms&(y==0))),'fn':int(np.sum(~alarms&(y==1))),'normal_any_alarm_groups':sum(r['any_alarm'] for r in gg if r['label']==0),'anomaly_zero_alarm_groups':sum(r['zero_alarm'] for r in gg if r['label']==1),'anomaly_any_miss_groups':sum(r['any_miss'] for r in gg if r['label']==1),'image':exact_metrics(y,scores),'group':exact_metrics([r['label'] for r in gg],[r['score'] for r in gg]),'pixel':histogram_metrics(hist[a,0],hist[a,1]),'pixel_coarse':histogram_metrics(hist[a,0].reshape(-1,2).sum(1),hist[a,1].reshape(-1,2).sum(1)),'aupro_030':float(trap(yp,xp)/.3),'unique_logical_components':len(unique),'component_any_light_hits':sum(any(c['hit'] for c in v) for v in unique.values()),'component_all_light_hits':sum(all(c['hit'] for c in v) for v in unique.values()),'component_joint_any_light_hits':sum(any(c['joint_hit'] for c in v) for v in unique.values()),'small_unique_components':sum(v[0]['small'] for v in unique.values()),'small_any_light_hits':sum(v[0]['small'] and any(c['hit'] for c in v) for v in unique.values())})
    # Logical-group stratified bootstrap retains all ten correlated lighting states.
    rng=np.random.default_rng(p['bootstrap_seed']);look={(r['group'],r['arm']):r for r in groups};draws=np.zeros((2000,5,5))
    for lab in (0,1):
        ids=sorted(r['group'] for r in groups if r['arm']=='baseline' and r['label']==lab);sample=rng.integers(0,len(ids),(2000,len(ids)))
        for a,arm in enumerate(ARMS):
            values=np.array([[look[g,arm]['frame_fp'],look[g,arm]['frame_fn'],int(look[g,arm]['any_alarm']) if lab==0 else 0,int(look[g,arm]['any_miss']) if lab==1 else 0,int(look[g,arm]['zero_alarm']) if lab==1 else 0] for g in ids]);draws[:,a]+=values[sample].sum(1)
    intervals=[]
    for control in ('baseline','unpaired_cov','shuffled_cov'):
        delta=draws[:,3]-draws[:,ARMS.index(control)];intervals.append({'paired_minus':control,'fields':['frame_FP','frame_FN','normal_any_alarm_groups','anomaly_any_miss_groups','anomaly_zero_alarm_groups'],'conditional_logical_group_95':np.quantile(delta,[.025,.975],axis=0).tolist()})
    by={r['arm']:r for r in metrics};base,candidate=by['baseline'],by['paired_cov'];fail=[]
    for k in ('fp','fn','normal_any_alarm_groups','anomaly_any_miss_groups','anomaly_zero_alarm_groups'):
        if candidate[k]>base[k]:fail.append('increased '+k)
    for k in ('component_any_light_hits','component_all_light_hits','component_joint_any_light_hits'):
        if candidate[k]<base[k]:fail.append('reduced '+k)
    if candidate['pixel']['ap']<base['pixel']['ap']-.01:fail.append('Pixel AP loss >1pp')
    if candidate['aupro_030']<base['aupro_030']-.01:fail.append('AUPRO loss >1pp')
    for control in ('unpaired_cov','shuffled_cov'):
        if candidate['fp']+candidate['fn']>=by[control]['fp']+by[control]['fn']:fail.append('no fewer frame errors than '+control)
    if candidate['fp']>=base['fp']:fail.append('no baseline FP reduction')
    save(out/'metrics.json',metrics);save(out/'per_image.json',per);save(out/'groups.json',groups);save(out/'components.json',components);save(out/'bootstrap.json',intervals)
    save(out/'decision.json',{'status':'NO_GO_FIXED_RECIPE' if fail else 'LOGICAL_DEVELOPMENT_SIGNAL_ONLY','failed_gates':fail,'physical_independence':'UNVERIFIED_NOT_CONFIRMATION','visibility':'Shared view masks; no independent per-light visibility labels; detectable unused','pixel_statistics':'131072 fixed bins; AUPRO .30;8-connected components;>=10% coverage; small<=0.1%native area','component_units':'8 annotated logical groups shared across ten lights; any/all/joint counted once per logical group-component'})
    print(json.dumps({'metrics':metrics,'failed_gates':fail}),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('stage',choices=['infer','evaluate']);a.add_argument('--protocol',type=Path,required=True);a.add_argument('--cohort',type=Path);a.add_argument('--run',type=Path,required=True);v=a.parse_args()
    infer(v.protocol,v.cohort,v.run) if v.stage=='infer' else evaluate(v.protocol,v.run)
