#!/usr/bin/env python3
"""Strict-K synthetic nuisance projection: sealed prediction then GT evaluation."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='2'
os.environ['XFORMERS_DISABLED']='1'
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np

ARMS=['official','clean_pca','augmented_pca','synthetic_pnq']
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(p,d):
    with Path(p).open('x') as f:json.dump(d,f,indent=2,allow_nan=False)
def basis(x,rank,center):
    x=np.asarray(x,np.float64)
    if center:x=x-x.mean(0)
    w,v=np.linalg.eigh(x.T@x/len(x));order=np.argsort(w)[::-1]
    assert w[order[rank-1]]>1e-12 and np.isfinite(w).all()
    return v[:,order[:rank]],w[order]
def projected(d,u):
    d=np.asarray(d,np.float64);r=d-(d@u)@u.T
    energy=np.sum(d*d,axis=1);remaining=np.sum(r*r,axis=1)
    assert np.all(remaining<=energy+1e-10)
    return remaining*.5,np.divide(remaining,energy,out=np.full_like(energy,np.nan),where=energy>1e-12)
def top(g):
    v=np.asarray(g).ravel();return float(np.sort(v)[-max(1,int(len(v)*.01)):].mean())
def infer(pp,run):
    import cv2,faiss,torch
    p=read(pp);assert p['status']=='FROZEN' and sha(__file__)==p['runner_sha256']
    assert sha(Path(__file__).with_name('evaluate_bnm.py'))==p['evaluator_helper_sha256']
    source=Path(p['source_run']);parent=read(source/'protocol.json')
    for f,h in p['parent_hashes'].items():assert sha(source/f)==h,f
    cohort=read(source/'cohort.json');manifest=[r for r in read(source/'predictions/manifest.json') if r['seed']==0]
    assert len(manifest)==168
    for r in manifest:assert sha(source/'predictions'/r['file'])==r['sha256']
    asset=Path(parent['asset_root'])
    for rel,h in parent['asset_sha256'].items():assert sha(asset/rel)==h,rel
    sys.path.insert(0,str(asset/'scripts/p1'))
    from run_rotref_minimal import load_frozen_model
    from evaluate_bnm import render_map
    torch.set_num_threads(2);faiss.omp_set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=load_frozen_model('cuda:0',dict(smaller_edge=448))
    run.mkdir();(run/'predictions').mkdir();(run/'bases').mkdir()
    (run/'protocol.json').write_bytes(Path(pp).read_bytes())
    started=time.monotonic();count=0;records=[];parity=[];thresholds={}
    torch.cuda.reset_peak_memory_stats()
    def guard():
        assert time.monotonic()-started<p['seconds_cap']
        assert torch.cuda.max_memory_allocated()<p['gpu_bytes_cap']
    def extract(rgb,reason):
        nonlocal count
        guard();assert count<p['forward_cap'];count+=1
        with (run/'forward_ledger.jsonl').open('a') as f:f.write(json.dumps({'n':count,'reason':reason})+'\n')
        tensor,grid=model.prepare_image(rgb)
        with torch.inference_mode():x=model.model.get_intermediate_layers(tensor.unsqueeze(0).cuda(),n=[11],norm=True)[0][0].cpu().numpy()
        faiss.normalize_L2(x);return x
    fm={r['reason']:r for r in read(source/'feature_manifest.json')}
    bm=[r for r in read(source/'bank_manifest.json') if r['seed']==0]
    root=Path(parent['data_root'])
    for cls in p['classes']:
        clean=[];aug=[];delta=[]
        for name in cohort['references'][cls]['0']:
            assert sha(root/name)==cohort['identities'][name]['sha256']
            rec=fm['reference|'+name+'|0'];assert sha(source/rec['file'])==rec['sha256']
            base=np.load(source/rec['file'])['deep'].copy();clean.append(base)
            rgb=cv2.cvtColor(cv2.imread(str(root/name)),cv2.COLOR_BGR2RGB)
            check=extract(rgb,'parity|'+name)
            err=float(np.max(np.abs(check-base)));assert err<2e-5;parity.append(err)
            for kind,value in p['synthetic_transforms']:
                z=rgb.astype(np.float64)/255
                z=z**value if kind=='gamma' else z*value
                edited=np.rint(np.clip(z,0,1)*255).astype(np.uint8)
                feat=extract(edited,kind+'|'+str(value)+'|'+name)
                assert feat.shape==base.shape
                aug.append(feat);delta.append(feat-base)
        clean=np.concatenate(clean);aug=np.concatenate([clean]+aug);delta=np.concatenate(delta)
        bases={};eig={}
        for arm,x,center in [('clean_pca',clean,True),('augmented_pca',aug,True),('synthetic_pnq',delta,False)]:
            bases[arm],eig[arm]=basis(x,p['rank'],center)
        np.savez(run/'bases'/f'{cls}.npz',**bases,**{k+'_eigenvalues':v for k,v in eig.items()},delta=delta,clean=clean,augmented=aug)
        bankrow=next(r for r in bm if r['class_name']==cls)
        assert sha(source/bankrow['file'])==bankrow['sha256']
        bank=np.load(source/bankrow['file'])['deep'];index=faiss.IndexFlatL2(384);index.add(bank)
        for row in [r for r in manifest if r['class_name']==cls]:
            guard();fr=next(r for r in fm.values() if r['file']==row['feature_file']);assert sha(source/fr['file'])==fr['sha256']
            q=np.load(source/fr['file'])['deep'];old=np.load(source/'predictions'/row['file']);keep=old['keep'];grid=old['grid_hw']
            distances,indices=index.search(q[keep].copy(),1);d=q[keep].astype(np.float64)-bank[indices[:,0]].astype(np.float64)
            raw=(d*d).sum(1)*.5
            assert np.max(np.abs(raw-old['grid_scores'][0].ravel()[keep]))<2e-6
            grids=[old['grid_scores'][0].copy()];obs=[]
            for arm in ARMS[1:]:
                values,o=projected(d,bases[arm]);full=np.zeros(len(q));full[keep]=values;grids.append(full.reshape(grid));obs.append(o)
            scores=[top(g) for g in grids]
            obs=np.stack(obs);obs_filled=np.zeros((3,len(q)));obs_filled[:,keep]=np.nan_to_num(obs,nan=1.0)
            file=row['file'];path=run/'predictions'/file
            np.savez_compressed(path,grid_scores=np.stack(grids),image_scores=scores,observability=obs_filled.reshape((3,*grid)),valid_residual=(np.sum(d*d,axis=1)>1e-12),keep=keep,grid_hw=grid,native_hw=old['native_hw'])
            rec={k:v for k,v in row.items() if k not in {'sha256','feature_file'}};rec.update(sha256=sha(path),near_zero_residual=int(np.sum((d*d).sum(1)<=1e-12)));records.append(rec)
        local=[r for r in records if r['class_name']==cls and r['role']=='cal']
        cal=np.stack([np.load(run/'predictions'/r['file'])['image_scores'] for r in local])
        thresholds[cls]={'image':np.quantile(cal,.95,axis=0,method='linear').tolist(),
            'pixel':np.quantile([[render_map(g,np.load(run/'predictions'/r['file'])['native_hw']).max() for g in np.load(run/'predictions'/r['file'])['grid_scores']] for r in local],.95,axis=0,method='linear').tolist()}
        print(json.dumps({'class':cls,'forwards':count,'records':len(records),'seconds':time.monotonic()-started}),flush=True)
    save(run/'predictions/manifest.json',records);save(run/'thresholds.json',thresholds)
    save(run/'execution.json',{'forwards':count,'seconds':time.monotonic()-started,'peak_gpu_bytes':torch.cuda.max_memory_allocated(),'parity_max':max(parity),'training':0,'gt_masks_decoded':0,'shared':True})
    files=list((run/'predictions').glob('*'))+list((run/'bases').glob('*'))+[run/'thresholds.json',run/'protocol.json',run/'execution.json']
    save(run/'prediction_seal.json',{'files':{str(f.relative_to(run)):sha(f) for f in files},'gt_masks_decoded':0,'runner_sha256':sha(__file__)})

def evaluate(pp,run):
    import cv2
    from scipy.ndimage import label
    from evaluate_bnm import render_map,score_histogram,histogram_metrics,exact_metrics,load_mask
    p=read(pp);assert sha(__file__)==p['runner_sha256'];assert sha(pp)==sha(run/'protocol.json')
    assert sha(Path(__file__).with_name('evaluate_bnm.py'))==p['evaluator_helper_sha256']
    for f,h in p['parent_hashes'].items():assert sha(Path(p['source_run'])/f)==h,f
    seal=read(run/'prediction_seal.json')
    for f,h in seal['files'].items():assert sha(run/f)==h,f
    assert seal['gt_masks_decoded']==0
    rows=read(run/'predictions/manifest.json');th=read(run/'thresholds.json');parent=read(Path(p['source_run'])/'protocol.json')
    out=run/'evaluation';out.mkdir();per=[];metrics=[];components=[]
    for cls in p['classes']:
        hist=np.zeros((4,2,131072),np.int64);pro=np.zeros((4,131072));regions=0
        cal=[r for r in rows if r['class_name']==cls and r['role']=='cal']
        pixel_threshold=th[cls]['pixel']
        for row in [r for r in rows if r['class_name']==cls and r['role']=='query']:
            z=np.load(run/'predictions'/row['file']);hw=z['native_hw'];
            if row['mask']:assert sha(Path(parent['data_root'])/row['mask'])==row['mask_sha256']
            mask=load_mask(row,Path(parent['data_root']),hw)
            cc,n=label(mask,structure=np.ones((3,3)));regions+=n
            h,w=map(int,hw);scale=448/min(h,w);rh,rw=int(h*scale),int(w*scale)
            gh,gw=map(int,z['grid_hw'])
            resized=cv2.resize(mask.astype(np.float32),(rw,rh),interpolation=cv2.INTER_NEAREST)[:gh*14,:gw*14]
            gtgrid=resized.reshape(gh,14,gw,14).max(axis=(1,3))>0
            for a,arm in enumerate(ARMS):
                native=render_map(z['grid_scores'][a],hw);hp,hn=score_histogram(native,mask,131072);hist[a,0]+=hp;hist[a,1]+=hn
                alarm=bool(z['image_scores'][a]>th[cls]['image'][a]);rec={'id':row['id'],'class_name':cls,'label':row['label'],'arm':arm,'score':float(z['image_scores'][a]),'alarm':alarm}
                if a:
                    observable=z['observability'][a-1];keep=z['keep'].reshape(gtgrid.shape)
                    valid=np.zeros(keep.size,bool);valid[keep.ravel()]=z['valid_residual'];valid=valid.reshape(keep.shape)
                    rec['gt_retention_sqrt_O']=float(np.sqrt(observable[gtgrid&keep&valid]).mean()) if np.any(gtgrid&keep&valid) else None
                    original=z['grid_scores'][0].ravel();ids=np.argsort(original)[-max(1,int(len(original)*.01)):]
                    ids=ids[valid.ravel()[ids]]
                    rec['baseline_top_observability']=float(observable.ravel()[ids].mean()) if len(ids) else None
                    rec['invalid_near_zero_residual_count']=int(np.sum(keep&~valid))
                per.append(rec)
                for rid in range(1,n+1):
                    select=cc==rid;values=native[select];idx=np.minimum((values*65536).astype(np.int64),131071)
                    pro[a]+=np.bincount(idx,minlength=131072)/len(values)
                    coverage=float((values>pixel_threshold[a]).mean())
                    components.append({'id':row['id'],'class_name':cls,'component':rid,'arm':arm,'pixels':len(values),'coverage':coverage,'hit':coverage>=.1,'joint_hit':alarm and coverage>=.1})
        for a,arm in enumerate(ARMS):
            group=[r for r in per if r['class_name']==cls and r['arm']==arm];y=np.array([r['label'] for r in group]);s=np.array([r['score'] for r in group]);alarm=np.array([r['alarm'] for r in group])
            fpr=np.r_[0,np.cumsum(hist[a,1,::-1])/hist[a,1].sum()];curve=np.r_[0,np.cumsum(pro[a,::-1])/max(1,regions)]
            limit=.3;j=np.searchsorted(fpr,limit);fx=np.r_[fpr[:j],limit];py=np.r_[curve[:j],np.interp(limit,fpr,curve)]
            metric={'class_name':cls,'arm':arm,'fp':int(np.sum(alarm&(y==0))),'fn':int(np.sum(~alarm&(y==1))),'image':exact_metrics(y,s),'pixel':histogram_metrics(hist[a,0],hist[a,1]),'pixel_coarse_65536':histogram_metrics(hist[a,0].reshape(-1,2).sum(1),hist[a,1].reshape(-1,2).sum(1)),'aupro_030':float(np.trapz(py,fx)/limit),'pixel_cal_threshold':pixel_threshold[a],'image_cal_threshold':th[cls]['image'][a]};metrics.append(metric)
        print(json.dumps({'evaluated':cls}),flush=True)
    bootstrap=[];rng=np.random.default_rng(20261109)
    for arm in ARMS[1:]:
        values=[]
        for cls in p['classes']:
            base=[r for r in per if r['class_name']==cls and r['arm']=='official'];other={r['id']:r for r in per if r['class_name']==cls and r['arm']==arm}
            for labelvalue in (0,1):
                subset=[r for r in base if r['label']==labelvalue];delta=np.array([int(other[r['id']]['alarm'])-int(r['alarm']) for r in subset]);draw=delta[rng.integers(0,len(delta),(2000,len(delta)))].sum(1);values.append((labelvalue,draw))
        bootstrap.append({'arm':arm,'delta_FP_95':np.quantile(sum(v for l,v in values if l==0),[.025,.975]).tolist(),'delta_FN_95':np.quantile(-sum(v for l,v in values if l==1),[.025,.975]).tolist()})
    save(out/'metrics.json',metrics);save(out/'per_image.json',per);save(out/'components.json',components);save(out/'bootstrap.json',bootstrap)
    # Predeclared practical pilot gates: no extra FP/FN per class, >=1 fewer FP total,
    # <=1pp loss Pixel AP/AUPRO in either class; must beat augmented PCA total errors.
    lookup={(r['class_name'],r['arm']):r for r in metrics};fail=[]
    for cls in p['classes']:
        b,c=lookup[cls,'official'],lookup[cls,'synthetic_pnq']
        for field in ('fp','fn'):
            if c[field]>b[field]:fail.append(cls+': increased '+field)
        if c['pixel']['ap']<b['pixel']['ap']-.01:fail.append(cls+': Pixel AP loss >1pp')
        if c['aupro_030']<b['aupro_030']-.01:fail.append(cls+': AUPRO loss >1pp')
    total=lambda arm,key:sum(lookup[c,arm][key] for c in p['classes'])
    if total('synthetic_pnq','fp')>=total('official','fp'):fail.append('No reduction in FP')
    if sum(total('synthetic_pnq',k) for k in ('fp','fn'))>=sum(total('augmented_pca',k) for k in ('fp','fn')):fail.append('No fewer total errors than augmented PCA')
    save(out/'decision.json',{'status':'NO_GO_FIXED_RECIPE' if fail else 'DEVELOPMENT_SIGNAL_ONLY','failed_gates':fail,'scope':'two-class single-reference-seed historical development; no physical paired evidence','pixel_approximation':'131072 fixed bins; no threshold optimization; AUPRO integration .30','mask_geometry':'native mask -> shortedge448 nearest resize/right-bottom crop/14-block any overlap; component hits native cal20-max q95 threshold and >=10% coverage'})
    print(json.dumps({'status':'EVALUATED','failed_gates':fail}),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['infer','evaluate']);ap.add_argument('--protocol',type=Path,required=True);ap.add_argument('--run',type=Path,required=True);a=ap.parse_args()
    infer(a.protocol,a.run) if a.stage=='infer' else evaluate(a.protocol,a.run)
