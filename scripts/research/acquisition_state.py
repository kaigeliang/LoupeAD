"""Frozen acquisition-state robustness screen. Predict never decodes GT.

The candidate profiles one shared reference state using a trimmed normal bulk.
All arms use clean-only calibration and the identical observed-image PCA keep.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '2'
os.environ['XFORMERS_DISABLED'] = '1'
import numpy as np

ARMS = ['official', 'rotation4', 'shared_trim', 'shared_mean', 'union_patch',
        'bank_mean', 'wrong_state', 'shared_single', 'rotation_score_mean', 'union_view_patch']
STATES = [(g,b) for g in (1.,.8,1.25) for b in (0.,.8,1.6)]
CONDITIONS = [('clean',1.,0.,0.),('dim',1.18,0.,0.),('bright',.85,0.,0.),
              ('rotate_plus',1.,0.,12.),('rotate_minus',1.,0.,-12.),
              ('blur',1.,1.,0.),('combined',1.18,1.,12.)]
MEAN=np.array([.485,.456,.406],np.float32)[:,None,None]
STD=np.array([.229,.224,.225],np.float32)[:,None,None]

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(4*1024*1024),b''):h.update(x)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(p,x):
    with Path(p).open('x') as f:json.dump(x,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
def require(x,msg):
    if not x:raise ValueError(msg)
def writecsv(p,rows):
    with Path(p).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def transform(rgb,gamma,blur,angle=0):
    import cv2
    a=rgb.copy()
    if gamma!=1:a=np.power(np.clip(a,0,1),gamma).astype(np.float32)
    if blur:a=cv2.GaussianBlur(a,(0,0),blur,borderType=cv2.BORDER_REFLECT_101)
    if angle:
        h,w=a.shape[:2];mat=cv2.getRotationMatrix2D(((w-1)/2,(h-1)/2),angle,1)
        a=cv2.warpAffine(a,mat,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
    require(np.isfinite(a).all(),'nonfinite RGB')
    return np.ascontiguousarray(a)

def select_maps(views,keep):
    """views [4,9,H,W], already inverse rotated to the observed frame."""
    require(views.shape[:2]==(4,9) and np.isfinite(views).all(),'view shape/finite')
    k=np.asarray(keep,bool).reshape(views.shape[2:]);require(k.any(),'empty keep')
    d=views.astype(np.float64).mean(0)
    count=max(1,int(.8*k.sum()))
    loss=np.sort(d[:,k],axis=1)[:,:count].mean(1)
    j=int(loss.argmin());jm=int(d[:,k].mean(1).argmin())
    j1=int(np.sort(views[0][:,k],axis=1)[:,:count].mean(1).argmin())
    raw=[views[0,0],d[0],d[j],d[jm],d.min(0),d.mean(0),d[(j+4)%9],views[0,j1],d[0],views.min(1).mean(0)]
    maps=np.stack(raw).astype(np.float64);maps[:,~k]=0
    top=max(1,int(.01*k.size));scores=np.sort(maps.reshape(len(ARMS),-1),axis=1)[:,-top:].mean(1)
    identity_views=views[:,0].astype(np.float64).copy();identity_views[:,~k]=0
    scores[8]=np.sort(identity_views.reshape(4,-1),axis=1)[:,-top:].mean()
    return maps,scores,dict(trim_state=j,mean_state=jm,single_state=j1,trim_losses=loss.tolist(),keep_count=int(k.sum()))

def predict(protocol,output):
    p=read(protocol);require(p['status']=='FROZEN','protocol');require(sha(__file__)==p['runner_sha256'],'runner pin')
    require(not output.exists(),'fresh output required');output.mkdir(parents=True);(output/'maps').mkdir();(output/'audit_features').mkdir();(output/'banks').mkdir()
    parent=Path(p['source_run']);root=Path(p['data_root']);bound={}
    def verify(f,h):
        f=Path(f)
        if str(f) not in bound:require(sha(f)==h,'pin '+str(f));bound[str(f)]=h
    for f,h in p['parent_sha256'].items():verify(parent/f,h)
    pp=read(parent/'protocol.json');asset=Path(pp['asset_root'])
    for f,h in pp['asset_sha256'].items():verify(asset/f,h)
    cohort=read(parent/'cohort.json');meta=[r for r in read(parent/'predictions/manifest.json') if r['seed']==0]
    require(len(meta)==168,'cohort168');fm={r['file']:r for r in read(parent/'feature_manifest.json')}
    banks=[r for r in read(parent/'bank_manifest.json') if r['seed']==0]
    refids={x for c in p['classes'] for x in cohort['references'][c]['0']}
    require(len(refids)==8 and refids.isdisjoint(r['id'] for r in meta),'reference separation')
    require(len({r['id'] for r in meta})==168,'unique inputs')
    sys.path.insert(0,str(asset/'scripts/p1'))
    from run_rotref_minimal import load_frozen_model
    import cv2,faiss,torch
    torch.set_num_threads(2);faiss.omp_set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=load_frozen_model('cuda:0',dict(smaller_edge=448))
    from src.utils import augment_image
    require(not model.model.training and not any(x.requires_grad for x in model.model.parameters()),'frozen eval')
    count=0;start=time.monotonic();records=[];checks=[];audit_features=[];bank_outputs=[];qual_ids=set();torch.cuda.reset_peak_memory_stats()
    def guard():
        require(time.monotonic()-start<p['wall_seconds'],'wall cap')
        require(torch.cuda.max_memory_allocated()<p['gpu_bytes'],'memory cap')
    def extract(t,why):
        nonlocal count
        guard();require(count<p['forward_cap'],'forward cap');count+=1
        with (output/'forwards.jsonl').open('a') as f:f.write(json.dumps(dict(n=count,reason=why))+'\n');f.flush()
        with torch.inference_mode():a=model.model.get_intermediate_layers(t[None].cuda(),n=[11],norm=True)[0][0].cpu().numpy()
        b=a.copy();faiss.normalize_L2(b)
        require(np.isfinite(b).all(),'finite feature');return b,a
    def prep(name):
        verify(root/name,cohort['identities'][name]['sha256'])
        rgb=cv2.cvtColor(cv2.imread(str(root/name)),cv2.COLOR_BGR2RGB)
        t,hw=model.prepare_image(rgb);return t,tuple(hw)
    def cache(file):
        verify(parent/file,fm[file]['sha256'])
        with np.load(parent/file) as z:return z['deep'].copy(),z['raw_deep'].copy(),tuple(z['grid_hw'])
    def tensor(rgb):return torch.from_numpy(np.ascontiguousarray((rgb.transpose(2,0,1)-MEAN)/STD))
    # All model qualification is restricted to four predeclared clean cal normals.
    for cls in p['classes']:
        for r in sorted([r for r in meta if r['class_name']==cls and r['role']=='cal'],key=lambda r:r['id'])[:2]:
            qual_ids.add(r['id']);t,hw=prep(r['id']);f,raw=extract(t,'qualification|'+r['id']);cf,cr,ch=cache(r['feature_file'])
            err=max(float(abs(f-cf).max()),float(abs(raw-cr).max()))
            require(err<=2e-5 and hw==ch,'feature parity')
            checks.append(dict(kind='normal_feature_parity',id=r['id'],error=err))
    save(output/'qualification.json',dict(status='PASS',checks=checks,forward_count=count))
    for cls in p['classes']:
        br=next(b for b in banks if b['class_name']==cls);verify(parent/br['file'],br['sha256'])
        blocks=[[] for _ in STATES];ref_prepared={}
        for name in cohort['references'][cls]['0']:
            verify(root/name,cohort['identities'][name]['sha256'])
            original=cv2.cvtColor(cv2.imread(str(root/name)),cv2.COLOR_BGR2RGB)
            for angle,rgb in zip(range(0,360,45),augment_image(original)):
                t,hw=model.prepare_image(rgb);ref_prepared[name,angle]=(t,tuple(hw))
        for block in br['blocks']:
            t,hw=ref_prepared[block['image'],block['angle']];rgb=(t.numpy()*STD+MEAN).transpose(1,2,0)
            cf,_,ch=cache(block['feature_file']);require(hw==ch,'reference geometry')
            blocks[0].append(cf)
            for s,(g,b) in enumerate(STATES[1:],1):
                feature,_=extract(tensor(transform(rgb,g,b)),'bank|'+block['image']+'|'+str(block['angle'])+'|'+str(s));blocks[s].append(feature)
        bnp=[np.concatenate(x) for x in blocks]
        with np.load(parent/br['file']) as z:require(np.array_equal(z['deep'],bnp[0]),'identity bank replay')
        for state,features in enumerate(bnp):
            f=output/'banks'/f'{cls}_{state}.npy';np.save(f,features);bank_outputs.append(dict(class_name=cls,state=state,file=str(f.relative_to(output)),sha256=sha(f)))
        bank=[torch.from_numpy(x).cuda() for x in bnp];norm=[(x*x).sum(1) for x in bank]
        save(output/(cls+'_bank.json'),dict(source_bank=br,states=STATES,rows=[len(x) for x in bnp],identity_exact=True))
        def distances(q):
            qt=torch.from_numpy(q).cuda();out=[]
            with torch.inference_mode():
                for b,bn in zip(bank,norm):
                    parts=[]
                    for st in range(0,len(q),256):
                        z=qt[st:st+256]
                        d=((z*z).sum(1)[:,None]+bn[None]-2*z@b.T)*.5
                        parts.append(d.clamp_min_(0).min(1).values.cpu().numpy())
                    out.append(np.concatenate(parts))
            return np.stack(out)
        for r in sorted([r for r in meta if r['class_name']==cls],key=lambda r:(r['role']!='cal',r['id'])):
            guard();t,hw=prep(r['id']);rgb=(t.numpy()*STD+MEAN).transpose(1,2,0)
            cf,cr,ch=cache(r['feature_file']);require(hw==ch,'query geometry')
            verify(parent/'predictions'/r['file'],r['sha256'])
            with np.load(parent/'predictions'/r['file']) as z:
                oldgrid=z['grid_scores'][0].copy();oldkeep=z['keep'].copy();oldscore=float(z['image_scores'][0])
            for cond,g,b,a in CONDITIONS[:1] if r['role']=='cal' else CONDITIONS:
                obs=transform(rgb,g,b,a);base=t if cond=='clean' else tensor(obs)
                views=[];raw0=None
                for k in range(4):
                    if cond=='clean' and k==0:q,raw=cf,cr
                    else:q,raw=extract(torch.rot90(base,k,(-2,-1)).contiguous(),r['id']+'|'+cond+'|'+str(k))
                    if k==0:
                        raw0=raw;np.random.seed(0)
                        keep=np.asarray(model.compute_background_mask(raw,hw,threshold=10,masking_type=True),bool)
                        require(keep.any(),'empty observed keep')
                        if cond=='clean':require(np.array_equal(keep,oldkeep),'clean keep replay')
                    khw=hw if k%2==0 else hw[::-1]
                    if r['id'] in qual_ids and cond=='clean':
                        f=output/'audit_features'/(hashlib.sha256((r['id']+'|'+str(k)).encode()).hexdigest()[:24]+'.npz')
                        np.savez(f,deep=q,raw=raw,grid_hw=khw)
                        audit_features.append(dict(id=r['id'],class_name=cls,condition='clean',prediction_file='maps/'+hashlib.sha256((r['id']+'|clean').encode()).hexdigest()[:24]+'.npz',view=k,grid_hw=list(khw),file=str(f.relative_to(output)),sha256=sha(f)))
                    grid=distances(q).reshape(9,*khw)
                    if cond=='clean' and k==0:
                        err=float(abs(grid[0].ravel()[keep]-oldgrid.ravel()[keep]).max());require(err<=2e-5,'clean score parity')
                        checks.append(dict(kind='clean_distance_parity',id=r['id'],error=err))
                        # Preserve historical official float32 FAISS baseline exactly.
                        grid[0].ravel()[keep]=oldgrid.ravel()[keep]
                    views.append(np.rot90(grid,-k,axes=(-2,-1)))
                views=np.stack(views);maps,scores,diagnostic=select_maps(views,keep)
                if cond=='clean':require(abs(scores[0]-oldscore)<1e-12,'official readout exact')
                name=hashlib.sha256((r['id']+'|'+cond).encode()).hexdigest()[:24]+'.npz'
                f=output/'maps'/name;np.savez_compressed(f,views=views,keep=keep,grid_hw=hw)
                records.append(dict(id=r['id'],class_name=cls,role=r['role'],condition=cond,file='maps/'+name,
                    sha256=sha(f),scores=scores.tolist(),peaks=maps.reshape(len(ARMS),-1).argmax(1).tolist(),
                    grid_hw=list(hw),**diagnostic))
            print(json.dumps(dict(class_name=cls,id=r['id'],records=len(records),forwards=count,seconds=time.monotonic()-start)),flush=True)
        del bank,norm,bnp,blocks;torch.cuda.empty_cache()
    require(len(records)==936,'936 observations')
    thresholds={}
    for cls in p['classes']:
        cal=[r for r in records if r['class_name']==cls and r['role']=='cal'];require(len(cal)==20 and all(next(x for x in cohort['samples'] if x['id']==r['id'])['label']==0 for r in cal),'cal20 normal')
        thresholds[cls]={a:float(np.quantile([r['scores'][j] for r in cal],.95,method='linear')) for j,a in enumerate(ARMS)}
    save(output/'predictions.json',records);save(output/'thresholds.json',thresholds);save(output/'parity.json',checks)
    save(output/'audit_feature_manifest.json',dict(banks=bank_outputs,queries=audit_features))
    for f,h in bound.items():require(sha(f)==h,'input mutation')
    guard()
    save(output/'prediction_seal.json',dict(status='SEALED_PRE_GT',protocol_sha256=sha(protocol),runner_sha256=sha(__file__),
        predictions_sha256=sha(output/'predictions.json'),thresholds_sha256=sha(output/'thresholds.json'),bindings=bound,
        audit_features_sha256=sha(output/'audit_feature_manifest.json'),qualification_sha256=sha(output/'qualification.json'),parity_sha256=sha(output/'parity.json'),forward_ledger_sha256=sha(output/'forwards.jsonl'),
        records=len(records),forwards=count,seconds=time.monotonic()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        GT_decodes=0,training_updates=0,timing='shared full execution including reference states, matching, IO and integrity checks'))


def evaluate(protocol,run):
    p=read(protocol);seal=read(run/'prediction_seal.json')
    require(sha(protocol)==seal['protocol_sha256'] and sha(__file__)==p['runner_sha256'],'pins')
    require(sha(run/'predictions.json')==seal['predictions_sha256'] and sha(run/'thresholds.json')==seal['thresholds_sha256'],'prediction seal')
    require(seal['status']=='SEALED_PRE_GT' and seal['GT_decodes']==0,'pre-GT state')
    records=read(run/'predictions.json');thresholds=read(run/'thresholds.json')
    require(len(records)==936 and len({(r['id'],r['condition']) for r in records})==936,'sealed observation identities')
    for r in records:require(sha(run/r['file'])==r['sha256'],'all maps pre-GT')
    parent=Path(p['source_run'])
    for f,h in p['parent_sha256'].items():require(sha(parent/f)==h,'parent pin before GT')
    cohort=read(parent/'cohort.json');lookup={r['id']:r for r in cohort['samples']}
    root=Path(p['data_root'])
    for r in cohort['samples']:
        if r['role']=='query' and r['mask']:require(sha(root/r['mask'])==r['mask_sha256'],'all masks pre-GT')
    out=run/'evaluation';require(not out.exists(),'new evaluation');out.mkdir()
    from PIL import Image
    import cv2
    from scipy.stats import beta
    from sklearn.metrics import average_precision_score
    result=[];summaries=[];masks={};maps_cache={}
    for r in records:
        if r['role']!='query':continue
        source=lookup[r['id']];label=source['label'];hw=tuple(r['grid_hw']);h,w=hw[0]*14,hw[1]*14
        if r['id'] not in masks:
            native=source['native_hw'];rh=int(448*native[0]/min(native));rw=int(448*native[1]/min(native))
            if label:
                require(sha(root/source['mask'])==source['mask_sha256'],'GT identity')
                with Image.open(root/source['mask']) as im:
                    m=np.asarray(im.convert('L').resize((rw,rh),Image.Resampling.NEAREST))>0
                require(m[:h,:w].shape==(h,w),'GT prepared geometry');m=m[:h,:w].astype(np.uint8)
            else:m=np.zeros((h,w),np.uint8)
            masks[r['id']]=m
        m=masks[r['id']];valid=np.ones((h,w),np.float32);cond=next(c for c in CONDITIONS if c[0]==r['condition'])
        if cond[3]:
            mat=cv2.getRotationMatrix2D(((w-1)/2,(h-1)/2),cond[3],1)
            m=cv2.warpAffine(m,mat,(w,h),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
            valid=cv2.warpAffine(valid,mat,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
            valid=(valid>=1.-1e-7).astype(np.float32)
        frac=m.reshape(hw[0],14,hw[1],14).mean((1,3)).ravel()
        valid_frac=valid.reshape(hw[0],14,hw[1],14).mean((1,3)).ravel();eligible=valid_frac==1
        (out/'masks').mkdir(exist_ok=True)
        np.savez_compressed(out/'masks'/Path(r['file']).name,gt_fraction=frac,valid_fraction=valid_frac,grid_hw=hw)
        require(sha(run/r['file'])==r['sha256'],'map pin')
        with np.load(run/r['file']) as z:
            saved_views=z['views'].copy();saved_keep=z['keep'].copy();maps,scores,diag=select_maps(saved_views,saved_keep)
        require(np.array_equal(scores,np.array(r['scores'])),'score recomputation')
        for j,arm in enumerate(ARMS):
            peak=int(r['peaks'][j]);score=r['scores'][j];tau=thresholds[r['class_name']][arm];alarm=score>tau
            topk=max(1,int(.01*len(frac)))
            if arm=='rotation_score_mean':
                perview=saved_views[:,0].copy().reshape(4,-1);perview[:,~saved_keep]=0
                contributors=[np.argsort(-v,kind='stable')[:topk].tolist() for v in perview]
                top_indices=sorted({i for group in contributors for i in group})
            else:
                top_indices=np.argsort(-maps[j].ravel(),kind='stable')[:topk].tolist();contributors=[top_indices]
            result.append(dict(id=r['id'],class_name=r['class_name'],condition=r['condition'],label=label,arm=arm,
                score=score,threshold=tau,alarm=bool(alarm),peak=peak,gt_fraction=float(frac[peak]),
                peak_GT=bool(frac[peak]>0),visible_GT_pixels=int(m.sum()),clean_GT_pixels=int(masks[r['id']].sum()),
                trim_state=r['trim_state'],top_indices=top_indices,top_indices_by_view=contributors,
                top_gt_fraction=frac[top_indices].tolist(),top_valid_fraction=valid_frac[top_indices].tolist(),
                top_any_GT=bool((frac[top_indices]>0).any()),peak_valid_fraction=float(valid_frac[peak]),
                grid_AP=(float(average_precision_score(frac[eligible]>0,maps[j].ravel()[eligible])) if label and (frac[eligible]>0).any() else None)))
    keyed={(r['id'],r['condition'],r['arm']):r for r in result}
    for r in result:
        clean=keyed[r['id'],'clean',r['arm']]
        r['new_FP_vs_clean']=bool(not r['label'] and r['alarm'] and not clean['alarm'])
        r['new_FN_vs_clean']=bool(r['label'] and not r['alarm'] and clean['alarm'])
    writecsv(out/'per_image.csv',result)
    for cls in p['classes']+['pooled']:
        for condition in [c[0] for c in CONDITIONS]+['nonclean']:
            for arm in ARMS:
                rows=[r for r in result if r['arm']==arm and (cls=='pooled' or r['class_name']==cls) and
                      ((r['condition']!='clean') if condition=='nonclean' else r['condition']==condition)]
                summaries.append(dict(class_name=cls,condition=condition,arm=arm,
                    FP=sum(not r['label'] and r['alarm'] for r in rows),FN=sum(r['label'] and not r['alarm'] for r in rows),
                    TN_to_FP=sum(r['new_FP_vs_clean'] for r in rows),TP_to_FN=sum(r['new_FN_vs_clean'] for r in rows),
                    GT_peak_alert=sum(r['label'] and r['alarm'] and r['peak_GT'] for r in rows),
                    nonGT_peak_alert=sum(r['label'] and r['alarm'] and not r['peak_GT'] for r in rows)))
    writecsv(out/'by_condition.csv',summaries)
    summary={(r['class_name'],r['condition'],r['arm']):r for r in summaries}
    worst=[]
    for arm in ARMS:
        rows=[r for r in result if r['arm']==arm];ids=sorted({r['id'] for r in rows})
        worst.append(dict(arm=arm,FP_sources=sum(any(not r['label'] and r['alarm'] for r in rows if r['id']==i) for i in ids),
            FN_sources=sum(any(r['label'] and not r['alarm'] for r in rows if r['id']==i) for i in ids)))
    wm={r['arm']:r for r in worst};gates={}
    for cls in p['classes']+['pooled']:
        for c in [x[0] for x in CONDITIONS]:
            for metric in ['FP','FN']:
                for control in ['rotation4','rotation_score_mean']:
                    gates[cls+'_'+c+'_'+metric+'_not_worse_'+control]=summary[cls,c,'shared_trim'][metric]<=summary[cls,c,control][metric]
    for metric in ['FP','FN']:
        gates['nonclean_'+metric+'_gain2']=summary['pooled','nonclean','shared_trim'][metric]<=summary['pooled','nonclean','rotation_score_mean'][metric]-2
        gates['worst_'+metric+'_not_worse']=wm['shared_trim'][metric+'_sources']<=wm['rotation_score_mean'][metric+'_sources']
    for arm in ['union_patch','union_view_patch','bank_mean','shared_mean','wrong_state']:
        gates['beats_'+arm]=sum(summary['pooled','nonclean','shared_trim'][m] for m in ['FP','FN'])<sum(summary['pooled','nonclean',arm][m] for m in ['FP','FN'])
    # Paired source resampling, all conditions retained, class x label strata.
    ids=sorted({r['id'] for r in result});lookup_id={i:n for n,i in enumerate(ids)}
    errors=np.zeros((len(ids),len(ARMS),4),np.float64)
    for n,i in enumerate(ids):
        for j,arm in enumerate(ARMS):
            rows=[r for r in result if r['id']==i and r['arm']==arm];nc=[r for r in rows if r['condition']!='clean']
            errors[n,j]=[sum(not r['label'] and r['alarm'] for r in nc),sum(r['label'] and not r['alarm'] for r in nc),
                         any(not r['label'] and r['alarm'] for r in rows),any(r['label'] and not r['alarm'] for r in rows)]
    strata=[[lookup_id[i] for i in ids if lookup[i]['class_name']==c and lookup[i]['label']==y] for c in p['classes'] for y in [0,1]]
    rng=np.random.default_rng(20261104);boot=[]
    for _ in range(2000):
        ix=np.concatenate([rng.choice(s,len(s),replace=True) for s in strata]);v=errors[ix].sum(0)
        boot.append(v[2][None]-v)
    ci=np.quantile(boot,[.025,.975],axis=0)
    intervals={a:dict(metrics=['nonclean_FP_count','nonclean_FN_count','worst_FP_sources','worst_FN_sources'],candidate_minus_control_ci95=ci[:,j].tolist()) for j,a in enumerate(ARMS) if a!='shared_trim'}
    fail_harm=any(not v for k,v in gates.items() if 'not_worse' in k)
    status='DEVELOPMENT_SIGNAL' if all(gates.values()) else ('NO_GO_FIXED_RECIPE' if fail_harm else 'NO_INCREMENT_ESTABLISHED')
    normal_bounds=[]
    for c in [x[0] for x in CONDITIONS]:
        n=summary['pooled',c,'shared_trim']['FP']
        normal_bounds.append(dict(condition=c,n=64,FP=n,binomial_one_sided95_upper=1. if n==64 else float(beta.ppf(.95,n+1,64-n))))
    changes=[r for r in result if r['arm']=='shared_trim' and r['alarm']!=keyed[r['id'],r['condition'],'rotation_score_mean']['alarm']]
    save(out/'changes.json',changes)
    save(out/'summary.json',dict(status=status,gates=gates,worst=worst,intervals=intervals,normal_bounds=normal_bounds,
         scope='128 previously exposed sources, seed0, digital conditions; conditional descriptive intervals, not confirmation',
         caveat='7 conditions are repeated sources; GT peaks are grid support not proof of causation; binomial bounds assume independent normal sources',
         primary='fixed-clean-threshold FP/FN and paired deterioration; no per-condition calibration',forwards=seal['forwards']))
    save(out/'receipt.json',dict(status='COMPLETE',prediction_seal_sha256=sha(run/'prediction_seal.json'),
         outputs={str(f.relative_to(out)):sha(f) for f in out.rglob('*') if f.is_file()},GT_role='after prediction/threshold seal'))
    print(json.dumps(dict(status=status,worst=worst,gates=gates)),flush=True)

def selftest():
    # An anomalous site prefers a different state; shared selection must not use
    # its own per-site optimum. All eight bulk sites prefer state0.
    v=np.ones((4,9,3,3),np.float32)*4;v[:,0]=1;v[:,0,1,1]=8;v[:,1,1,1]=0
    maps,s,diag=select_maps(v,np.ones((3,3),bool))
    require(diag['trim_state']==0 and maps[2,1,1]==8 and maps[4,1,1]==0,'shared vs patch oracle')
    # Non-square rotation inversion is exact; outside keep cannot select state.
    a=np.arange(15).reshape(3,5)
    for k in range(4):require(np.array_equal(np.rot90(np.rot90(a,k),-k),a),'rotation geometry')
    keep=np.zeros((3,3),bool);keep[0,0]=True;v[:,2,0,0]=.1
    require(select_maps(v,keep)[2]['trim_state']==2,'keep selection')
    require(np.count_nonzero(select_maps(v,keep)[0][:,~keep])==0,'keep output')
    rng=np.random.default_rng(5);rgb=rng.uniform(.05,.95,(42,70,3)).astype(np.float32)
    require(np.array_equal(transform(rgb,1,0),rgb),'identity transform')
    require(np.all(transform(rgb,1.18,0)<=rgb),'dim direction')
    require(np.all(transform(rgb,.85,0)>=rgb),'bright direction')
    require(transform(rgb,1,1,12).shape==rgb.shape,'shape')
    print(json.dumps(dict(status='PASS',tests=10,model_forwards=0)))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['predict','evaluate','selftest']);ap.add_argument('--protocol',type=Path);ap.add_argument('--run',type=Path);a=ap.parse_args()
    try:
        if a.mode=='selftest':selftest()
        elif a.mode=='predict':predict(a.protocol,a.run)
        else:evaluate(a.protocol,a.run)
    except Exception:
        traceback.print_exc()
        if a.run and a.run.exists():
            f=a.run/('failure_'+a.mode+'.json')
            if not f.exists():save(f,dict(status='FAILED',mode=a.mode,traceback=traceback.format_exc()))
        raise
