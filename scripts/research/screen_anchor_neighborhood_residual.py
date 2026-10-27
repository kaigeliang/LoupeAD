"""Saved-feature, fixed-anchor neighborhood screen; no model forwards."""
import argparse, hashlib, json, os, time
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('MKL_NUM_THREADS','2')

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()

def relation(q0,qr,qd,r0,rr,rd):
    import numpy as np
    dq=np.stack((qr-q0,qd-q0)); dr=np.stack((rr-r0,rd-r0))
    grad=np.mean(np.sum((dq-dr)**2,axis=-1),axis=0)
    swapped=np.mean(np.sum((dq-dr[::-1])**2,axis=-1),axis=0)
    density=np.mean(np.sum(dr**2,axis=-1),axis=0)
    context=np.mean([np.sum((a-b)**2,axis=-1)*.5 for a,b in [(q0,r0),(qr,rr),(qd,rd)]],axis=0)
    return grad,swapped,density,context

def pooled_context(q0,qr,qd,r0,rr,rd):
    import numpy as np
    q=q0+qr+qd; r=r0+rr+rd
    q=q/np.maximum(np.linalg.norm(q,axis=-1,keepdims=True),1e-12)
    r=r/np.maximum(np.linalg.norm(r,axis=-1,keepdims=True),1e-12)
    return np.sum((q-r)**2,axis=-1)*.5

def pool(x,keep):
    import numpy as np
    a=np.where(keep,x,0.).astype(np.float64); n=int(len(a)*.01)
    return float(a.max() if n==0 else np.sort(a)[-n:].mean())

def self_test():
    import numpy as np
    q0=np.array([[0.,0.],[0.,0.]])
    qr=np.array([[1.,0.],[1.,0.]])
    qd=np.array([[0.,2.],[0.,2.]])
    r0=np.array([[2.,3.],[2.,3.]])
    rr=r0+np.array([[1.,0.],[1.,0.]])
    rd=r0+np.array([[0.,2.],[0.,2.]])
    grad,swapped,density,context=relation(q0,qr,qd,r0,rr,rd)
    assert np.all(grad==0) and np.all(swapped==5) and np.all(density==2.5) and np.all(context==6.5)
    # A fixed global right/down gradient predicts the paired query response exactly.
    global_grad=np.stack((np.array([1.,0.]),np.array([0.,2.])))
    qdelta=np.stack((qr-q0,qd-q0))
    assert np.all(np.mean(np.sum((qdelta-global_grad[:,None,:])**2,axis=2),axis=0)==0)
    assert np.all(np.mean(np.sum((qdelta-global_grad[::-1,None,:])**2,axis=2),axis=0)>0)
    # Pooled descriptors and mean of corresponding distances are different controls.
    a=np.array([[1.,0.]]); b=np.array([[0.,1.]]); c=np.array([[0.,1.]])
    ordinary=relation(a,b,c,a,a,a)[3]; pooled=pooled_context(a,b,c,a,a,a)
    assert np.all(np.isfinite(pooled)) and not np.allclose(ordinary,pooled)
    zeros=np.zeros((1,2)); assert np.isfinite(pooled_context(zeros,zeros,zeros,a,a,a)).all()
    assert pool(np.arange(200.),np.arange(200)<199)==197.5
    print('PASS paired gradients, swapped direction, context and pooling; no model')

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--protocol'); ap.add_argument('--phase-root'); ap.add_argument('--output'); ap.add_argument('--self-test',action='store_true'); a=ap.parse_args()
    if a.self_test: self_test(); return
    if not a.protocol or not a.phase_root or not a.output: ap.error('--protocol --phase-root --output required')
    import numpy as np
    from sklearn.metrics import roc_auc_score,average_precision_score
    start=time.monotonic(); pp=Path(a.protocol); p=json.loads(pp.read_text()); phase=Path(a.phase_root).resolve(); out=Path(a.output)
    if out.exists(): raise ValueError('OUTPUT_ALREADY_EXISTS')
    if p['status']!='FROZEN' or sha(__file__)!=p['script_sha256']: raise ValueError('PROTOCOL_OR_SCRIPT_MISMATCH')
    if p['wall_seconds_cap']!=600: raise ValueError('WALL_CAP_MISMATCH')
    for k,v in p['sources'].items():
        if k=='labels': continue
        if sha(v['path'])!=v['sha256']: raise ValueError('SOURCE_HASH_MISMATCH: '+k)
    sealpath=phase/'score_seal.json'; receiptpath=phase/'receipt.json'
    if sha(sealpath)!=p['phase_score_seal_sha256'] or sha(receiptpath)!=p['phase_receipt_sha256']: raise ValueError('PHASE_SEAL_OR_RECEIPT_MISMATCH')
    receipt=json.loads(receiptpath.read_text()); seal=json.loads(sealpath.read_text())
    if receipt['status']!='COMPLETE_DEVELOPMENT_ONLY' or receipt['score_seal_sha256']!=sha(sealpath) or receipt['model_forwards']!=1084: raise ValueError('PHASE_NOT_COMPLETE')
    for name,digest in seal['files'].items():
        f=(phase/name).resolve()
        if phase not in f.parents or sha(f)!=digest: raise ValueError('PHASE_FILE_HASH_MISMATCH: '+name)
    manifest=json.loads((phase/'features_manifest.json').read_text()); fm={r['image']:r for r in manifest}
    if len(manifest)!=271 or len(fm)!=271: raise ValueError('FEATURE_MANIFEST_COUNT')
    for r in manifest:
        f=(phase/r['file']).resolve()
        if phase not in f.parents or sha(f)!=r['sha256']: raise ValueError('FEATURE_HASH_MISMATCH: '+r['image'])
    raw=json.loads((phase/'raw_aux.json').read_text()); grids=np.load(phase/'grids.npz')
    if len(raw)!=672: raise ValueError('ROW_COUNT')
    def check_time():
        if time.monotonic()-start>p['wall_seconds_cap']: raise ValueError('WALL_CAP')
    cache={}
    def feat(path):
        if path not in cache:
            row=fm[path]
            with np.load(phase/row['file']) as z:
                a=z['features'][0].astype(np.float32); gh,gw=map(int,z['grid']); keep=z['keep'].astype(bool)
            if list(a.shape)!=row['shape'][1:] or [gh,gw]!=row['grid'] or len(a)!=gh*gw or len(keep)!=len(a): raise ValueError('FEATURE_SHAPE')
            if not np.isfinite(a).all() or np.max(abs(np.linalg.norm(a,axis=1)-1))>2e-5: raise ValueError('FEATURE_NORMALIZATION')
            # Phase0 grid_sample(align_corners=False) plus post-normalization reproduces frozen runner.
            import torch
            import torch.nn.functional as F
            y,x=torch.meshgrid(torch.arange(gh,dtype=torch.float32),torch.arange(gw,dtype=torch.float32),indexing='ij')
            grid=torch.stack(((x+.5)*2/gw-1,(y+.5)*2/gh-1),dim=-1)[None]
            t=torch.from_numpy(a).reshape(gh,gw,-1).permute(2,0,1)[None]
            f=F.grid_sample(t,grid,mode='bilinear',padding_mode='zeros',align_corners=False)[0].permute(1,2,0).reshape(gh*gw,-1).numpy()
            f=f/np.maximum(np.linalg.norm(f,axis=1,keepdims=True),1e-12)
            cache[path]=(f,gh,gw,keep)
        return cache[path]
    import torch
    torch.set_num_threads(2)
    results=[]; arrays={}; comparisons=[]; bank_info={}
    out.mkdir(parents=True,exist_ok=False)
    for row in raw:
        check_time(); rid=row['id']; q,gh,gw,qkeep=feat(row['image']); n=len(q)
        idx=grids[rid+'_index'].astype(np.int64); savedkeep=grids[rid+'_score_keep'].astype(bool); phase_dist=grids[rid+'_phase0']
        if not np.array_equal(qkeep,grids[rid+'_keep']) or len(idx)!=n: raise ValueError('QUERY_KEEP_OR_INDEX_MISMATCH')
        blocks=row['bank_blocks']; r0=np.empty_like(q); rr=np.empty_like(q); rd=np.empty_like(q); source=np.full(n,-1,np.int16); qy=np.arange(n)//gw; qx=np.arange(n)%gw
        qright=q[np.minimum(np.arange(n)+1,n-1)]; qdown=q[np.minimum(np.arange(n)+gw,n-1)]
        for bi,b in enumerate(blocks):
            rf,rh,rw,_=feat(b['path']); mask=(idx>=b['offset'])&(idx<b['offset']+b['count'])
            local=idx[mask]-b['offset']; vwidth=rw-1
            if b['count']!=(rh-1)*(rw-1) or (local<0).any() or (local>=b['count']).any(): raise ValueError('BANK_BLOCK_MISMATCH')
            original=(local//vwidth)*rw+local%vwidth
            r0[mask]=rf[original]; rr[mask]=rf[original+1]; rd[mask]=rf[original+rw]; source[mask]=bi
        if np.any(source<0): raise ValueError('ANCHOR_OUT_OF_RANGE')
        keep=savedkeep&(qx<gw-1)&(qy<gh-1)
        if not keep.any(): raise ValueError('EMPTY_COMMON_SUPPORT')
        reconstructed=np.sum((q-r0)**2,axis=1)*.5; err=float(np.max(np.abs(reconstructed-phase_dist)))
        if err>2e-5: raise ValueError('PHASE_DISTANCE_PARITY_FAIL')
        grad,swap,density,context=relation(q,qright,qdown,r0,rr,rd)
        bk=(row['class'],row['seed'])
        if bk not in bank_info:
            all_density=[]; all_right=[]; all_down=[]
            for b in blocks:
                rf,rh,rw,_=feat(b['path']); yy,xx=np.meshgrid(np.arange(rh-1),np.arange(rw-1),indexing='ij'); ids=(yy*rw+xx).ravel()
                d=(np.sum((rf[ids+1]-rf[ids])**2,axis=1)+np.sum((rf[ids+rw]-rf[ids])**2,axis=1))*.5
                all_density.extend(d.tolist()); all_right.append(rf[ids+1]-rf[ids]); all_down.append(rf[ids+rw]-rf[ids])
            glob=float(np.median(all_density))
            bank_info[bk]={'global_density':glob,'count':len(all_density),
                           'median_right':np.median(np.concatenate(all_right),axis=0).tolist(),
                           'median_down':np.median(np.concatenate(all_down),axis=0).tolist()}
        glob=bank_info[bk]['global_density']
        median_right=np.asarray(bank_info[bk]['median_right'],dtype=np.float32)
        median_down=np.asarray(bank_info[bk]['median_down'],dtype=np.float32)
        globalgrad=(np.sum(((qright-q)-median_right)**2,axis=1)+np.sum(((qdown-q)-median_down)**2,axis=1))*.5
        maps={'gradient':grad,'swapped':swap,'refdensity':density,'contextmean':context,'phase0':phase_dist,
              'globalgrad':globalgrad,'pooledcontext':pooled_context(q,qright,qdown,r0,rr,rd),
              'globaldensity':np.full(n,glob,dtype=np.float32)}
        for name,v in maps.items():
            if not np.isfinite(v).all(): raise ValueError('NONFINITE_MAP')
            arrays[rid+'_'+name]=np.asarray(v,dtype=np.float32)
        arrays[rid+'_keep']=keep; arrays[rid+'_index']=idx.astype(np.int32); arrays[rid+'_source']=source
        comparisons.append({'id':rid,'saved_foreground':int(savedkeep.sum()),'common_foreground':int(keep.sum()),'phase_distance_max_abs':err})
        results.append({'id':rid,'class':row['class'],'seed':row['seed'],'image':row['image'],'role':row['role'],'grid':row['grid'],'bank_blocks':blocks,'tta':row['tta'],**{k:pool(v,keep) for k,v in maps.items()}})
        if len(results)%32==0: print(f'PROGRESS rows={len(results)}/672 elapsed={time.monotonic()-start:.1f}s',flush=True)
    arms=['tta_only','phase0','tta_phase0']
    aux=['gradient','contextmean','pooledcontext','swapped','refdensity','globalgrad']
    arms += [a+'_only' for a in aux]+['tta_'+a for a in aux]
    output=[]; params=[]; groups=sorted({(r['class'],r['seed']) for r in results})
    if len(groups)!=12: raise ValueError('GROUP_COUNT')
    for c,seed in groups:
        group=[r for r in results if r['class']==c and r['seed']==seed]
        fit=[r for r in group if r['role']=='fit']; cal=[r for r in group if r['role']=='cal']; query=[r for r in group if r['role']=='query']
        if (len(fit),len(cal),len(query))!=(16,16,24): raise ValueError('ROLE_COUNT')
        norm={}
        for name in ['tta','phase0']+aux:
            x=np.array([r[name] for r in fit],dtype=np.float64); med=float(np.median(x)); iqr=float(np.percentile(x,75)-np.percentile(x,25))
            if not np.isfinite(iqr) or iqr<=0: raise ValueError('ZERO_OR_NONFINITE_IQR: '+name)
            norm[name]={'median':med,'iqr':iqr}
        def score(r,arm):
            z=lambda k:(r[k]-norm[k]['median'])/norm[k]['iqr']
            if arm=='tta_only': return z('tta')
            if arm=='phase0': return z('phase0')
            if arm.endswith('_only'): return z(arm[:-5])
            return max(z('tta'),z(arm[4:]))
        thresholds={arm:max(score(r,arm) for r in cal) for arm in arms}
        params.append({'class':c,'seed':seed,'normalization':norm,'thresholds':thresholds,'fit_count':16,'cal_count':16})
        for r in group:
            for arm in arms: output.append({'class':c,'seed':seed,'image':r['image'],'role':r['role'],'arm':arm,'score':score(r,arm),'threshold':thresholds[arm]})
    def save(name,obj): (out/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(out/'grids.npz',**arrays)
    save('raw_aux.json',results); save('normalization.json',params); save('scores.json',output); save('support_comparison.json',comparisons)
    save('bank_density.json',[{'class':c,'seed':seed,**v} for (c,seed),v in sorted(bank_info.items())])
    names=['grids.npz','raw_aux.json','normalization.json','scores.json','support_comparison.json','bank_density.json']
    scoreseal={'files':{name:sha(out/name) for name in names},'protocol_sha256':sha(pp),'script_sha256':sha(__file__),'phase_score_seal_sha256':sha(sealpath)}
    save('score_seal.json',scoreseal)
    # Labels are not opened or hashed until after output score sealing.
    label_source=p['sources']['labels']; label_path=Path(label_source['path']).resolve()
    if label_path!=(phase/'evaluation_labels.json').resolve() or sha(label_path)!=label_source['sha256']: raise ValueError('LABEL_HASH_OR_PATH')
    labels=json.loads(label_path.read_text()); labelmap={(r['class'],r['image']):r['label'] for r in labels}
    if len(labels)!=96 or len(labelmap)!=96: raise ValueError('LABEL_COUNT')
    metrics=[]; transitions=[]
    for c,seed in groups:
        group=[r for r in results if r['class']==c and r['seed']==seed and r['role']=='query']
        idx={(r['image'],r['arm']):r for r in output if r['class']==c and r['seed']==seed and r['role']=='query'}
        y=[int(labelmap[c,r['image']]=='anomaly') for r in group]
        if len(y)!=24 or sum(y)!=12: raise ValueError('LABEL_COHORT')
        pred={}
        for arm in arms:
            values=[idx[r['image'],arm]['score'] for r in group]
            pred[arm]=[idx[r['image'],arm]['score']>idx[r['image'],arm]['threshold'] for r in group]
            metrics.append({'class':c,'seed':seed,'arm':arm,'auroc':float(roc_auc_score(y,values)),'average_precision':float(average_precision_score(y,values)),'fp':int(sum(z and not yy for z,yy in zip(pred[arm],y))),'fn':int(sum(not z and yy for z,yy in zip(pred[arm],y)))})
        for arm in arms[1:]:
            for label in [0,1]:
                for baseline in [False,True]:
                    for current in [False,True]:
                        transitions.append({'class':c,'seed':seed,'arm':arm,'label':label,'tta_positive':baseline,'arm_positive':current,'count':sum(yy==label and b==baseline and z==current for yy,b,z in zip(y,pred['tta_only'],pred[arm]))})
    save('metrics.json',metrics); save('transitions.json',transitions)
    save('receipt.json',{'status':'COMPLETE_DEVELOPMENT_ONLY','protocol_sha256':sha(pp),'script_sha256':sha(__file__),'phase_score_seal_sha256':sha(sealpath),'score_seal_sha256':sha(out/'score_seal.json'),'model_forwards':0,'training_updates':0,'gt_masks_read':0,'phase_labels_opened_after_seal':True,'rows':len(results),'feature_hashes_checked':len(manifest),'elapsed_seconds':time.monotonic()-start,'limitations':'Historically exposed development samples; same query images across seeds. Fixed phase0 anchor, post-normalized features and same original source bank, no rematching. Contextmean averages three corresponding point distances; pooledcontext compares normalized three-token sums with the fixed original anchor. Neither is a full PatchCore reproduction. Refdensity denotes local reference gradient energy, not kNN density. TTA is historical unequal-support and unequal-compute baseline. No GT masks or pixel localization.'})
if __name__=='__main__': main()
