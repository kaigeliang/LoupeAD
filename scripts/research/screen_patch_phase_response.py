"""Frozen phase-response screen: development only; no training."""
import argparse, hashlib, importlib.util, json, os, sys, time
from collections import defaultdict
from pathlib import Path
os.environ["XFORMERS_DISABLED"]="1"

def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1048576),b""): h.update(b)
    return h.hexdigest()

def shift_tensor(x,dx,dy):
    import torch.nn.functional as F
    # Positive shift: output[y,x] = input[y-dy,x-dx], reflect boundary.
    return F.pad(x.unsqueeze(0),(dx,0,dy,0),mode="reflect")[0,:,:x.shape[-2],:x.shape[-1]]

def aligned(feat,gh,gw,dx,dy):
    import numpy as np
    import torch
    import torch.nn.functional as F
    y,x=torch.meshgrid(torch.arange(gh,dtype=torch.float32),torch.arange(gw,dtype=torch.float32),indexing="ij")
    sx=x+dx/14.; sy=y+dy/14.
    valid=(sx<=gw-1)&(sy<=gh-1)&(sx>=0)&(sy>=0)
    grid=torch.stack(((sx+.5)*2/gw-1,(sy+.5)*2/gh-1),dim=-1)[None]
    a=torch.from_numpy(np.asarray(feat,dtype=np.float32)).reshape(gh,gw,-1).permute(2,0,1)[None]
    out=F.grid_sample(a,grid,mode="bilinear",padding_mode="zeros",align_corners=False)[0].permute(1,2,0).reshape(gh*gw,-1).numpy()
    return out,valid.reshape(-1).numpy()

def half_shift(i,gh,gw):
    return ((i//gw+gh//2)%gh)*gw+(i%gw+gw//2)%gw

def self_test():
    import numpy as np, torch
    x=torch.arange(5*6,dtype=torch.float32).reshape(1,5,6)
    s=shift_tensor(x,1,1)
    assert s[0,2,2]==x[0,1,1] and s[0,0,0]==x[0,1,1]
    f=np.arange(12,dtype=np.float32).reshape(12,1)
    a,m=aligned(f,3,4,7,7)
    assert abs(a[0,0]-2.5)<1e-5 and m.sum()==6 and not m.reshape(3,4)[-1].any()
    assert np.array_equal(half_shift(np.arange(6),2,3),[4,5,3,1,2,0])
    # Zero-offset alignment preserves non-square, unit normalized token grids.
    rng=np.random.default_rng(20261027)
    for gh,gw in [(32,48),(48,32)]:
        f=rng.normal(size=(gh*gw,8)).astype(np.float32)
        f/=np.linalg.norm(f,axis=1,keepdims=True)
        identity,valid=aligned(f,gh,gw,0,0)
        assert valid.all() and np.max(np.abs(identity-f))<1e-5
        _,support=aligned(f,gh,gw,7,7)
        allowed=np.flatnonzero(support); h,w=gh-1,gw-1
        assert len(allowed)==h*w and np.all(allowed//gw<gh-1) and np.all(allowed%gw<gw-1)
        j=np.arange(h*w); wrong=((j//w+h//2)%h)*w+(j%w+w//2)%w
        assert np.array_equal(np.sort(wrong),j) and np.all(support[allowed[wrong]])
    # Identical paired phase responses cancel despite nonzero query drift.
    q0=np.array([[1.,0.],[0.,1.]])
    qv=np.array([[[.8,.6],[.6,.8]],[[.6,.8],[.8,.6]],[[0.,1.],[1.,0.]]])
    qdelta=qv-q0[None]; rdelta=qv-q0[None]
    assert np.all(np.mean(np.sum((qdelta-rdelta)**2,axis=2),axis=0)==0)
    assert np.all(np.mean(np.sum(qdelta**2,axis=2),axis=0)>0)
    print("PASS shift, alignment, support, mismatch and phase residual; no model")

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--protocol"); ap.add_argument("--output"); ap.add_argument("--device"); ap.add_argument("--self-test",action="store_true"); a=ap.parse_args()
    if a.self_test: self_test(); return
    if not a.protocol or not a.output or not a.device: ap.error("--protocol --output --device required")
    pp=Path(a.protocol); p=json.loads(pp.read_text()); out=Path(a.output)
    if out.exists(): raise ValueError("OUTPUT_ALREADY_EXISTS")
    if p["status"]!="FROZEN" or sha(__file__)!=p["script_sha256"]: raise ValueError("PROTOCOL_OR_SCRIPT_MISMATCH")
    for k,v in p["sources"].items():
        if sha(v["path"])!=v["sha256"]: raise ValueError("SOURCE_HASH_MISMATCH: "+k)
    import numpy as np, torch, cv2, faiss
    from PIL import Image
    from torchvision import transforms
    from sklearn.metrics import roc_auc_score,average_precision_score
    torch.set_num_threads(2); faiss.omp_set_num_threads(2)
    normal=json.loads(Path(p['sources']['normal_protocol']['path']).read_text())
    if normal['status']!='FROZEN': raise ValueError('NORMAL_PROTOCOL_NOT_FROZEN')
    for k,v in normal['sources'].items():
        if sha(v['path'])!=v['sha256']: raise ValueError('NORMAL_SOURCE_HASH_MISMATCH: '+k)
    def read_normal(name): return json.loads(Path(normal['sources'][name]['path']).read_text())
    selection=read_normal('selection'); records=read_normal('interventions'); prepared=read_normal('prepared_files')
    if prepared['selection_sha256']!=normal['sources']['selection']['sha256']: raise ValueError('PREPARED_SELECTION_MISMATCH')
    classes=['capsules','cashew','macaroni1','pcb1']; seeds=[17,29,43]
    if normal['classes']!=classes or normal['seeds']!=seeds or normal['split']!='sha256_path_utf8_hex_ascending_first16_fit_last16_cal': raise ValueError('UNEXPECTED_COHORT')
    roles={}; labels={}; refs={}; sample_index=defaultdict(list)
    for x in selection['samples']: sample_index[x['image']].append(x)
    for c in classes:
        spec=selection['classes'][c]; cal=spec['calibration']; qn=spec['queries']['normal']; qa=spec['queries']['anomaly']
        if len(cal)!=32 or len(qn)!=12 or len(qa)!=12 or len(set(cal+qn+qa))!=56: raise ValueError('INVALID_ROLES')
        ordered=sorted(cal,key=lambda x:hashlib.sha256(x.encode()).hexdigest())
        for role,paths,label,source_role in [('fit',ordered[:16],'normal','calibration'),('cal',ordered[16:],'normal','calibration'),('query',qn,'normal','development_query'),('query',qa,'anomaly','development_query')]:
            for path in paths:
                entries=sample_index[path]
                if len(entries)!=1 or entries[0]['class_name']!=c or entries[0]['label']!=label or entries[0]['role']!=source_role or ('/Normal/' if label=='normal' else '/Anomaly/') not in path: raise ValueError('IDENTITY_MISMATCH')
                roles[c,path]=role; labels[c,path]=label
        for seed in seeds:
            r=spec['references'][str(seed)]['4']
            if len(r)!=4 or len(set(r))!=4 or set(r)&set(cal+qn+qa): raise ValueError('INVALID_REFS')
            for path in r:
                e=sample_index[path]
                if len(e)!=1 or e[0]['class_name']!=c or e[0]['label']!='normal' or e[0]['role']!='reference' or '/Normal/' not in path: raise ValueError('REFERENCE_IDENTITY_MISMATCH')
            refs[c,seed]=r
    matched={}
    for r in records:
        key=(r['class'],r['seed'],r['image']); c,seed,path=key
        if (c,path) not in roles or seed not in seeds: continue
        if key in matched: raise ValueError('DUPLICATE_MATCH')
        expected='calibration' if roles[c,path] in ('fit','cal') else 'development_query'
        if r['role']!=expected or r['reference_image'] not in refs[c,seed]: raise ValueError('MATCH_ROLE_OR_REFERENCE_MISMATCH')
        matched[key]=r
    if len(matched)!=672: raise ValueError('MISSING_MATCHES')
    paths={k[2] for k in matched}|{r['reference_image'] for r in matched.values()}
    manifest={}
    for x in prepared['files']:
        rel=x['source_path']
        if rel not in paths: continue
        if rel in manifest or x['local_path']!='data/visa_p1/raw/'+rel: raise ValueError('INVALID_PREPARED')
        manifest[rel]=x
    if set(manifest)!=paths: raise ValueError('MISSING_PREPARED')
    root=Path(normal['data_root']).resolve(); hashes={}
    for rel in sorted(paths):
        path=(root/rel).resolve(); item=manifest[rel]
        if root not in path.parents or not path.is_file() or path.stat().st_size!=item['bytes']: raise ValueError('IMAGE_PATH_OR_SIZE_MISMATCH: '+rel)
        hashes[rel]=sha(path)
        if hashes[rel]!=item['sha256']: raise ValueError('IMAGE_HASH_MISMATCH: '+rel)
    if len(set(hashes.values()))!=len(hashes): raise ValueError('DUPLICATE_IMAGE_BYTES')
    source_root=Path(p['encoder_source_root']).resolve()
    runner=Path(normal['sources']['frozen_runner']['path']).resolve()
    if runner!=source_root/'scripts/p1/run_rotref_minimal.py': raise ValueError('ENCODER_ROOT_MISMATCH')
    if Path(normal['sources']['preprocess_wrapper']['path']).resolve()!=source_root/'third_party/AnomalyDINO/src/backbones.py': raise ValueError('WRAPPER_MISMATCH')
    if Path(normal['sources']['checkpoint']['path']).resolve()!=(source_root/'weights/dinov2_vits14_pretrain.pth').resolve(): raise ValueError('CHECKPOINT_MISMATCH')
    for name,relative in [('common','scripts/p1/common.py'),('trace_core','scripts/p1/trace_core.py'),('asset_pins','research/outputs/p1_cpu_prep/asset_pins.json')]:
        if Path(p['sources'][name]['path']).resolve()!=source_root/relative: raise ValueError('PINNED_SOURCE_PATH_MISMATCH: '+name)
    sys.path.insert(0,str(source_root/'scripts/p1'))
    import common
    if Path(common.ROOT).resolve()!=source_root: raise ValueError('COMMON_ROOT_MISMATCH')
    spec=importlib.util.spec_from_file_location('frozen_rotref_runner',runner)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module); module.verify_transferred_pins()
    from trace_core import normalize_features, nearest, official_image_score
    if not a.device.startswith('cuda:') or not torch.cuda.is_available(): raise ValueError('CUDA_DEVICE_REQUIRED')
    if p['forward_cap']!=1084: raise ValueError('FORWARD_CAP_MISMATCH')
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(min(p['gpu_memory_cap_bytes']/torch.cuda.get_device_properties(a.device).total_memory,1.),a.device)
    torch.cuda.reset_peak_memory_stats(a.device)
    start=time.monotonic(); count=0
    model=module.load_frozen_model(a.device,{'smaller_edge':448})
    out.mkdir(parents=True,exist_ok=False); (out/'features').mkdir()
    cache={}; mask_seeds={}; features_manifest=[]; preprocess_parity=[]
    official=transforms.Compose([transforms.Resize(448,interpolation=transforms.InterpolationMode.BICUBIC,antialias=True),transforms.ToTensor(),transforms.Normalize((.485,.456,.406),(.229,.224,.225))])
    offsets=[(0,0),(7,0),(0,7),(7,7)]
    def image(path):
        nonlocal count
        if path not in cache:
            if count+4>p['forward_cap'] or time.monotonic()-start>p['wall_seconds_cap']: raise ValueError('RESOURCE_CAP')
            bgr=cv2.imread(str(root/path),cv2.IMREAD_COLOR)
            if bgr is None: raise ValueError('DECODE_FAILED')
            rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
            if [rgb.shape[1],rgb.shape[0]]!=manifest[path]['size_wh']: raise ValueError('IMAGE_DIMENSION_MISMATCH')
            tensor,grid=model.prepare_image(rgb); gh,gw=map(int,grid)
            if list(tensor.shape[-2:])!=[gh*14,gw*14]: raise ValueError('WRAPPER_GEOMETRY_MISMATCH')
            if len(preprocess_parity)<4:
                expected=official(Image.fromarray(rgb))[:,:gh*14,:gw*14].numpy()
                err=float(np.max(np.abs(expected-tensor.cpu().numpy())))
                if err>1e-6: raise ValueError('PREPROCESS_PARITY_FAIL')
                preprocess_parity.append({'image':path,'max_abs':err})
            features=[]; raw_phase0=None
            for dx,dy in offsets:
                shifted=shift_tensor(tensor,dx,dy) if (dx or dy) else tensor
                f=model.extract_features(shifted); count+=1
                if len(f)!=gh*gw: raise ValueError('FEATURE_GEOMETRY_MISMATCH')
                if raw_phase0 is None: raw_phase0=f
                features.append(normalize_features(f))
                if torch.cuda.max_memory_allocated(a.device)>p['gpu_memory_cap_bytes'] or time.monotonic()-start>p['wall_seconds_cap']: raise ValueError('RESOURCE_CAP')
            mask_seed=int(hashlib.sha256((str(p['mask_base_seed'])+'|'+path).encode()).hexdigest()[:8],16)
            np.random.seed(mask_seed); mask_seeds[path]=mask_seed
            keep=np.asarray(model.compute_background_mask(raw_phase0,(gh,gw),threshold=10,masking_type=True),dtype=bool).reshape(-1)
            features=np.stack(features).astype(np.float32)
            fid=hashlib.sha256(path.encode()).hexdigest(); fpath=out/'features'/(fid+'.npz')
            np.savez_compressed(fpath,features=features,grid=np.array([gh,gw],dtype=np.int32),keep=keep)
            features_manifest.append({'image':path,'file':str(fpath.relative_to(out)),'sha256':sha(fpath),'shape':list(features.shape),'grid':[gh,gw]})
            aligned_views=[]; common_support=np.ones(gh*gw,bool)
            for f,(dx,dy) in zip(features,offsets):
                av,support=aligned(f,gh,gw,dx,dy); av=av / np.maximum(np.linalg.norm(av,axis=1,keepdims=True),1e-12); aligned_views.append(av); common_support &= support
            cache[path]={'features':features,'aligned':np.stack(aligned_views),'support':common_support,'keep':keep,'grid':[gh,gw]}
            if count%64==0: print(f'PROGRESS forwards={count}/1084 elapsed={time.monotonic()-start:.1f}s',flush=True)
        return cache[path]
    if len(paths)!=271: raise ValueError('UNEXPECTED_UNIQUE_IMAGE_COUNT')
    # Every view is saved before scoring; raw features and source identity remain auditable.
    for path in sorted(paths): image(path)
    oldrows=json.loads(Path(p['sources']['old_raw']['path']).read_text())
    oldindex={(r['class'],r['seed'],r['image']):r for r in oldrows}
    if len(oldindex)!=672: raise ValueError('OLD_ROWS_INVALID')
    oldgrids=np.load(p['sources']['old_grids']['path'])
    tta={}
    for r in json.loads(Path(p['sources']['tta_scores']['path']).read_text()):
        if r['arm']=='rotation' and r['k']==4:
            key=(r['class_name'],r['seed'],r['image'])
            if key in matched:
                if key in tta: raise ValueError('TTA_DUPLICATE')
                tta[key]=float(r['score'])
    if set(tta)!=set(matched): raise ValueError('TTA_KEY_MISMATCH')
    raw=[]; arrays={}; banks={}; parity=[]; bank_comparison=[]
    def pool(x,keep):
        x=np.where(keep,x,0.).astype(np.float64); n=int(len(x)*.01)
        return float(x.max() if n==0 else np.sort(x)[-n:].mean())
    for key in sorted(matched):
        c,seed,path=key; q=image(path); bk=(c,seed)
        if bk not in banks:
            blocks=[]; views=[[] for _ in offsets]; offset=0
            for refpath in refs[bk]:
                ref=image(refpath); gh,gw=ref['grid']; valid=np.flatnonzero(ref['support']); n=len(valid)
                if n!=(gh-1)*(gw-1): raise ValueError('REFERENCE_SUPPORT_UNEXPECTED')
                blocks.append({'path':refpath,'offset':offset,'count':n,'grid':[gh,gw]}); offset+=n
                for v in range(4): views[v].append(ref['aligned'][v,valid])
            banks[bk]=(blocks,[np.concatenate(v).astype(np.float32) for v in views])
        blocks,bank=banks[bk]; distance,index=nearest(bank[0],q['aligned'][0]); n=len(index)
        source=np.empty(n,np.int16); local=np.empty(n,np.int32); second_index=np.empty(n,np.int32); second_dist=np.full(n,np.inf,np.float32)
        for si,b in enumerate(blocks):
            select=(index>=b['offset'])&(index<b['offset']+b['count']); source[select]=si; local[select]=index[select]-b['offset']
        for si,b in enumerate(blocks):
            d,ix=nearest(bank[0][b['offset']:b['offset']+b['count']],q['aligned'][0])
            update=(source!=si)&(d<second_dist); second_dist[update]=d[update]; second_index[update]=ix[update]+b['offset']
        if np.any(~np.isfinite(second_dist)): raise ValueError('SECOND_SOURCE_INVALID')
        wrong=np.empty(n,np.int32)
        for si,b in enumerate(blocks):
            select=source==si; gh,gw=b['grid']; h,w=gh-1,gw-1; k=local[select]
            wrong[select]=b['offset']+((k//w+h//2)%h)*w+((k%w+w//2)%w)
        qdelta=q['aligned'][1:]-q['aligned'][0][None]
        refdelta=np.stack([bank[v][index]-bank[0][index] for v in range(1,4)])
        bdelta=np.stack([bank[v][second_index]-bank[0][second_index] for v in range(1,4)])
        wrongdelta=np.stack([bank[v][wrong]-bank[0][wrong] for v in range(1,4)])
        maps={'matched':np.mean(np.sum((qdelta-refdelta)**2,axis=2),axis=0),
              'querydrift':np.mean(np.sum(qdelta**2,axis=2),axis=0),
              'wronghalf':np.mean(np.sum((qdelta-wrongdelta)**2,axis=2),axis=0),
              'secondsource':np.mean(np.sum((qdelta-bdelta)**2,axis=2),axis=0),
              'phase0':distance}
        rematch=[]
        for v in range(4): rematch.append(nearest(bank[v],q['aligned'][v])[0])
        maps['rematchmean']=np.mean(rematch,axis=0)
        maps['fixedmean']=np.mean([np.sum((q['aligned'][v]-bank[v][index])**2,axis=1)*.5 for v in range(4)],axis=0)
        keep=q['keep']&q['support']; rid=f'r{len(raw):04d}'
        if not np.any(keep): raise ValueError('EMPTY_COMMON_FOREGROUND')
        old=oldindex[key]; oldid=old['id']; olddist=oldgrids[oldid+'_distance']; oldkeep=oldgrids[oldid+'_keep']
        if len(olddist)!=n or not np.array_equal(oldkeep,q['keep']): raise ValueError('OLD_PHASE0_KEEP_PARITY_FAIL')
        oldnn=oldgrids[oldid+'_nn_index']; oldblocks=old['bank_blocks']; old_source=np.empty(n,np.int16); oldlocal=np.empty(n,np.int32)
        for si,b in enumerate(oldblocks):
            sel=(oldnn>=b['offset'])&(oldnn<b['offset']+b['count']); old_source[sel]=si; oldlocal[sel]=oldnn[sel]-b['offset']
        current_token=np.empty(n,np.int32)
        for si,b in enumerate(blocks):
            sel=source==si; w=b['grid'][1]-1; current_token[sel]=(local[sel]//w)*b['grid'][1]+local[sel]%w
        sample=np.linspace(0,n-1,min(32,n),dtype=int)
        torchbank=torch.from_numpy(bank[0]).to(a.device); tq=torch.from_numpy(q['aligned'][0,sample]).to(a.device)
        d=(tq*tq).sum(1,keepdim=True)+(torchbank*torchbank).sum(1)[None,:]-2*torch.mm(tq,torchbank.T)
        dv,ix=torch.min(torch.clamp_min(d,0),dim=1); gd=(dv*.5).cpu().numpy(); gi=ix.cpu().numpy(); del torchbank,tq,d
        err=float(np.max(np.abs(gd-distance[sample]))); mismatches=int(np.sum(gi!=index[sample]))
        if err>2e-5: raise ValueError('FAISS_PARITY_FAIL')
        parity.append({'id':rid,'samples':len(sample),'max_abs':err,'index_mismatches':mismatches})
        bank_comparison.append({'id':rid,'old_foreground_count':int(q['keep'].sum()),'common_foreground_count':int(keep.sum()),'old_bank_count':sum(b['count'] for b in oldblocks),'new_bank_count':sum(b['count'] for b in blocks),'source_or_token_changed':int(np.sum((old_source!=source)|(oldlocal!=current_token))),'distance_max_abs':float(np.max(np.abs(olddist-distance)))})
        arrays[rid+'_index']=index.astype(np.int32); arrays[rid+'_source']=source; arrays[rid+'_second_index']=second_index; arrays[rid+'_wrong_index']=wrong
        arrays[rid+'_gap']=(second_dist-distance).astype(np.float32); arrays[rid+'_keep']=q['keep']; arrays[rid+'_common']=q['support']; arrays[rid+'_score_keep']=keep
        for k,v in maps.items(): arrays[rid+'_'+k]=np.asarray(v,dtype=np.float32)
        raw.append({'id':rid,'class':c,'seed':seed,'image':path,'role':roles[c,path],'grid':q['grid'],'bank_blocks':blocks,'tta':tta[key],**{k:pool(v,keep) for k,v in maps.items()}})
        if len(raw)%32==0: print(f'PROGRESS rows={len(raw)}/672',flush=True)
    if count!=1084 or len(raw)!=672: raise ValueError('COUNT_MISMATCH')
    auxiliary=['matched','querydrift','wronghalf','secondsource','rematchmean','fixedmean']
    arms=['tta_only','phase0','tta_phase0','matched_only']+['tta_'+x for x in auxiliary]+['rematchmean_only','fixedmean_only']
    output=[]; params=[]
    for c in classes:
        for seed in seeds:
            group=[r for r in raw if r['class']==c and r['seed']==seed]
            fit=[r for r in group if r['role']=='fit']; cal=[r for r in group if r['role']=='cal']; query=[r for r in group if r['role']=='query']
            if (len(fit),len(cal),len(query))!=(16,16,24): raise ValueError('BAD_ROLE_COUNTS')
            norm={}
            for k in ['tta','phase0']+auxiliary:
                vals=np.array([r[k] for r in fit]); med=float(np.median(vals)); iqr=float(np.percentile(vals,75)-np.percentile(vals,25))
                if not np.isfinite(iqr) or iqr<=0: raise ValueError('ZERO_OR_NONFINITE_IQR: '+k)
                norm[k]={'median':med,'iqr':iqr}
            def score(r,arm):
                z=lambda k:(r[k]-norm[k]['median'])/norm[k]['iqr']
                if arm=='tta_only': return z('tta')
                if arm=='phase0': return z('phase0')
                if arm.endswith('_only'): return z(arm[:-5])
                return max(z('tta'),z(arm[4:]))
            thresholds={arm:max(score(r,arm) for r in cal) for arm in arms}
            params.append({'class':c,'seed':seed,'normalization':norm,'thresholds':thresholds,'fit_count':16,'cal_count':16})
            for r in group:
                for arm in arms:
                    output.append({'class':c,'seed':seed,'image':r['image'],'role':r['role'],'arm':arm,'score':score(r,arm),'threshold':thresholds[arm]})
    def save(name,obj): (out/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(out/'grids.npz',**arrays)
    for name,obj in [('features_manifest.json',features_manifest),('raw_aux.json',raw),('normalization.json',params),('scores.json',output),('bank_comparison.json',bank_comparison)]: save(name,obj)
    sealed=['features_manifest.json','grids.npz','raw_aux.json','normalization.json','scores.json','bank_comparison.json']
    seal={'files':{name:sha(out/name) for name in sealed},'protocol_sha256':sha(pp),'script_sha256':sha(__file__)}
    save('score_seal.json',seal)
    metrics=[]; transitions=[]
    for c in classes:
        for seed in seeds:
            group=[r for r in raw if r['class']==c and r['seed']==seed and r['role']=='query']
            idx={(r['image'],r['arm']):r for r in output if r['class']==c and r['seed']==seed and r['role']=='query'}
            y=[int(labels[c,r['image']]=='anomaly') for r in group]
            if len(y)!=24 or sum(y)!=12: raise ValueError('BAD_QUERY_LABEL_COUNT')
            pred={}
            for arm in arms:
                values=[idx[r['image'],arm]['score'] for r in group]
                pred[arm]=[idx[r['image'],arm]['score']>idx[r['image'],arm]['threshold'] for r in group]
                fp=sum(z and not yy for z,yy in zip(pred[arm],y)); fn=sum(not z and yy for z,yy in zip(pred[arm],y))
                metrics.append({'class':c,'seed':seed,'arm':arm,'auroc':float(roc_auc_score(y,values)),'average_precision':float(average_precision_score(y,values)),'fp':int(fp),'fn':int(fn)})
            for arm in arms[1:]:
                for label in [0,1]:
                    for baseline in [False,True]:
                        for current in [False,True]:
                            transitions.append({'class':c,'seed':seed,'arm':arm,'label':label,'tta_positive':baseline,'arm_positive':current,'count':sum(yy==label and b==baseline and z==current for yy,b,z in zip(y,pred['tta_only'],pred[arm]))})
    save('evaluation_labels.json',[{'class':c,'image':path,'label':label} for (c,path),label in sorted(labels.items()) if roles[c,path]=='query'])
    save('metrics.json',metrics); save('transitions.json',transitions)
    save('receipt.json',{'status':'COMPLETE_DEVELOPMENT_ONLY','protocol_sha256':sha(pp),'script_sha256':sha(__file__),'model_forwards':count,'training_updates':0,'gt_masks_read':0,'image_hashes':hashes,'mask_seeds':mask_seeds,'sampled_faiss_gpu_parity':parity,'preprocess_parity':preprocess_parity,'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated(a.device),'elapsed_seconds':time.monotonic()-start,'score_seal_sha256':sha(out/'score_seal.json'),'limitations':'Previously exposed development images; query labels were read for role eligibility, never fitting or selecting, performance computed after score seal. No GT mask files opened. TTA uses prior different bank and support and incurs prior compute; not same-support TTA. Reflect padded half-patch translations conflate phase, context and padding. Matched and shifted anchors never reselected across views; shift is within valid grid only.'})

if __name__=='__main__': main()
