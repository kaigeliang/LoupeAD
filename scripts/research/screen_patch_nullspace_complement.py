"""Frozen development-only image-score complement screen; 271 GPU model forwards; no training."""
import argparse, hashlib, json, os, sys, time, importlib.util
from collections import Counter, defaultdict
from pathlib import Path
os.environ['XFORMERS_DISABLED'] = '1'

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1048576),b''): h.update(block)
    return h.hexdigest()

def unfold_chw(arr, gh, gw):
    return arr.reshape(3,gh,14,gw,14).transpose(1,3,0,2,4).reshape(-1,588)

def half_shift(local, gh, gw):
    return ((local//gw+gh//2)%gh)*gw+((local%gw+gw//2)%gw)

def fuse(tta, auxiliary):
    return max(tta,auxiliary)

def readout(x,keep):
    import numpy as np
    z=np.where(keep,x,0.).astype(np.float64); n=int(len(z)*.01)
    return float(np.max(z) if n==0 else np.mean(np.sort(z)[::-1][:n]))

def self_test():
    import numpy as np, faiss
    from sklearn.metrics import roc_auc_score, average_precision_score
    bank=np.array([[1,0],[0,1],[-1,0],[0,-1],[.6,.8],[.8,.6]],dtype=np.float32)
    query=np.array([[1,0],[0,-1],[.8,.6]],dtype=np.float32)
    index=faiss.IndexFlatL2(2); index.add(bank); d,ix=index.search(query,1)
    brute=((query[:,None,:]-bank[None,:,:])**2).sum(axis=2)
    assert np.array_equal(ix[:,0],brute.argmin(axis=1)) and np.allclose(d[:,0],brute.min(axis=1))
    arr=np.arange(3*28*42).reshape(3,28,42); patches=unfold_chw(arr,2,3)
    assert np.array_equal(patches[5],arr[:,14:28,28:42].reshape(-1))
    assert np.array_equal(half_shift(np.arange(6),2,3),[4,5,3,1,2,0])
    v=np.arange(200,dtype=float); keep=np.ones(200,bool); keep[-1]=False
    assert readout(v,keep)==197.5 and readout(np.array([2.,9.]),[True,False])==2.
    x=np.arange(588,dtype=float); assert abs(x@x-(x[:384]@x[:384]+x[384:]@x[384:]))<1e-5
    assert fuse(-2.,3.)==3.
    for y,v,a,b in [([0,1],[0,1],1.,1.),([0,1],[1,0],0.,.5),([0,1],[1,1],.5,.5)]:
        assert roc_auc_score(y,v)==a and average_precision_score(y,v)==b
    print('PASS synthetic helpers and metrics; no model or scientific performance')

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--protocol'); ap.add_argument('--output'); ap.add_argument('--device'); ap.add_argument('--self-test',action='store_true')
    a=ap.parse_args()
    if a.self_test: self_test(); return
    if not a.protocol or not a.output or not a.device: ap.error('--protocol, --output and --device are required')
    pp=Path(a.protocol); p=json.loads(pp.read_text()); out=Path(a.output)
    if out.exists(): raise ValueError('OUTPUT_ALREADY_EXISTS')
    if p['status']!='FROZEN' or sha(__file__)!=p['script_sha256']: raise ValueError('PROTOCOL_OR_SCRIPT_MISMATCH')
    for k,v in p['sources'].items():
        if sha(v['path'])!=v['sha256']: raise ValueError('SOURCE_HASH_MISMATCH: '+k)
    import numpy as np
    import torch, cv2, PIL, torchvision, sklearn, faiss
    from PIL import Image
    from torchvision import transforms
    from sklearn.metrics import roc_auc_score, average_precision_score
    torch.set_num_threads(1)
    # Known values include a tied pair: AP uses threshold-grouped precision.
    for labels, values, auc, apval in [([0,1],[0,1],1.,1.),([0,1],[1,0],0.,.5),([0,1],[1,1],.5,.5)]:
        if abs(roc_auc_score(labels,values)-auc)>1e-12 or abs(average_precision_score(labels,values)-apval)>1e-12: raise ValueError('METRIC_SELF_TEST_FAILED')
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
    state=torch.load(normal['sources']['checkpoint']['path'],map_location='cpu',weights_only=True)
    w=state['patch_embed.proj.weight'].detach().cpu().numpy().reshape(384,588).astype(np.float64)
    _,singular,vt=np.linalg.svd(w,full_matrices=True); rank=int((singular>normal['svd_tolerance']).sum())
    if rank!=384 or np.linalg.norm(w@vt[rank:].T)>normal['max_wp_null_norm']: raise ValueError('MATH_GATE_FAILED')
    null=vt[rank:]; row=vt[:rank]; rng=np.random.default_rng(normal['random_seed'])
    rand=np.linalg.qr(rng.standard_normal((588,204)))[0].T
    row_control=np.linalg.qr(rng.standard_normal((384,204)))[0].T @ row
    resize=transforms.Resize(448,interpolation=transforms.InterpolationMode.BICUBIC,antialias=True)
    official=transforms.Compose([resize,transforms.ToTensor(),transforms.Normalize((.485,.456,.406),(.229,.224,.225))])
    mean=np.array([.485,.456,.406],dtype=np.float32)[:,None,None]; std=np.array([.229,.224,.225],dtype=np.float32)[:,None,None]
    # Frozen runner imports its own common module; bind and verify its ROOT explicitly.
    source_root=Path(p['encoder_source_root']).resolve()
    runner=Path(normal['sources']['frozen_runner']['path']).resolve()
    wrapper=Path(normal['sources']['preprocess_wrapper']['path']).resolve()
    if runner!=source_root/'scripts/p1/run_rotref_minimal.py' or wrapper!=source_root/'third_party/AnomalyDINO/src/backbones.py': raise ValueError('ENCODER_ROOT_MISMATCH')
    if Path(normal['sources']['checkpoint']['path']).resolve()!=(source_root/'weights/dinov2_vits14_pretrain.pth').resolve(): raise ValueError('ENCODER_CHECKPOINT_ROOT_MISMATCH')
    for name,relative in [('common','scripts/p1/common.py'),('trace_core','scripts/p1/trace_core.py'),('asset_pins','research/outputs/p1_cpu_prep/asset_pins.json')]:
        if Path(p['sources'][name]['path']).resolve()!=(source_root/relative).resolve(): raise ValueError('PINNED_SOURCE_PATH_MISMATCH: '+name)
    sys.path.insert(0,str(source_root/'scripts/p1'))
    import common
    if Path(common.ROOT).resolve()!=source_root: raise ValueError('COMMON_ROOT_MISMATCH')
    spec=importlib.util.spec_from_file_location('frozen_rotref_runner',runner)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    # Verify all DINO/AnomalyDINO files in the pinned producer manifest before import.
    module.verify_transferred_pins()
    from trace_core import normalize_features, nearest, official_image_score
    if not a.device.startswith('cuda:') or not torch.cuda.is_available(): raise ValueError('CUDA_DEVICE_REQUIRED')
    if p['forward_cap']!=271 or p['wall_seconds_cap']!=1200 or p['gpu_memory_cap_bytes']>6*1024**3: raise ValueError('RESOURCE_PROTOCOL_MISMATCH')
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    faiss.omp_set_num_threads(1); start=time.monotonic(); count=0
    gpu_total=torch.cuda.get_device_properties(a.device).total_memory
    memory_fraction=min(p['gpu_memory_cap_bytes']/gpu_total,1.0)
    torch.cuda.set_per_process_memory_fraction(memory_fraction,a.device)
    torch.cuda.reset_peak_memory_stats(a.device)
    model=module.load_frozen_model(a.device,{'smaller_edge':448})
    if torch.cuda.max_memory_allocated(a.device)>p['gpu_memory_cap_bytes']: raise ValueError('GPU_MEMORY_CAP')
    cache={}; parity=[]; mask_seeds={}
    def image(path):
        nonlocal count
        if path not in cache:
            if count>=p['forward_cap'] or time.monotonic()-start>p['wall_seconds_cap']: raise ValueError('RESOURCE_CAP')
            bgr=cv2.imread(str(root/path),cv2.IMREAD_COLOR)
            if bgr is None: raise ValueError('DECODE_FAILED')
            rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
            if [rgb.shape[1],rgb.shape[0]]!=manifest[path]['size_wh']: raise ValueError('IMAGE_DIMENSION_MISMATCH')
            tensor,grid=model.prepare_image(rgb)
            feat=model.extract_features(tensor); count+=1
            if count%16==0: print(f'PROGRESS forwards={count}/{p["forward_cap"]} elapsed={time.monotonic()-start:.1f}s',flush=True)
            if torch.cuda.max_memory_allocated(a.device)>p['gpu_memory_cap_bytes'] or time.monotonic()-start>p['wall_seconds_cap']: raise ValueError('RESOURCE_CAP')
            gh,gw=map(int,grid); h,ww=gh*14,gw*14
            if list(tensor.shape[-2:])!=[h,ww]: raise ValueError('WRAPPER_GEOMETRY_MISMATCH')
            arr=tensor.cpu().numpy()
            patches=unfold_chw(arr,gh,gw).astype(np.float64)
            if len(feat)!=gh*gw: raise ValueError('FEATURE_GEOMETRY_MISMATCH')
            if len(parity)<4:
                ref=official(Image.fromarray(rgb))[:,:h,:ww].numpy()
                err=float(np.max(np.abs(ref[:,:14,:14]-arr[:,:14,:14])))
                if err>1e-6: raise ValueError('PREPROCESS_PARITY_FAIL')
                parity.append({'image':path,'max_abs':err})
            mask_seed=int(hashlib.sha256((str(p['mask_base_seed'])+'|'+path).encode()).hexdigest()[:8],16)
            np.random.seed(mask_seed); mask_seeds[path]=mask_seed
            keep=np.asarray(model.compute_background_mask(feat,(gh,gw),threshold=10,masking_type=True),dtype=bool).reshape(-1)
            if len(keep)!=gh*gw: raise ValueError('MASK_GEOMETRY_MISMATCH')
            cache[path]={'features':normalize_features(feat),'keep':keep,'grid':[gh,gw],
                         'null':patches@null.T,'random':patches@rand.T,'rowspace':patches@row_control.T,'rgb':patches}
        return cache[path]
    if len(paths)!=271: raise ValueError('UNEXPECTED_UNIQUE_IMAGE_COUNT')
    tta={}
    for r in json.loads(Path(p['sources']['tta_scores']['path']).read_text()):
        if r['arm']!='rotation' or r['k']!=4: continue
        key=(r['class_name'],r['seed'],r['image'])
        if key not in matched: continue
        if key in tta or r['role']!=('calibration' if roles[key[0],key[2]] in ('fit','cal') else 'development_query'): raise ValueError('TTA_DUPLICATE_OR_ROLE')
        if not np.isfinite(r['score']): raise ValueError('TTA_NONFINITE')
        tta[key]=float(r['score'])
    if set(tta)!=set(matched): raise ValueError('TTA_KEY_MISMATCH')
    old=json.loads(Path(p['sources']['normal_records']['path']).read_text())
    oldidx={(r['class'],r['seed'],r['image']):r for r in old if r['variant']=='original'}
    if len(oldidx)!=528: raise ValueError('NORMAL_PARITY_INPUT_COUNT')
    raw=[]; arrays={}; nn_parity=[]; old_anchor_checks=[]; banks={}
    for key,r in sorted(matched.items()):
        c,seed,path=key; q=image(path); bankkey=(c,seed)
        if bankkey not in banks:
            blocks=[]; offset=0
            for refpath in refs[bankkey]:
                ref=image(refpath); n=len(ref['features'])
                blocks.append({'path':refpath,'offset':offset,'count':n,'grid':ref['grid']}); offset+=n
            banks[bankkey]=(blocks,np.concatenate([image(x['path'])['features'] for x in blocks]))
        blocks,bank=banks[bankkey]
        distance,index=nearest(bank,q['features'])
        if not any(x['class']==c and x['seed']==seed for x in nn_parity):
            sample=np.linspace(0,len(index)-1,min(32,len(index)),dtype=int)
            bankgpu=torch.from_numpy(bank).to(a.device); tq=torch.from_numpy(q['features'][sample]).to(a.device)
            d=(tq*tq).sum(1,keepdim=True)+(bankgpu*bankgpu).sum(1)[None,:]-2*torch.mm(tq,bankgpu.T)
            dv,gi=torch.min(torch.clamp_min(d,0),dim=1); gd=(dv*.5).cpu().numpy(); gi=gi.cpu().numpy(); del bankgpu,tq,d
            err=float(np.max(np.abs(gd-distance[sample])))
            if err>2e-5: raise ValueError('FAISS_PARITY_FAIL')
            impacts=[]
            for qi,canonical,alternative in zip(sample,index[sample],gi):
                if canonical==alternative: continue
                anchors=[]
                for ix in [canonical,alternative]:
                    block=next(b for b in blocks if b['offset']<=ix<b['offset']+b['count'])
                    anchors.append(image(block['path'])['null'][ix-block['offset']])
                impacts.append(abs(float(np.linalg.norm(q['null'][qi]-anchors[0])/np.sqrt(204))-float(np.linalg.norm(q['null'][qi]-anchors[1])/np.sqrt(204))))
            nn_parity.append({'class':c,'seed':seed,'image':path,'samples':len(sample),'max_abs':err,'index_mismatches':len(impacts),'max_null_anchor_score_difference':max(impacts,default=0.)})
        vals={k:np.empty(len(index),dtype=np.float64) for k in ['null','random','rowspace','rgb','wrong_null']}
        for block in blocks:
            mask=(index>=block['offset']) & (index<block['offset']+block['count'])
            local=index[mask]-block['offset']; ref=image(block['path']); gh,gw=ref['grid']
            for k in ['null','random','rowspace','rgb']:
                d=q[k][mask]-ref[k][local]; vals[k][mask]=np.linalg.norm(d,axis=1)/np.sqrt(d.shape[1])
            wrong=half_shift(local,gh,gw)
            vals['wrong_null'][mask]=np.linalg.norm(q['null'][mask]-ref['null'][wrong],axis=1)/np.sqrt(204)
        rid=f'r{len(raw):04d}'; arrays[rid+'_nn_index']=index.astype(np.int32); arrays[rid+'_distance']=distance.astype(np.float32); arrays[rid+'_keep']=q['keep']
        for k,v in vals.items(): arrays[rid+'_'+k]=v
        result={k:readout(v,q['keep']) for k,v in vals.items()}
        if any(result[k]!=official_image_score(v,q['keep']) for k,v in vals.items()): raise ValueError('READOUT_PARITY_FAIL')
        # For the old cached anchor, compare the producer's scalar to the same independently projected patch.
        if len(old_anchor_checks)<8 and key in oldidx:
            old_ref=image(r['reference_image']); qy,qx=r['query_token_yx']; ry,rx=r['reference_token_yx']
            qix=qy*q['grid'][1]+qx; rix=ry*old_ref['grid'][1]+rx
            direct=float(np.linalg.norm(q['null'][qix]-old_ref['null'][rix])/np.sqrt(204))
            old_value=oldidx[key]['scores']['null']; err=abs(direct-old_value)
            if err>1e-10: raise ValueError('OLD_ANCHOR_PARITY_FAIL')
            old_anchor_checks.append({'class':c,'seed':seed,'image':path,'null_same_anchor':direct,'old_value':old_value,'absolute_error':err})
        raw.append({'id':rid,'class':c,'seed':seed,'image':path,'role':roles[c,path], 'grid':q['grid'],'bank_blocks':blocks,'tta':tta[key],**result})
        if len(raw)%32==0: print(f'PROGRESS scored_rows={len(raw)}/672 class={c} seed={seed} elapsed={time.monotonic()-start:.1f}s',flush=True)
    if count!=271: raise ValueError('FORWARD_COUNT_MISMATCH')
    arms=['tta_only','tta_null','tta_random','tta_rowspace','tta_rgb','tta_wrong_null','null_only']; output=[]; params=[]; metrics=[]; transitions=[]
    for c in classes:
        for seed in seeds:
            group=[r for r in raw if r['class']==c and r['seed']==seed]; fit=[r for r in group if r['role']=='fit']; cal=[r for r in group if r['role']=='cal']; query=[r for r in group if r['role']=='query']
            if (len(fit),len(cal),len(query))!=(16,16,24): raise ValueError('BAD_ROLE_COUNTS')
            norm={}
            for k in ['tta','null','random','rowspace','rgb','wrong_null']:
                vals=np.array([r[k] for r in fit]); med=float(np.median(vals)); iqr=float(np.percentile(vals,75)-np.percentile(vals,25))
                if not np.isfinite(iqr) or iqr<=0: raise ValueError('ZERO_OR_NONFINITE_IQR')
                norm[k]={'median':med,'iqr':iqr}
            def score(r,arm):
                z=lambda k:(r[k]-norm[k]['median'])/norm[k]['iqr']
                if arm=='tta_only': return z('tta')
                if arm=='null_only': return z('null')
                return fuse(z('tta'),z(arm.removeprefix('tta_')))
            thresholds={arm:max(score(r,arm) for r in cal) for arm in arms}
            params.append({'class':c,'seed':seed,'normalization':norm,'thresholds':thresholds,'fit_count':16,'cal_count':16})
            for r in group:
                for arm in arms: output.append({'class':c,'seed':seed,'image':r['image'],'role':r['role'],'arm':arm,'score':score(r,arm),'threshold':thresholds[arm]})
    if len(raw)!=672 or len(output)!=4704: raise ValueError('BAD_OUTPUT_COUNTS')
    out.mkdir(parents=True,exist_ok=False)
    def save(name,obj): (out/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(out/'grids.npz',**arrays)
    for name,obj in [('raw_aux.json',raw),('normalization.json',params),('scores.json',output)]: save(name,obj)
    seal={'files':{name:sha(out/name) for name in ['grids.npz','raw_aux.json','normalization.json','scores.json']},'protocol_sha256':sha(pp),'script_sha256':sha(__file__)}
    save('score_seal.json',seal)
    # Only now join labels and compute performance from the sealed values.
    for c in classes:
        for seed in seeds:
            query=[r for r in raw if r['class']==c and r['seed']==seed and r['role']=='query']
            scoreidx={(r['image'],r['arm']):r for r in output if r['class']==c and r['seed']==seed and r['role']=='query'}
            y=[int(labels[c,r['image']]=='anomaly') for r in query]
            if sum(y)!=12: raise ValueError('BAD_QUERY_LABEL_COUNT')
            predictions={}
            for arm in arms:
                values=[scoreidx[r['image'],arm]['score'] for r in query]
                pred=[scoreidx[r['image'],arm]['score']>scoreidx[r['image'],arm]['threshold'] for r in query]; predictions[arm]=pred
                fp=sum(b and not label for b,label in zip(pred,y)); fn=sum(not b and label for b,label in zip(pred,y))
                metrics.append({'class':c,'seed':seed,'arm':arm,'auroc':float(roc_auc_score(y,values)),'average_precision':float(average_precision_score(y,values)),'fp':fp,'fn':fn,'recall':(12-fn)/12,'fpr':fp/12})
            for arm in arms[1:]:
                counts=Counter((labels[c,r['image']],bool(base),bool(cur)) for r,base,cur in zip(query,predictions['tta_only'],predictions[arm]))
                for label in ['normal','anomaly']:
                    for base in [False,True]:
                        for current in [False,True]: transitions.append({'class':c,'seed':seed,'arm':arm,'label':label,'tta_positive':base,'arm_positive':current,'count':counts[label,base,current]})
    save('evaluation_labels.json',[{'class':c,'image':path,'label':label} for (c,path),label in sorted(labels.items()) if roles[c,path]=='query'])
    save('metrics.json',metrics); save('transitions.json',transitions)
    receipt={'status':'COMPLETE_DEVELOPMENT_ONLY','protocol_sha256':sha(pp),'script_sha256':sha(__file__),'source_hashes':{k:v['sha256'] for k,v in p['sources'].items()},'normal_source_hashes':{k:v['sha256'] for k,v in normal['sources'].items()},'image_hashes':hashes,'nn_faiss_parity':nn_parity,'old_anchor_checks':old_anchor_checks,'preprocess_parity':parity,'mask_seeds':mask_seeds,'record_count':len(raw),'score_rows':len(output),'model_forwards':count,'training_updates':0,'gt_masks_read':0,'rank':rank,'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated(a.device),'gpu_allocator_fraction':memory_fraction,'gpu_total_bytes':gpu_total,'gpu_context_memory_in_allocator_cap':False,'elapsed_seconds':time.monotonic()-start,'score_seal_sha256':sha(out/'score_seal.json'),'libraries':{'numpy':np.__version__,'torch':torch.__version__,'torchvision':torchvision.__version__,'opencv':cv2.__version__,'pillow':PIL.__version__,'sklearn':sklearn.__version__},'limitations':'Development only; not independent confirmation. CPU FAISS is canonical; GPU parity is sampled, not evidence of no global ties. TTA reuses the existing eight-angle bank and four-view query costs. Auxiliary scores use identity K4 full grid and newly computed, path-seeded original-view PCA masks shared among arms; masks need not match cached TTA masks. Wrong-null shifts within the matched reference. Calibration uses 16 normals. Labels were read for eligibility but not used to fit or select parameters; performance was evaluated after score sealing. No GT masks were read.'}
    save('receipt.json',receipt)
if __name__=='__main__': main()
