"""Fixed-anchor normal-only patch nullspace diagnostic; CPU, no backbone forward."""
import argparse, hashlib, json, os, subprocess, sys, tempfile
from collections import defaultdict
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''): h.update(b)
    return h.hexdigest()

def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--protocol'); parser.add_argument('--output'); parser.add_argument('--self-test', action='store_true')
    a = parser.parse_args()
    if a.self_test:
        self_test(); return
    if not a.protocol or not a.output: parser.error('--protocol and --output are required unless --self-test is set')
    p = json.loads(Path(a.protocol).read_text()); out = Path(a.output)
    if out.exists(): raise ValueError('OUTPUT_ALREADY_EXISTS')
    if p['status'] != 'FROZEN': raise ValueError('PROTOCOL_NOT_FROZEN')
    for name, item in p['sources'].items():
        if sha(item['path']) != item['sha256']: raise ValueError('SOURCE_HASH_MISMATCH: '+name)
    if sha(__file__) != p['script_sha256']: raise ValueError('SCRIPT_HASH_MISMATCH')
    import numpy as np
    import torch, cv2, PIL, torchvision
    from PIL import Image
    from torchvision import transforms
    torch.set_num_threads(1)
    s = json.loads(Path(p['sources']['selection']['path']).read_text())
    records = json.loads(Path(p['sources']['interventions']['path']).read_text())
    classes, seeds = p['classes'], p['seeds']
    if classes != ['capsules','cashew','macaroni1','pcb1'] or seeds != [17,29,43]: raise ValueError('UNEXPECTED_COHORT')
    if p['split'] != 'sha256_path_utf8_hex_ascending_first16_fit_last16_cal': raise ValueError('BAD_SPLIT')
    roles, allowed = {}, set()
    for c in classes:
        spec = s['classes'][c]; cal = spec['calibration']; q = spec['queries']['normal']
        if len(cal)!=32 or len(set(cal))!=32 or len(q)!=12 or len(set(q))!=12 or set(cal)&set(q): raise ValueError('INVALID_NORMAL_ROLES')
        ordered=sorted(cal,key=lambda x:hashlib.sha256(x.encode()).hexdigest())
        for role, paths in [('fit',ordered[:16]),('cal',ordered[16:]),('query',q)]:
            for path in paths: roles[c,path]=role
        for seed in seeds:
            refs=spec['references'][str(seed)]['4']
            if len(refs)!=4 or len(set(refs))!=4 or set(refs)&(set(cal)|set(q)): raise ValueError('INVALID_REFS')
            for path in cal+q: allowed.add((c,seed,path))
    sample_index=defaultdict(list)
    for sample in s['samples']:
        if sample['image'] in {key[2] for key in allowed} or any(sample['image'] in s['classes'][c]['references'][str(seed)]['4'] for c in classes for seed in seeds):
            sample_index[sample['image']].append(sample)
    for c,seed,path in allowed:
        entries=sample_index[path]; expected='calibration' if roles[c,path] in ('fit','cal') else 'development_query'
        if len(entries)!=1 or entries[0]['class_name']!=c or entries[0]['label']!='normal' or entries[0]['role']!=expected or '/Normal/' not in path: raise ValueError('NORMAL_IDENTITY_MISMATCH')
    for c in classes:
        for seed in seeds:
            for path in s['classes'][c]['references'][str(seed)]['4']:
                entries=sample_index[path]
                if len(entries)!=1 or entries[0]['class_name']!=c or entries[0]['label']!='normal' or entries[0]['role']!='reference' or '/Normal/' not in path: raise ValueError('REFERENCE_IDENTITY_MISMATCH')
    matches = {}
    for r in records:
        key=(r['class'],r['seed'],r['image'])
        if key not in allowed: continue
        if key in matches: raise ValueError('DUPLICATE_MATCH')
        c,seed,path=key; role=roles[c,path]
        if r['role'] != ('calibration' if role in ('fit','cal') else 'development_query'): raise ValueError('ROLE_MISMATCH')
        if r['reference_image'] not in s['classes'][c]['references'][str(seed)]['4']: raise ValueError('REFERENCE_MISMATCH')
        matches[key]=r
    if set(matches)!=allowed or len(matches)!=528: raise ValueError('MISSING_MATCHES')
    root=Path(p['data_root']).resolve(); image_paths={x[2] for x in matches}|{r['reference_image'] for r in matches.values()}
    prepared=json.loads(Path(p['sources']['prepared_files']['path']).read_text())
    if prepared['selection_sha256'] != p['sources']['selection']['sha256']: raise ValueError('PREPARED_SELECTION_MISMATCH')
    manifest={}
    for item in prepared['files']:
        rel=item['source_path']
        if rel not in image_paths: continue
        if rel in manifest or '/Normal/' not in rel or item['local_path'] != 'data/visa_p1/raw/'+rel: raise ValueError('INVALID_PREPARED_NORMAL')
        manifest[rel]=item
    if set(manifest)!=image_paths: raise ValueError('MISSING_PREPARED_NORMAL')
    hashes={}
    for rel in sorted(image_paths):
        path=(root/rel).resolve()
        if root not in path.parents or not path.is_file(): raise ValueError('BAD_IMAGE_PATH')
        if path.stat().st_size != manifest[rel]['bytes']: raise ValueError('IMAGE_SIZE_MISMATCH: '+rel)
        hashes[rel]=sha(path)
        if hashes[rel] != manifest[rel]['sha256']: raise ValueError('IMAGE_HASH_MISMATCH: '+rel)
    hash_paths=defaultdict(set)
    for rel,digest in hashes.items(): hash_paths[digest].add(rel)
    if any(len(paths)>1 for paths in hash_paths.values()): raise ValueError('DUPLICATE_IMAGE_BYTES')
    state=torch.load(p['sources']['checkpoint']['path'],map_location='cpu',weights_only=True)
    w=state['patch_embed.proj.weight'].detach().cpu().numpy().reshape(384,588).astype(np.float64)
    _, singular, vt=np.linalg.svd(w,full_matrices=True); tol=p['svd_tolerance']; rank=int((singular>tol).sum())
    if rank!=384 or 588-rank!=204: raise ValueError('RANK_NOT_EXPECTED')
    null=vt[rank:]; row=vt[:rank]
    if np.linalg.norm(w@null.T)>p['max_wp_null_norm']: raise ValueError('MATH_GATE_FAIL')
    rng=np.random.default_rng(p['random_seed']); rand=np.linalg.qr(rng.standard_normal((588,204)))[0].T
    row_control=np.linalg.qr(rng.standard_normal((384,204)))[0].T @ row
    resize=transforms.Resize(448, interpolation=transforms.InterpolationMode.BICUBIC,antialias=True)
    mean=np.array([.485,.456,.406],dtype=np.float32)[:,None,None]; std=np.array([.229,.224,.225],dtype=np.float32)[:,None,None]
    cache={}; dimensions={}; parity=[]
    official=transforms.Compose([resize,transforms.ToTensor(),transforms.Normalize((.485,.456,.406),(.229,.224,.225))])
    def prepare(path):
        if path not in cache:
            bgr=cv2.imread(str(root/path),cv2.IMREAD_COLOR)
            if bgr is None: raise ValueError('DECODE_FAILED: '+path)
            rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
            if [rgb.shape[1],rgb.shape[0]] != manifest[path]['size_wh']: raise ValueError('IMAGE_DIMENSION_MISMATCH: '+path)
            im=resize(Image.fromarray(rgb)); arr=np.asarray(im,dtype=np.float32).transpose(2,0,1)/255.0
            h,w=arr.shape[1:]; arr=arr[:,:h-h%14,:w-w%14]; cache[path]=arr
            dimensions[path]={'decoded_hw':list(rgb.shape[:2]),'resized_hw':[h,w],'grid_hw':[arr.shape[1]//14,arr.shape[2]//14]}
            if len(parity)<4:
                reference=official(Image.fromarray(rgb))[:,:arr.shape[1],:arr.shape[2]].numpy()
                actual=(arr-mean)/std
                err=float(np.max(np.abs(reference[:,:14,:14]-actual[:,:14,:14])))
                if err>1e-6: raise ValueError('PREPROCESS_PARITY_FAIL')
                parity.append({'image':path,'patch_yx':[0,0],'max_abs':err})
        return cache[path]
    def patch(img, yx, expected):
        h,w=img.shape[1]//14,img.shape[2]//14
        if [h,w]!=expected or len(yx)!=2 or not (0<=yx[0]<h and 0<=yx[1]<w): raise ValueError('GEOMETRY_MISMATCH')
        y,x=yx; return ((img[:,y*14:(y+1)*14,x*14:(x+1)*14]-mean)/std).reshape(-1).astype(np.float64)
    def scores(delta):
        return {'null':float(np.linalg.norm(null@delta)/np.sqrt(204)),'random':float(np.linalg.norm(rand@delta)/np.sqrt(204)), 'rowspace':float(np.linalg.norm(row_control@delta)/np.sqrt(204)), 'rgb':float(np.linalg.norm(delta)/np.sqrt(588))}
    rows=[]
    for key,r in sorted(matches.items()):
        c,seed,path=key; role=roles[c,path]; im=prepare(path); ref=prepare(r['reference_image']); target=patch(ref,r['reference_token_yx'],r['reference_grid_hw'])
        variants={'original':im}
        if role=='query':
            variants['brightness_1_05']=np.minimum(im*1.05,1.0)
            variants['shift_xy_1']=np.pad(im,((0,0),(1,1),(1,1)),mode='reflect')[:,:-2,:-2]
        for variant,img in variants.items():
            clip=float(np.mean(im*1.05>1)) if variant=='brightness_1_05' else 0.0
            val=scores(patch(img,r['query_token_yx'],r['query_grid_hw'])-target)
            rows.append({'class':c,'seed':seed,'image':path,'role':role,'variant':variant,'reference_image':r['reference_image'],'query_yx':r['query_token_yx'],'reference_yx':r['reference_token_yx'],'clip_fraction':clip,'scores':val})
    base={(r['class'],r['seed'],r['image']):r for r in rows if r['variant']=='original'}; summaries=[]
    for c in classes:
        for seed in seeds:
            subset=[r for r in rows if r['class']==c and r['seed']==seed]
            for arm in ['null','random','rowspace','rgb']:
                fit=[r['scores'][arm] for r in subset if r['role']=='fit']; cal=[r['scores'][arm] for r in subset if r['role']=='cal']
                if len(fit)!=16 or len(cal)!=16: raise ValueError('BAD_SPLIT_COUNTS')
                median=float(np.median(fit)); iqr=float(np.percentile(fit,75)-np.percentile(fit,25)); threshold=max(cal)
                if iqr<=0: raise ValueError('ZERO_IQR')
                for v in ['original','brightness_1_05','shift_xy_1']:
                    q=[r for r in subset if r['role']=='query' and r['variant']==v]
                    if len(q)!=12: raise ValueError('BAD_QUERY_COUNT')
                    for r in q:
                        delta=r['scores'][arm]-base[c,seed,r['image']]['scores'][arm]
                        r.setdefault('paired_delta',{})[arm]=delta; r.setdefault('normalized_shift',{})[arm]=delta/iqr
                    summaries.append({'class':c,'seed':seed,'arm':arm,'variant':v,'fit_median':median,'fit_iqr':iqr,'cal_max':threshold,'heldout_count':len(q),'exceedances':sum(r['scores'][arm]>threshold for r in q),'paired_delta_median':float(np.median([r['paired_delta'][arm] for r in q])),'normalized_shift_median':float(np.median([r['normalized_shift'][arm] for r in q]))})
    out.mkdir(parents=True,exist_ok=False)
    result={'status':'COMPLETE_NORMAL_ONLY_FIXED_TOP_PATCH','protocol_sha256':sha(a.protocol),'script_sha256':sha(__file__),'source_hashes':{k:v['sha256'] for k,v in p['sources'].items()},'image_hashes':hashes,'image_dimensions':dimensions,'preprocessing_parity':parity,'preprocessing_parity_tolerance':1e-6,'record_count':len(matches),'score_rows':len(rows),'image_forwards':0,'training_updates':0,'rank':rank,'singular_values':singular.tolist(),'wp_null_norm':float(np.linalg.norm(w@null.T)),'libraries':{'torch':torch.__version__,'numpy':np.__version__,'opencv':cv2.__version__,'pillow':PIL.__version__,'torchvision':torchvision.__version__},'limitations':'Normal development only; fixed top DINO-distance patch and fixed anchor, no re-retrieval, no anchor-switch or whole-grid result, no real defect claim. Seed replicates share images.'}
    for name,obj in [('receipt.json',result),('records.json',rows),('summary.json',summaries)]: (out/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def self_test():
    """Exercise the CLI contract with synthetic normal images, never a model."""
    import numpy as np
    import torch
    from PIL import Image
    import copy
    classes=['capsules','cashew','macaroni1','pcb1']; seeds=[17,29,43]
    rng=np.random.default_rng(20261027)
    with tempfile.TemporaryDirectory(prefix='patch-nullspace-selftest-') as tmp:
        root=Path(tmp); data=root/'data'; data.mkdir()
        selection={'classes':{},'samples':[]}; records=[]; files=[]
        for c in classes:
            paths=[]
            for i in range(48):
                rel=f'{c}/Normal/{i:03d}.png'; path=data/rel
                path.parent.mkdir(parents=True,exist_ok=True)
                Image.fromarray(rng.integers(0,256,(33,50,3),dtype=np.uint8),'RGB').save(path)
                paths.append(rel)
                role='calibration' if i<32 else ('development_query' if i<44 else 'reference')
                selection['samples'].append({'image':rel,'class_name':c,'label':'normal','role':role})
                files.append({'source_path':rel,'local_path':'data/visa_p1/raw/'+rel,
                              'sha256':sha(path),'bytes':path.stat().st_size,'size_wh':[50,33]})
            selection['classes'][c]={'calibration':paths[:32], 'queries':{'normal':paths[32:44]},
                                     'references':{str(seed):{'4':paths[44:48]} for seed in seeds}}
            for seed in seeds:
                for i,path in enumerate(paths[:44]):
                    records.append({'class':c,'seed':seed,'image':path,
                                    'role':'calibration' if i<32 else 'development_query',
                                    'reference_image':paths[44+i%4], 'query_token_yx':[i%32,i%48],
                                    'reference_token_yx':[(i+1)%32,(i+1)%48],
                                    'query_grid_hw':[32,48], 'reference_grid_hw':[32,48]})
        records.append({'class':'capsules','seed':17,'image':'capsules/Anomaly/missing.png'})
        weight=torch.zeros((384,588),dtype=torch.float32)
        weight[torch.arange(384),torch.arange(384)]=1
        ckpt=root/'fake.pth'; torch.save({'patch_embed.proj.weight':weight.reshape(384,3,14,14),
                                         'patch_embed.proj.bias':torch.zeros(384)},ckpt)
        selection_path=root/'selection.json'; records_path=root/'interventions.json'; prepared_path=root/'prepared.json'
        def write(path, obj): path.write_text(json.dumps(obj),encoding='utf-8')
        def pin(path): return {'path':str(path),'sha256':sha(path)}
        write(selection_path,selection); write(records_path,records)
        write(prepared_path,{'selection_sha256':sha(selection_path),'files':files})
        protocol={'status':'FROZEN','classes':classes,'seeds':seeds,
                  'split':'sha256_path_utf8_hex_ascending_first16_fit_last16_cal',
                  'sources':{'selection':pin(selection_path),'interventions':pin(records_path),
                             'prepared_files':pin(prepared_path),'checkpoint':pin(ckpt)},
                  'script_sha256':sha(__file__),'data_root':str(data),'svd_tolerance':1e-10,
                  'max_wp_null_norm':1e-8,'random_seed':20261027}
        protocol_path=root/'protocol.json'
        def run(label, expected=None):
            write(protocol_path,protocol)
            proc=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--protocol',str(protocol_path),
                                 '--output',str(root/('out_'+label))],text=True,capture_output=True,
                                env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
            if expected is None:
                if proc.returncode: raise AssertionError(f'{label} failed: {proc.stderr}')
                return root/('out_'+label)
            if proc.returncode==0 or expected not in proc.stderr:
                raise AssertionError(f'{label}: expected {expected}, returncode={proc.returncode}, stderr={proc.stderr}')
        out=run('positive')
        receipt=json.loads((out/'receipt.json').read_text()); rows=json.loads((out/'records.json').read_text())
        summary=json.loads((out/'summary.json').read_text())
        assert (receipt['record_count'],receipt['score_rows'],receipt['image_forwards'])==(528,816,0)
        assert len(rows)==816 and len(summary)==144 and all(x['heldout_count']==12 for x in summary)
        for c in classes:
            for seed in seeds:
                sub=[r for r in rows if r['class']==c and r['seed']==seed]
                assert sum(r['role']=='fit' for r in sub)==16
                assert sum(r['role']=='cal' for r in sub)==16
                assert sum(r['role']=='query' for r in sub)==36
        # Independent orthogonal decomposition for this diagonal fake projection.
        x=rng.standard_normal(588)
        assert abs(float(x@x)-float(x[:384]@x[:384])-float(x[384:]@x[384:]))<1e-10
        image=data/files[0]['source_path']; original=image.read_bytes()
        image.write_bytes(original[:-1]+bytes([original[-1]^1]))
        run('image_hash','IMAGE_HASH_MISMATCH'); image.write_bytes(original)
        write(records_path,records+[copy.deepcopy(records[0])]); protocol['sources']['interventions']=pin(records_path)
        run('duplicate','DUPLICATE_MATCH')
        changed=copy.deepcopy(records); changed[0]['query_token_yx']=[999,0]
        write(records_path,changed); protocol['sources']['interventions']=pin(records_path)
        run('geometry','GEOMETRY_MISMATCH')
        write(records_path,records); protocol['sources']['interventions']=pin(records_path)
        changed_selection=copy.deepcopy(selection); changed_selection['samples'][0]['label']='anomaly'
        write(selection_path,changed_selection); protocol['sources']['selection']=pin(selection_path)
        write(prepared_path,{'selection_sha256':sha(selection_path),'files':files}); protocol['sources']['prepared_files']=pin(prepared_path)
        run('label','NORMAL_IDENTITY_MISMATCH')
        changed_selection=copy.deepcopy(selection); changed_selection['samples'][0]['role']='reference'
        write(selection_path,changed_selection); protocol['sources']['selection']=pin(selection_path)
        write(prepared_path,{'selection_sha256':sha(selection_path),'files':files}); protocol['sources']['prepared_files']=pin(prepared_path)
        run('role','NORMAL_IDENTITY_MISMATCH')
        print(json.dumps({'status':'PASS','records':528,'score_rows':816,'image_forwards':0,
                          'negative_cases':['image_hash','duplicate','geometry','label','role'],
                          'scope':'synthetic contract, geometry and normal whitelist only; no model or scientific effect'}))

if __name__=='__main__': main()
