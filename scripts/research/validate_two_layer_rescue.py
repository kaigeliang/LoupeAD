"""Fixed two-layer rescue on the complete pilot-disjoint test remainder.

Prepare hashes metadata/RGB only; infer never decodes masks; evaluate follows a
prediction seal and records every suprathreshold cell, not just the argmax.
"""
import argparse,csv,hashlib,json,os,time,sys
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
os.environ['XFORMERS_DISABLED']='1'
import numpy as np

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(p,d):
    with Path(p).open('x') as f:json.dump(d,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
def require(c,m):
    if not c:raise ValueError(m)
def top1(d):return float(np.sort(d.ravel())[-max(1,int(d.size*.01)):].mean())
def rescue_map(deep,mean):
    mid=2*np.asarray(mean,dtype=np.float64)-np.asarray(deep,dtype=np.float64)
    require(np.isfinite(mid).all() and mid.min()>=-1e-12,'recovered middle domain')
    return np.sqrt(np.asarray(deep,dtype=np.float64)*np.maximum(mid,0))
def rgbhash(a):return hashlib.sha256(str(a.shape).encode()+a.tobytes()).hexdigest()
def bind(p):
    require(p['status']=='FROZEN','unfrozen protocol');require(sha(__file__)==p['script_sha256'],'source')
    root=Path(p['source_run'])
    for f,h in p['parent_sha256'].items():require(sha(root/f)==h,'parent '+f)
    require(sha(p['threshold_path'])==p['threshold_sha256'],'threshold identity')
    return root

def prepare(protocol,run):
    from PIL import Image
    p=read(protocol);root=bind(p);old=read(root/'cohort.json');bp=read(root/'protocol.json')
    require(not run.exists(),'new run');run.mkdir(parents=True)
    require(sha(bp['split_csv'])==bp['split_sha256'],'split')
    previous={r['image'] for r in old['samples']};old_hashes={r['sha256'] for r in old['identities'].values()};old_rgb={r['rgb_sha256'] for r in old['identities'].values()}
    all_rows=list(csv.DictReader(open(bp['split_csv'])));samples=[];counts={}
    for r in sorted(all_rows,key=lambda r:r['image']):
        if r['object'] not in p['classes'] or r['split']!='test' or r['image'] in previous:continue
        file=Path(bp['data_root'])/r['image'];h=sha(file)
        with Image.open(file) as im:a=np.asarray(im.convert('RGB'))
        rh=rgbhash(a);require(h not in old_hashes and rh not in old_rgb,'exact content overlap')
        # Hash masks, but do not decode or inspect them during cohort selection.
        mask=r['mask'] or None
        samples.append(dict(id=r['image'],image=r['image'],class_name=r['object'],label=int(r['label']=='anomaly'),
            mask=mask,mask_sha256=sha(Path(bp['data_root'])/mask) if mask else None,
            sha256=h,rgb_sha256=rh,native_hw=list(a.shape[:2])))
        k=r['object']+'/'+r['label'];counts[k]=counts.get(k,0)+1
    require(counts==p['expected_counts'],'remainder counts')
    require(len({r['rgb_sha256'] for r in samples})==len(samples),'within-cohort exact duplicates')
    anchors=[]
    for cls in p['classes']:
        anchors.extend(sorted([r for r in old['samples'] if r['class_name']==cls and r['role']=='cal'],key=lambda r:r['image'])[:2])
    save(run/'cohort.json',dict(samples=samples,anchors=anchors,counts=counts,excluded_parent_query_count=128,
        references=old['references'],protocol_sha256=sha(protocol),file_and_RGB_exact_overlap=0,
        exposure='Disjoint from 128-image method-development pilot; historically exposed VisA remainder, NOT pristine confirmation',
        unknown='Acquisition/source-group and perceptual near-duplicate independence not certified',GT_decodes=0))
    print(json.dumps(dict(status='PREPARED',counts=counts,samples=len(samples),anchors=len(anchors))),flush=True)

def infer(protocol,run):
    p=read(protocol);root=bind(p);co=read(run/'cohort.json');require(co['protocol_sha256']==sha(protocol),'cohort protocol')
    bp=read(root/'protocol.json');asset=Path(bp['asset_root']);data=Path(bp['data_root'])
    for f,h in bp['asset_sha256'].items():require(sha(asset/f)==h,'asset '+f)
    sys.path.insert(0,str(asset/'scripts/p1'))
    from run_rotref_minimal import load_frozen_model
    import torch,faiss,cv2
    torch.set_num_threads(2);faiss.omp_set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    require(torch.cuda.is_available(),'GPU absent');model=load_frozen_model('cuda:0',dict(smaller_edge=448))
    torch.cuda.reset_peak_memory_stats();start=time.monotonic();count=0;records=[];parity=[];features=[];inputs={}
    oldpred=read(root/'predictions/manifest.json');old_lookup={(r['id'],r['seed']):r for r in oldpred}
    bank_manifest=read(root/'bank_manifest.json');feature_manifest={r['file']:r for r in read(root/'feature_manifest.json')}
    (run/'predictions').mkdir();(run/'features').mkdir();(run/'anchor_predictions').mkdir()
    threshold_rows=read(p['threshold_path']);taus={(r['class_name'],r['seed'],r['arm']):r['threshold'] for r in threshold_rows if r['arm'] in ['official','raw_two_layer']}
    def guard():
        require(time.monotonic()-start<p['gpu_seconds'],'wall cap');require(torch.cuda.max_memory_allocated()<p['gpu_bytes'],'GPU bytes')
    def extract(row):
        nonlocal count
        guard();require(count<p['forward_cap'],'forward cap');count+=1
        with (run/'forward_ledger.jsonl').open('a') as f:f.write(json.dumps(dict(number=count,id=row['id']))+'\n');f.flush();os.fsync(f.fileno())
        file=data/row['image'];require(sha(file)==row['sha256'],'RGB identity');inputs[str(file)]=row['sha256']
        rgb=cv2.cvtColor(cv2.imread(str(file)),cv2.COLOR_BGR2RGB);require(rgbhash(rgb)==row['rgb_sha256'],'RGB decode')
        tensor,grid=model.prepare_image(rgb)
        with torch.inference_mode():layers=model.model.get_intermediate_layers(tensor.unsqueeze(0).cuda(),n=[5,11],norm=True)
        mid,deep=(a[0].cpu().numpy() for a in layers);raw=deep.copy();faiss.normalize_L2(mid);faiss.normalize_L2(deep)
        np.random.seed(0);keep=np.asarray(model.compute_background_mask(raw,grid,threshold=10,masking_type=True),bool)
        require(keep.any(),'empty keep')
        f=run/'features'/(hashlib.sha256(row['id'].encode()).hexdigest()[:24]+'.npz')
        np.savez_compressed(f,mid=mid,deep=deep,raw_deep=raw,keep=keep,grid_hw=np.array(grid),native_hw=np.array(rgb.shape[:2]))
        features.append(dict(id=row['id'],file=str(f.relative_to(run)),sha256=sha(f)))
        return mid,deep,raw,keep,grid
    for cls in p['classes']:
        banks={}
        for br in bank_manifest:
            if br['class_name']!=cls:continue
            file=root/br['file'];require(sha(file)==br['sha256'],'bank identity');inputs[str(file)]=br['sha256']
            with np.load(file) as z:
                di,mi=faiss.IndexFlatL2(384),faiss.IndexFlatL2(384);di.add(z['deep']);mi.add(z['mid'])
            banks[br['seed']]=(di,mi)
        # Two preselected calibration anchors per class, before new query data.
        for anchor in [r for r in co['anchors'] if r['class_name']==cls]:
            mid,deep,raw,keep,grid=extract(anchor);oldrow=old_lookup[anchor['id'],0];fr=feature_manifest[oldrow['feature_file']]
            f=root/fr['file'];require(sha(f)==fr['sha256'],'anchor feature identity');inputs[str(f)]=fr['sha256']
            with np.load(f) as z:
                errors={k:float(np.max(np.abs(v-z[k]))) for k,v in [('mid',mid),('deep',deep),('raw_deep',raw)]}
            require(max(errors.values())<=p['parity_tolerance'],'encoder parity')
            for seed,(di,mi) in banks.items():
                dd=di.search(deep[keep].copy(),1)[0][:,0]/2;dm=mi.search(mid[keep].copy(),1)[0][:,0]/2
                d=np.zeros(len(deep));m=d.copy();d[keep]=dd;m[keep]=(dd+dm)*.5
                rr=old_lookup[anchor['id'],seed];f=root/'predictions'/rr['file'];require(sha(f)==rr['sha256'],'anchor prediction');inputs[str(f)]=rr['sha256']
                with np.load(f) as z:
                    require(np.array_equal(keep,z['keep']),'anchor foreground parity')
                    err=max(float(np.max(np.abs(d-z['grid_scores'][0].ravel()))),float(np.max(np.abs(m-z['grid_scores'][1].ravel()))))
                    oldres=float(rescue_map(z['grid_scores'][0],z['grid_scores'][1]).max())
                    require(err<=p['parity_tolerance'],'distance parity')
                    require((top1(d)>taus[cls,seed,'official'])==(float(z['image_scores'][0])>taus[cls,seed,'official']),'anchor official alarm')
                    require((float(rescue_map(d,m).max())>taus[cls,seed,'raw_two_layer'])==(oldres>taus[cls,seed,'raw_two_layer']),'anchor rescue alarm')
                af=run/'anchor_predictions'/(hashlib.sha256((anchor['id']+'|'+str(seed)).encode()).hexdigest()[:24]+'.npz')
                np.savez_compressed(af,deep=d.reshape(grid),independent_mean=m.reshape(grid),keep=keep)
                parity.append(dict(id=anchor['id'],seed=seed,feature_errors=errors,grid_max_error=err,fresh_grid_file=str(af.relative_to(run)),fresh_grid_sha256=sha(af)))
        for row in [r for r in co['samples'] if r['class_name']==cls]:
            mid,deep,raw,keep,grid=extract(row)
            for seed,(di,mi) in banks.items():
                dd=di.search(deep[keep].copy(),1)[0][:,0]/2;dm=mi.search(mid[keep].copy(),1)[0][:,0]/2
                d=np.zeros(len(deep));mean=d.copy();d[keep]=dd;mean[keep]=(dd+dm)*.5
                d=d.reshape(grid);mean=mean.reshape(grid);joint=rescue_map(d,mean)
                filename=hashlib.sha256((row['id']+'|'+str(seed)).encode()).hexdigest()[:24]+'.npz';file=run/'predictions'/filename
                np.savez_compressed(file,deep=d,independent_mean=mean,keep=keep,grid_hw=np.array(grid),native_hw=np.array(row['native_hw']))
                records.append(dict(id=row['id'],class_name=cls,seed=seed,file=filename,sha256=sha(file),
                    official_score=top1(d),rescue_score=float(joint.max()),witness_index=int(joint.argmax()),feature_file=features[-1]['file']))
            guard()
            if len(records)%30==0:print(json.dumps(dict(records=len(records),forwards=count,seconds=time.monotonic()-start)),flush=True)
        del banks
    require(count==len(co['samples'])+len(co['anchors']),'ledger count');require(len(records)==3*len(co['samples']),'prediction count')
    save(run/'predictions/manifest.json',records);save(run/'feature_manifest.json',features);save(run/'parity.json',parity)
    for f,h in inputs.items():require(sha(f)==h,'input mutated')
    bind(p);torch.cuda.synchronize()
    save(run/'prediction_seal.json',dict(status='SEALED_PRE_GT',protocol_sha256=sha(protocol),cohort_sha256=sha(run/'cohort.json'),
        manifest_sha256=sha(run/'predictions/manifest.json'),forward_ledger_sha256=sha(run/'forward_ledger.jsonl'),feature_manifest_sha256=sha(run/'feature_manifest.json'),parity_sha256=sha(run/'parity.json'),
        input_sha256=inputs,forward_count=count,GT_decodes=0,training_updates=0,elapsed_seconds=time.monotonic()-start,
        peak_GPU_bytes=torch.cuda.max_memory_allocated(),GPU_name=torch.cuda.get_device_name(0),threshold_sha256=sha(p['threshold_path'])))

def selftest():
    d=np.array([[.2,.5]]);m=np.array([[.8,.1]]);mean=(d+m)/2
    require(np.allclose(rescue_map(d,mean),np.sqrt(d*m)),'geometric mean')
    require(top1(np.array([1.,3.,2.]))==3.,'top1 fallback')
    require(not (1.>max([1.]*20)),'strict max tie')
    require(all((a or b)>=a for a in [0,1] for b in [0,1]),'OR monotonicity')
    try:rescue_map(np.ones((2,2)),np.zeros((2,2)))
    except ValueError:pass
    else:raise AssertionError('negative middle must reject')
    print(json.dumps(dict(status='PASS',checks=5)))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['prepare','infer','selftest']);ap.add_argument('--protocol',type=Path);ap.add_argument('--run',type=Path);a=ap.parse_args()
    if a.mode=='selftest':selftest()
    elif a.mode=='prepare':prepare(a.protocol,a.run)
    else:infer(a.protocol,a.run)
