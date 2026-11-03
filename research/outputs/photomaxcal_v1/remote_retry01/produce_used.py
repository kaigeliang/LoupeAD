"""Collect only PhotoMaxCal normal threshold scores; never reads anomaly outcomes."""
import os
os.environ.setdefault('XFORMERS_DISABLED','1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import argparse, gzip, hashlib, json, subprocess, sys, time
from pathlib import Path
import numpy as np

CLASSES=('candle','capsules','cashew','chewinggum','fryum','pipe_fryum')
SEEDS=(17,29,43)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''): h.update(block)
    return h.hexdigest()

def read(path): return json.loads(Path(path).read_text())
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')

def transform(ac,ad,parameters):
    """Apply the frozen D039 scalar normalization and E_mean fusion."""
    from research.course.p3_readout import scores
    from research.course.p3_crossmodel import align,fuse
    aligned={}
    for name,row in (('AC',ac),('AD',ad)):
        base,_,_=scores(row['global_score'],row['local_max'],row['top1'],parameters['experts'][name]['fit'])
        aligned[name]=align(base['P'],parameters['experts'][name]['alignment'])
    result=fuse(aligned['AC'],aligned['AD'])
    return {name:float(value) for name,value in result.items()}

def main(base, run_dir, score_source, preflight, protocol, cpu_preflight_only=False):
    import cv2, torch
    from PIL import Image
    from scipy.ndimage import gaussian_filter
    from torch.nn import functional as F
    from torchvision.transforms import functional as TF
    base,run_dir,score_source,preflight,protocol=map(Path,(base,run_dir,score_source,preflight,protocol))
    assert not run_dir.exists(), 'OUTPUT_ALREADY_EXISTS'
    cpu=read(preflight);assert cpu['status']=='PASS_CPU_IDENTITIES_AND_SPLITS_ONLY'
    assert sha(score_source)==cpu['normal_threshold_clean_scores_sha256']
    frozen=read(protocol)
    assert sha(preflight)==frozen['preflight']['receipt_sha256']
    assert sha(Path(__file__))==frozen['source_code_sha256']['produce.py']
    assert subprocess.check_output(['git','-C',str(base),'rev-parse','HEAD'],text=True).strip()=='5f4004ad736a59565c9b7be63baae5c2213a5b91'
    sys.path.insert(0,str(base))
    import scripts.course.run_p3_af as af
    from research.course import models
    af.WORK=run_dir; af.RUN=run_dir; af.OUT=run_dir
    af.source_rgb=lambda image:models.rgb(image,size=448)
    af.check();models.verify_sources()
    for relative,digest in cpu['input_sha256'].items():
        assert sha(base/relative)==digest,('REMOTE_INPUT_DRIFT',relative)
    for image,digest in cpu['source_image_sha256'].items():
        assert sha(base/'data/visa_course/raw'/image)==digest,('RAW_IMAGE_DRIFT',image)
    weights={'weights/dinov2_vits14_pretrain.pth':'b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9',
        'weights/ViT-L-14-336px.pt':'3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02',
        'third_party/AnomalyCLIP/checkpoints/9_12_4_multiscale_visa/epoch_15.pth':'415c5dcb52668b8c33fb9c1a351c686d632b919df5b384d63fa9ce7a2338ced4'}
    for relative,digest in weights.items():assert sha(base/relative)==digest,('WEIGHT_DRIFT',relative)
    split=read(base/'research/outputs/p3_design_20261022/normal_split_design.json')['classes']
    refs=read(base/'research/outputs/course_p1p2/manifest.json')['classes']
    bank_manifest=json.load(gzip.open(base/'research/outputs/course_p3_af_v1/bank_selection_manifest.json.gz','rt'))
    for cls in CLASSES:
        assert split[cls]['normal_threshold']==af.read(af.PROTO)['normal_groups'][cls]['normal_threshold']
        for seed in SEEDS:
            assert refs[cls]['references'][str(seed)]['4']==next(
                r for r in bank_manifest
                if r['class_name']==cls and r['seed']==seed)['references']
    if cpu_preflight_only:
        print(json.dumps(dict(status='PASS_REMOTE_CPU_INPUT_PREFLIGHT',hashed_source_images=len(cpu['source_image_sha256']),
            pinned_weights=len(weights),base_commit='5f4004ad736a59565c9b7be63baae5c2213a5b91',
            candidate_run_dir=str(run_dir),GPU_used=False,GT_decoded=False),indent=2),flush=True)
        return
    initial=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,name,memory.used,memory.free,utilization.gpu','--format=csv,noheader'],text=True).strip()
    processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],text=True).strip()
    free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
    assert 'GPU-33996de9-eec4-e94b-5ce9-97e14150f401' in initial and free>=12000, (initial,free)
    cv2.setNumThreads(1);torch.set_num_threads(2);torch.manual_seed(20261027);np.random.seed(0)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True);torch.cuda.set_per_process_memory_fraction(.20)
    start=time.time();run_dir.mkdir(parents=True)
    save(run_dir/'resource_start.json',dict(snapshot=initial,processes=processes,shared=bool(processes),allocator_fraction=.20,cpu_threads=2,
        base_commit='5f4004ad736a59565c9b7be63baae5c2213a5b91',source_score_sha256=sha(score_source)))
    # The archived P3 feature cache is absent. Rebuild clean features online using
    # the exact original preprocessing instead of assuming a cache exists.
    def feature_from_raw(self,image,condition='clean',size=448,angle=0,synthetic_spec=None):
        tag='|'.join(map(str,[image,condition,size,angle,synthetic_spec]))
        dest=run_dir/'features'/f'{af.key(tag)}.npz';meta_path=dest.with_suffix('.json')
        if dest.exists() and meta_path.exists():
            with np.load(dest) as z:f=z['features'].astype(np.float32);keep=z['keep'].astype(bool)
            return f,keep,af.read(meta_path)
        assert synthetic_spec is None
        rgb=af.stress(af.source_rgb(image),condition)
        if angle:rgb=self.rotate(rgb,angle)
        if size!=448:rgb=cv2.resize(rgb,(size,size),interpolation=cv2.INTER_LINEAR)
        tensor=TF.normalize(TF.to_tensor(rgb),(.485,.456,.406),(.229,.224,.225))
        torch.cuda.synchronize();t=time.perf_counter()
        f=self.wrapper.extract_features(tensor).astype(np.float32)
        torch.cuda.synchronize();encoder=time.perf_counter()-t;grid=(size//14,size//14)
        t=time.perf_counter();keep=self.mask(f,grid);mask_seconds=time.perf_counter()-t
        dest.parent.mkdir(parents=True,exist_ok=True);np.savez(dest,features=f,keep=keep.astype(np.uint8))
        info=dict(image=image,condition=condition,size=size,angle=angle,synthetic_spec=None,
            encoder_seconds=encoder,new_forward=1,inherited_sha256=None,mask_seconds=mask_seconds,
            sha256=sha(dest),generation=None)
        save(meta_path,info);time.sleep(.005)
        return f,keep,info
    af.Engine.feature=feature_from_raw
    def task_gpu_init():
        snapshot=af.gpu_snapshot()
        torch.set_num_threads(2);cv2.setNumThreads(1)
        torch.manual_seed(20261027);np.random.seed(0)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True)
        torch.cuda.set_per_process_memory_fraction(.20)
        save(run_dir/f'resource_{os.getpid()}.json',dict(snapshot=snapshot,max_allocator_fraction=.20,
            cpu_threads=2,shared_gpu=bool(processes),do_not_interrupt_other_jobs=True))
        return snapshot
    af.init_gpu=task_gpu_init
    # Rebuild only the frozen common448 full bank used by E_mean; omit unused 672 banks/coresets.
    engine=af.Engine(); bank_forward_count=0;bank_feature_keys=set()
    manifest=read(base/'research/outputs/course_p1p2/manifest.json')['classes']
    for cls in CLASSES:
        for seed in SEEDS:
            refs=manifest[cls]['references'][str(seed)]['4'];features=[]
            for image in refs:
                for angle in range(0,360,45):
                    f,_,meta=engine.feature(image,angle=angle)
                    features.append(f)
                    feature_key=(image,angle)
                    if feature_key not in bank_feature_keys:
                        bank_feature_keys.add(feature_key);bank_forward_count+=int(meta['new_forward'])
            bank=F.normalize(torch.from_numpy(np.concatenate(features)).cuda(),dim=1)
            dest=run_dir/'banks'/cls/f'{seed}.npz';dest.parent.mkdir(parents=True,exist_ok=True)
            np.savez(dest,bank=bank.cpu().numpy())
            save(dest.with_suffix('.json'),dict(class_name=cls,seed=seed,references=refs,angles=list(range(0,360,45)),
                items=len(features)*len(features[0]),new_dino_forwards_for_bank=bank_forward_count,sha256=sha(dest)))
            del bank,features;torch.cuda.empty_cache()
            print('BANK',cls,seed,'new_forwards_so_far',bank_forward_count,'seconds',round(time.time()-start),flush=True)
            assert time.time()-start<3600,'WALL_CAP_DURING_BANKS'
    save(run_dir/'banks_complete.json',dict(status='COMPLETE',class_seed_configs=18,
        bank_forward_count=bank_forward_count,bank_forward_budget=576,bank_sha256={
            f'{c}/{s}':sha(run_dir/'banks'/c/f'{s}.npz') for c in CLASSES for s in SEEDS}))
    params=read(base/'research/outputs/course_p3_crossmodel_v1/parameters/primary.json')
    old_rows=read(score_source)
    assert len(old_rows)==900 and all(r['role']=='normal_threshold' and r['condition']=='clean' for r in old_rows)
    old={(r['class_name'],r['seed'],r['image']):float(r['E_mean']) for r in old_rows}
    # Deterministic parity subset: first three threshold IDs by SHA256 order per class.
    parity={c:sorted(split[c]['normal_threshold'],key=lambda x:hashlib.sha256(('photomaxcal-parity-v1|'+x).encode()).hexdigest())[:3] for c in CLASSES}
    dino_raw=[]; forwards={'DINO':0,'AC':0}
    for cls in CLASSES:
        ids=split[cls]['normal_threshold']
        banks={}
        for s in SEEDS:
            with np.load(run_dir/'banks'/cls/f'{s}.npz') as z:banks[s]=torch.from_numpy(z['bank'].copy()).cuda()
        for image in ids:
            conditions=['dim_070','bright_130']
            if image in parity[cls]:conditions=['clean']+conditions
            for condition in conditions:
                f,keep,_=engine.feature(image,condition=condition)
                forwards['DINO']+=1
                q=F.normalize(torch.from_numpy(f).cuda(),dim=1)
                for seed in SEEDS:
                    dist=(1-(q@banks[seed].T).max(1).values).clamp_min(0).cpu().numpy().reshape(32,32)
                    native=np.where(keep,dist,0).astype(np.float32)
                    amap=gaussian_filter(cv2.resize(native,(448,448),interpolation=cv2.INTER_LINEAR),4).astype(np.float32)
                    dino_raw.append(dict(class_name=cls,seed=seed,image=image,condition=condition,
                      global_score=af.top(native),local_max=float(amap.max()),top1=af.top(native)))
                del f,q
            if forwards['DINO']+forwards['AC']>0 and (forwards['DINO']%50==0):
                print('DINO',cls,forwards['DINO'],'seconds',round(time.time()-start),flush=True)
            assert time.time()-start<3600
        del banks;torch.cuda.empty_cache()
    del engine;torch.cuda.empty_cache()
    save(run_dir/'dino_scalars.json',dino_raw)
    # AC scalar and map max are shared across the three reference seeds.
    model,prompt=models.load_ac()
    from AnomalyCLIP_lib import compute_similarity,get_similarity_map
    with torch.inference_mode():
        prompts,tokens,compound=prompt(cls_id=None)
        text=model.encode_text_learn(prompts,tokens,compound).float()
        text=F.normalize(torch.stack(torch.chunk(text,2,0),dim=1),dim=-1)
        ac_raw=[]
        for cls in CLASSES:
            for image in split[cls]['normal_threshold']:
                conditions=['dim_070','bright_130']
                if image in parity[cls]:conditions=['clean']+conditions
                for condition in conditions:
                    rgb=af.stress(models.rgb(image,size=448),condition)
                    tensor=TF.normalize(TF.to_tensor(rgb),(.48145466,.4578275,.40821073),(.26862954,.26130258,.27577711))[None].cuda()
                    g,patches=model.encode_image(tensor,[24],DPAM_layer=20);g=F.normalize(g,dim=-1)
                    score=float(((g@text.permute(0,2,1))/.07).softmax(-1)[0,0,1]);maps=[]
                    for patch in patches:
                        sim,_=compute_similarity(F.normalize(patch,dim=-1),text[0]);sm=get_similarity_map(sim[:,1:,:],448)
                        maps.append((sm[...,1]+1-sm[...,0])/2)
                    amap=gaussian_filter(torch.stack(maps).sum(0)[0].cpu().numpy(),4).astype(np.float32)
                    ac_raw.append(dict(class_name=cls,image=image,condition=condition,global_score=score,local_max=float(amap.max()),top1=float(np.partition(amap.ravel(),len(amap.ravel())-2007)[-2007:].mean())))
                    forwards['AC']+=1
                assert time.time()-start<3600
            print('AC',cls,forwards['AC'],'seconds',round(time.time()-start),flush=True)
    save(run_dir/'ac_scalars.json',ac_raw)
    ac={(r['class_name'],r['image'],r['condition']):r for r in ac_raw}
    ad={(r['class_name'],r['seed'],r['image'],r['condition']):r for r in dino_raw}
    scored=[]
    for cls in CLASSES:
        for seed in SEEDS:
            cid=f'ad_common448_k4_s{seed}'
            for image in split[cls]['normal_threshold']:
                conditions=['dim_070','bright_130']+(['clean'] if image in parity[cls] else [])
                for condition in conditions:
                    value=transform(ac[cls,image,condition],ad[cls,seed,image,condition],params[cid][cls])['E_mean']
                    scored.append(dict(class_name=cls,seed=seed,image=image,condition=condition,E_mean=float(value),
                        role='normal_threshold',parity=image in parity[cls]))
    assert forwards=={'DINO':618,'AC':618},forwards
    # 600 transformed inputs plus 18 clean parity; DINO query score uses one forward/image,
    # shared across three seeds. AC has same count. Bank construction is separately receipted.
    assert len(scored)==(600+18)*3
    parity_rows=[]
    for r in scored:
        if r['condition']=='clean':
            prior=old[r['class_name'],r['seed'],r['image']]
            parity_rows.append(dict(class_name=r['class_name'],seed=r['seed'],image=r['image'],
                                   absolute_error=abs(r['E_mean']-prior),old=prior,new=r['E_mean']))
    assert len(parity_rows)==18
    max_error=max(r['absolute_error'] for r in parity_rows)
    if max_error>1e-6: raise RuntimeError(f'CLEAN_SCORE_PARITY_FAIL {max_error}')
    assert time.time()-start<3600,'WALL_CAP_BEFORE_SEAL'
    save(run_dir/'scores.json',scored)
    save(run_dir/'receipt.json',dict(status='NORMAL_THRESHOLD_SCORES_SEALED',forwards=forwards,
        new_dino_bank_forwards=bank_forward_count,bank_forward_budget=576,threshold_images=300,transformed_unique_images=600,clean_parity_images=18,
        parity_rows=len(parity_rows),parity_max_abs_error=max_error,parity_tolerance=1e-6,
        test_scores_read=False,GT_decode_calls=0,elapsed_seconds=time.time()-start,
        shared_gpu=bool(processes),resource_start=initial,base_commit='5f4004ad736a59565c9b7be63baae5c2213a5b91',
        protocol_sha256=sha(protocol),preflight_sha256=sha(preflight),runner_sha256=sha(Path(__file__)),
        banks_complete_sha256=sha(run_dir/'banks_complete.json'),
        artifacts={p.name:sha(p) for p in run_dir.iterdir() if p.is_file()}))
    print('SEALED',forwards,'parity',max_error,'elapsed',round(time.time()-start),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('base','run-dir','score-source','preflight','protocol'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--cpu-preflight-only',action='store_true')
    main(**{k.replace('-','_'):v for k,v in vars(p.parse_args()).items()})
