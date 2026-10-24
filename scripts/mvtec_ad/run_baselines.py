"""Isolated classic MVTec AD adapter; baseline arithmetic is retained from the six-class runner.

Run --normal-only for AD/AC before the corresponding full stage. It freezes a
normal calibration parity receipt, never uses test labels, and is not evaluation.
All reusable artifacts bind the full source/input/weight identity; legacy output
directories are deliberately unsupported here.
"""
import argparse
import importlib
import hashlib
from functools import lru_cache
import json
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
# Select the recorded UUID before importing torch; preflight remains standard-library-only.
from research.course.mvtec_ad_baselines.common import preflight, require, verified_image_path, AD_MASKING
if __name__ == '__main__' and '--preflight' in sys.argv:
    result = preflight()
    print(json.dumps(result, ensure_ascii=False))
    raise SystemExit(0 if result['status'] == 'PASS_CPU_PREFLIGHT' else 2)
if __name__ == '__main__' and '--help' not in sys.argv and '-h' not in sys.argv:
    from research.course.mvtec_ad_baselines.common import read as _read, PROTOCOL as _protocol
    _config = _read(_protocol)
    require(_config.get('execution_authorized') is True, 'Model execution is not authorized in frozen protocol')
    os.environ['CUDA_VISIBLE_DEVICES'] = _config['resources']['gpu_uuid']
os.environ.setdefault('XFORMERS_DISABLED','1');os.environ.setdefault('OMP_NUM_THREADS','6')
import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import torch
from torch.nn import functional as F
from torchvision.transforms import functional as TF
from research.course.mvtec_ad_baselines.common import DATA,MANIFEST,PROTOCOL,RUN,config_id,key,protocol,save,read,sha,progress,cpu_jobs,assure_identity
from research.course.mvtec_ad_baselines.models import ConvAE,load_dino,load_ac,rgb,top_score,verify_sources,align_template

IDENTITY = None
NORMAL_ONLY = False
RESOURCE_CONFIG = None
MODEL_DEADLINE = None


def identity_sha():
    if IDENTITY is None:
        raise RuntimeError('Run identity was not initialized')
    return IDENTITY['identity_sha256']


def require_identity(record, path):
    if record.get('identity_sha256') != identity_sha():
        raise RuntimeError(f'Artifact identity mismatch: {path}')
    return record


@lru_cache(maxsize=1)
def input_hashes():
    return dict(protocol_sha256=sha(PROTOCOL),manifest_sha256=sha(MANIFEST))


def signed_save(path, value):
    save(path, dict(value, **input_hashes(), identity_sha256=identity_sha()))


def phase_path(stage, cls):
    scope = 'normal_parity' if NORMAL_ONLY else 'full'
    return RUN/'receipts'/stage/f'{cls}_{scope}.json'


def class_complete(stage, cls, cids, samples):
    """Publish completion only after verifying every prediction and its hash."""
    records = []
    for sample in samples:
        for cid in cids:
            if not output_exists(cid, cls, sample['image']):
                raise RuntimeError(f'Incomplete class {stage}/{cls}/{sample["image"]}')
            path = RUN/'predictions'/cid/cls/f'{key(sample["image"])}.json'
            records.append((cid, sample['image'], sha(path)))
    signed_save(phase_path(stage, cls), dict(status='COMPLETE', class_name=cls,
        phase=stage, scope='normal_parity' if NORMAL_ONLY else 'full',
        configurations=cids, samples=len(samples), predictions=len(records),
        prediction_metadata_digest=hashlib.sha256(json.dumps(records).encode()).hexdigest()))


def atomic_npz(path, **payload):
    path = Path(path);path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    with tmp.open('wb') as f:
        np.savez(f, **payload)
    os.replace(tmp, path)


def save_checkpoint(path, state):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    torch.save(dict(state, identity_sha256=identity_sha()), tmp)
    os.replace(tmp, path)
    signed_save(path.with_suffix('.json'), dict(checkpoint_sha256=sha(path)))


def load_checkpoint(path, **kwargs):
    metadata=require_identity(read(path.with_suffix('.json')), path)
    if sha(path)!=metadata['checkpoint_sha256']:
        raise RuntimeError(f'Checkpoint hash mismatch: {path}')
    return require_identity(torch.load(path, **kwargs), path)


def read_parity(path, fallback):
    if not path.exists():return fallback
    value=require_identity(read(path), path)
    if value.get('scope')!='normal_calibration_only':raise RuntimeError(f'Unqualified parity scope: {path}')
    return value['records']


def save_parity(path, records):
    signed_save(path, dict(records=records, scope='normal_calibration_only'))


def check_parity_gate(stage, track, classes):
    path=RUN/f'{stage}_{track}_parity.json'
    records=read_parity(path, [] if stage=='ad' else {})
    known={x['class_name'] for x in records} if stage=='ad' else set(records)
    if set(classes)-known:
        raise RuntimeError(f'Normal-only parity must pass first: {stage}/{track}, missing {sorted(set(classes)-known)}')
    rows={x['class_name']:x for x in records} if stage=='ad' else records
    if stage=='ad' and len(rows)!=len(records):raise RuntimeError('Duplicate AD parity records')
    for cls in classes:
        record=rows[cls]
        values=[record['faiss_vs_torch_max_abs']] if stage=='ad' else list(record['errors'].values())
        if (record.get('role')!='calibration' or record.get('label')!=0 or
            record.get('tolerance')!=2e-5 or not values or
            any(not np.isfinite(v) or v<0 or v>=2e-5 for v in values)):
            raise RuntimeError(f'Invalid normal parity evidence: {stage}/{track}/{cls}')
        if isinstance(classes,dict) and record['image'] not in classes[cls]['calibration']:
            raise RuntimeError(f'Parity image outside frozen calibration: {cls}')
        if stage=='ad':
            if (record.get('masking_type') is not AD_MASKING[cls] or
                not 0 <= record.get('mask_kept_fraction', -1) <= 1 or
                (not AD_MASKING[cls] and record['mask_kept_fraction'] != 1)):
                raise RuntimeError(f'Invalid masking qualification: {track}/{cls}')


def init(stage,track):
    global IDENTITY, RESOURCE_CONFIG, MODEL_DEADLINE
    torch.set_num_threads(6);cv2.setNumThreads(2);torch.manual_seed(17);np.random.seed(17)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    RUN.mkdir(parents=True,exist_ok=True)
    IDENTITY=assure_identity()
    p,m=protocol()
    require(p.get('execution_authorized') is True, 'Model execution is not authorized in frozen protocol')
    if stage in ('ae','ad','ac'):
        r=p['resources']
        require(os.environ.get('CUDA_VISIBLE_DEVICES')==r['gpu_uuid'], 'GPU UUID environment mismatch')
        from scripts.mvtec_ad.run_pipeline import gpu_snapshot
        snapshot=gpu_snapshot(r['gpu_uuid'])
        require(r['allow_shared_gpu'] or not snapshot['requested_device_processes'], 'Requested exclusive GPU is busy')
        require(torch.cuda.is_available() and torch.cuda.device_count()==1, 'Expected exactly one selected CUDA device')
        require(type(r['allow_shared_gpu']) is bool, 'Explicit shared GPU policy required')
        require(0<r['max_gpu_allocated_bytes']<=6*1024**3 and 0<r['max_model_wall_seconds']<=14400, 'GPU resource ceiling changed')
        total=torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(float(r.get('gpu_memory_fraction',.15)),r['max_gpu_allocated_bytes']/total),0)
        RESOURCE_CONFIG=r
        MODEL_DEADLINE=time.monotonic()+r['max_model_wall_seconds']
    if stage in ['ad','ac'] and not NORMAL_ONLY:check_parity_gate(stage,track,m['classes'])
    signed_save(RUN/f'execution_{stage}_{track}_{"normal" if NORMAL_ONLY else "full"}.json',dict(protocol_sha256=sha(PROTOCOL),manifest_sha256=sha(MANIFEST),torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0) if stage in ['ae','ad','ac'] else None,host=__import__('socket').gethostname(),training_scope='compact normal-only AE',artifact_format='stored NPZ; exact float32 maps',runner_sha256=sha(Path(__file__)),normal_only=NORMAL_ONLY))
    return p,m


def output_exists(cid,cls,image):
    base=RUN/'predictions'/cid/cls/key(image)
    meta=base.with_suffix('.json');arr=base.with_suffix('.npz')
    if not meta.exists():
        if arr.exists():raise RuntimeError(f'Orphan prediction without identity: {arr}')
        return False
    info=require_identity(read(meta),meta)
    if (info.get('configuration'),info.get('class_name'),info.get('image'))!=(cid,cls,image):
        raise RuntimeError(f'Prediction key mismatch: {meta}')
    if not arr.exists() or sha(arr)!=info['map_sha256']:
        raise RuntimeError(f'Corrupt existing prediction artifact: {base}')
    return True


def export(cid,sample,amap,score,timing,extra=None,native=None):
    assert sample['role'] in ['calibration','test']
    if output_exists(cid,sample['class_name'],sample['image']):return
    folder=RUN/'predictions'/cid/sample['class_name'];folder.mkdir(parents=True,exist_ok=True)
    dest=folder/key(sample['image'])
    amap=np.asarray(amap,dtype=np.float32);assert amap.shape==(448,448) and np.isfinite(amap).all()
    if not np.isfinite(score):raise RuntimeError('Non-finite image score')
    payload={'map':amap}
    if native is not None:
        payload['native']=np.asarray(native,dtype=np.float32)
        if not np.isfinite(payload['native']).all():raise RuntimeError('Non-finite native map')
    tmp=Path(str(dest)+'.npz.tmp')
    with tmp.open('wb') as f:np.savez(f,**payload)
    os.replace(tmp,Path(str(dest)+'.npz'))
    signed_save(str(dest)+'.json',dict(image=sample['image'],class_name=sample['class_name'],role=sample['role'],configuration=cid,score=float(score),timing=timing,map_sha256=sha(str(dest)+'.npz'),extra=extra or {}))


def resource_check():
    if MODEL_DEADLINE is not None and time.monotonic()>MODEL_DEADLINE:
        raise RuntimeError('Frozen model-stage wall limit exceeded')
    if RESOURCE_CONFIG is not None and torch.cuda.max_memory_allocated()>RESOURCE_CONFIG['max_gpu_allocated_bytes']:
        raise RuntimeError('Frozen GPU allocation ceiling exceeded')


def timed(fn):
    resource_check()
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter();v=fn();torch.cuda.synchronize()
    resource_check()
    return v,time.perf_counter()-start,torch.cuda.max_memory_allocated()


def selected(m,cls):
    # Stable within each role; parity is always on a normal calibration sample.
    normal=[s for s in m['samples'] if s['class_name']==cls and s['role']=='calibration']
    if not normal or any(s['label']!=0 for s in normal):raise ValueError(f'Invalid normal calibration: {cls}')
    if NORMAL_ONLY:return normal[:1]
    return normal+[s for s in m['samples'] if s['class_name']==cls and s['role']=='test']


def materialize_rgb(m):
    folder=RUN/'rgb448';folder.mkdir(exist_ok=True)
    for i,s in enumerate(m['samples']):
        verified_image_path(s['image'])
        dest=folder/f'{key(s["image"])}.npy'
        meta=dest.with_suffix('.json')
        if dest.exists() or meta.exists():
            cached_rgb(s['image'])
        else:
            tmp=dest.with_suffix('.npy.tmp')
            with tmp.open('wb') as f:np.save(f,rgb(s['image']))
            os.replace(tmp,dest)
            signed_save(meta,dict(image=s['image'],array_sha256=sha(dest),source_sha256=s['image_audit']['sha256']))
        if i%100==0:progress('rgb_cache',completed=i,total=len(m['samples']))
    signed_save(RUN/'rgb_cache_complete.json',dict(status='COMPLETE',manifest_sha256=sha(MANIFEST),images=len(m['samples'])))


def cached_rgb(image):
    path=RUN/'rgb448'/f'{key(image)}.npy'
    meta=require_identity(read(path.with_suffix('.json')),path)
    if meta['image']!=image or sha(path)!=meta['array_sha256']:
        raise RuntimeError(f'RGB cache hash/key mismatch: {path}')
    value=np.load(path,allow_pickle=False)
    if value.shape!=(448,448,3) or value.dtype!=np.uint8:raise RuntimeError(f'Invalid RGB cache: {path}')
    return value


def run_template(p,m):
    start=time.monotonic()
    for cls,spec in m['classes'].items():
        refs=spec['references']['17']['4'];templates=[cached_rgb(r).astype(np.float32)/255 for r in refs]
        descriptors=np.stack([cv2.resize(x,(56,56)) for x in templates]);gray=[cv2.cvtColor(cv2.resize(x,(224,224)),cv2.COLOR_RGB2GRAY) for x in templates]
        bank_bytes=sum(x.nbytes for x in templates)
        for i,s in enumerate(selected(m,cls)):
            ids=[config_id('template'),config_id('template_noalign')]
            if all(output_exists(cid,cls,s['image']) for cid in ids):continue
            t=time.perf_counter();q=cached_rgb(s['image']).astype(np.float32)/255
            idx=int(np.argmin(((descriptors-cv2.resize(q,(56,56)))**2).mean((1,2,3))));selection_s=time.perf_counter()-t
            ref=templates[idx];t=time.perf_counter()
            aligned,rho,warp,failure=align_template(ref,q)
            reg_s=time.perf_counter()-t
            for cid,r in zip(ids,[aligned,ref]):
                t=time.perf_counter();amap=gaussian_filter(np.abs(q-r).mean(2),sigma=4);score=top_score(amap);scoring_s=time.perf_counter()-t
                export(cid,s,amap,score,dict(preprocess_select_seconds=selection_s,registration_seconds=reg_s if cid==ids[0] else 0,scoring_seconds=scoring_s,gpu_peak_bytes=0,bank_bytes=bank_bytes),dict(reference=refs[idx],ecc_rho=rho if cid==ids[0] else None,ecc_failure=failure if cid==ids[0] else None,warp=warp.tolist() if cid==ids[0] else None))
            if i%20==0:progress('template',class_name=cls,completed=i+1,total=len(selected(m,cls)))
        class_complete('template',cls,[config_id('template'),config_id('template_noalign')],selected(m,cls))
    signed_save(RUN/'template_complete.json',dict(status='COMPLETE',elapsed_seconds=time.monotonic()-start))


class RGBDataset(torch.utils.data.Dataset):
    def __init__(self,paths):self.paths=paths
    def __len__(self):return len(self.paths)
    def __getitem__(self,i):return torch.from_numpy(cached_rgb(self.paths[i]).transpose(2,0,1).copy()).float()/255


def ae_training_loader(dataset, batch_size, seed, sampler_state=None, workers=4):
    """Keep epoch shuffles independent of persistent-worker reconstruction."""
    sampler_rng = torch.Generator().manual_seed(seed)
    if sampler_state is None:
        # The frozen loader consumed one base_seed before its first shuffle.
        # Retain that uninterrupted order, but never repeat this on resume.
        torch.empty((), dtype=torch.int64).random_(generator=sampler_rng)
    else:
        sampler_rng.set_state(sampler_state)
    worker_rng = torch.Generator().manual_seed(seed)
    sampler = torch.utils.data.RandomSampler(dataset, generator=sampler_rng)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size,
        sampler=sampler, num_workers=workers, pin_memory=True,
        persistent_workers=workers > 0, generator=worker_rng)
    # RGBDataset is deterministic: workers do not perform random augmentation.
    return loader, sampler_rng


def run_ae(p,m):
    torch.backends.cudnn.deterministic=True
    settings=p['ae'];cid=config_id('ae');start=time.monotonic()
    for cls,spec in m['classes'].items():
        folder=RUN/'ae'/cls;folder.mkdir(parents=True,exist_ok=True)
        if (folder/'training_complete.json').exists() and all(output_exists(cid,cls,s['image']) for s in selected(m,cls)):
            trained_receipt=require_identity(read(folder/'training_complete.json'),folder)
            if sha(folder/'best.pth')!=trained_receipt['checkpoint_sha256']:
                raise RuntimeError(f'Completed AE checkpoint mismatch: {cls}')
            class_complete('ae',cls,[cid],selected(m,cls))
            progress('ae',class_name=cls,status='REUSED_COMPLETE_VERIFIED_CLASS')
            continue
        torch.manual_seed(settings['seed']);model=ConvAE().cuda();opt=torch.optim.Adam(model.parameters(),lr=settings['lr'],weight_decay=settings['weight_decay'])
        val=torch.utils.data.DataLoader(RGBDataset(spec['validation']),batch_size=settings['batch_size'],shuffle=False,num_workers=2,pin_memory=True,persistent_workers=True)
        history=[];best=float('inf');stale=0;first_epoch=0;sampler_state=None
        last=folder/'last.pth';best_path=folder/'best.pth';trained=(folder/'training_complete.json').exists()
        if last.exists() and not trained:
            state=load_checkpoint(last,map_location='cpu',weights_only=False)
            assert state['manifest_sha256']==sha(MANIFEST)
            model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);history=state['history'];best=state['best'];stale=state['stale'];first_epoch=state['epoch']+1
            sampler_state=state['sampler_rng']
            torch.set_rng_state(state['rng']);torch.cuda.set_rng_state(state['cuda_rng'])
        train,sampler_rng=ae_training_loader(RGBDataset(spec['train']),settings['batch_size'],settings['seed'],sampler_state)
        training_start=time.monotonic()
        if not trained:
            # A checkpoint saved at the stopping boundary must not train one
            # extra epoch when completion publication was interrupted.
            end_epoch=first_epoch if first_epoch>=settings['min_epochs'] and stale>=settings['patience'] else settings['max_epochs']
            for epoch in range(first_epoch,end_epoch):
                resource_check()
                model.train();loss_sum=0;n=0;t=time.perf_counter()
                for x in train:
                    resource_check()
                    x=x.cuda(non_blocking=True);opt.zero_grad(set_to_none=True);pred=model(x);loss=F.mse_loss(pred,x);loss.backward();opt.step();loss_sum+=float(loss.detach())*len(x);n+=len(x)
                model.eval();val_sum=0;vn=0
                with torch.inference_mode():
                    for x in val:
                        x=x.cuda(non_blocking=True);val_sum+=float(F.mse_loss(model(x),x))*len(x);vn+=len(x)
                value=val_sum/vn;history.append(dict(epoch=epoch+1,train_mse=loss_sum/n,validation_normal_mse=value,seconds=time.perf_counter()-t))
                if value<best:
                    best=value;stale=0;save_checkpoint(best_path,dict(model=model.state_dict(),epoch=epoch+1,normal_validation_mse=value,manifest_sha256=sha(MANIFEST),protocol_sha256=sha(PROTOCOL)))
                else:stale+=1
                save_checkpoint(last,dict(model=model.state_dict(),optimizer=opt.state_dict(),history=history,best=best,stale=stale,epoch=epoch,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),sampler_rng=sampler_rng.get_state(),manifest_sha256=sha(MANIFEST)))
                save(folder/'learning_curve.json',history)
                progress('ae_train',class_name=cls,epoch=epoch+1,train_mse=loss_sum/n,normal_val_mse=value,best_normal_val_mse=best,stale_epochs=stale)
                if epoch+1>=settings['min_epochs'] and stale>=settings['patience']:break
            signed_save(folder/'training_complete.json',dict(status='COMPLETE',epochs=len(history),best_normal_validation_mse=best,training_images=len(spec['train']),validation_images=len(spec['validation']),wall_seconds=time.monotonic()-training_start,trainable_parameters=sum(x.numel() for x in model.parameters()),checkpoint_sha256=sha(best_path),cudnn_deterministic=True,selection='normal validation MSE; no test image/mask loaded'))
        training_receipt=require_identity(read(folder/'training_complete.json'),folder)
        if sha(best_path)!=training_receipt['checkpoint_sha256']:raise RuntimeError(f'AE best checksum mismatch: {cls}')
        state=load_checkpoint(best_path,map_location='cpu',weights_only=True);model.load_state_dict(state['model']);model.eval().requires_grad_(False)
        for i,s in enumerate(selected(m,cls)):
            if output_exists(cid,cls,s['image']):continue
            t=time.perf_counter();x=torch.from_numpy(cached_rgb(s['image']).transpose(2,0,1).copy()).float()[None]/255;prep=time.perf_counter()-t
            with torch.inference_mode():
                errors,seconds,peak=timed(lambda:(model(x.cuda())-x.cuda()).square().mean(1)[0].cpu().numpy())
            t=time.perf_counter();amap=gaussian_filter(errors,sigma=4);score=top_score(amap);post=time.perf_counter()-t
            export(cid,s,amap,score,dict(preprocess_seconds=prep,inference_transfer_seconds=seconds,post_seconds=post,gpu_peak_bytes=peak,bank_bytes=0),dict(checkpoint_epoch=state['epoch'],normal_validation_mse=state['normal_validation_mse']))
            if i%40==0:progress('ae_inference',class_name=cls,completed=i+1,total=len(selected(m,cls)))
        del train,val,model,opt;torch.cuda.empty_cache()
        class_complete('ae',cls,[cid],selected(m,cls))
    signed_save(RUN/'ae_complete.json',dict(status='COMPLETE',elapsed_seconds=time.monotonic()-start))


def ad_keep(wrapper, features, grid, settings, cls):
    """One official category policy for both geometric tracks; not an E2E oracle."""
    masking = settings['masking_by_class'][cls]
    np.random.seed(settings['pca_seed'])
    keep = wrapper.compute_background_mask(features, grid,
        threshold=settings['mask_pca_threshold'], masking_type=masking).reshape(grid)
    require(keep.dtype == np.bool_ or np.isin(keep, [0, 1]).all(), 'Nonbinary AD keep mask')
    require(masking or bool(keep.all()), 'Official unmasked class must retain all patches')
    return keep.astype(bool)


def run_ad(p,m,track):
    wrapper=None;start=time.monotonic();feature_dir=RUN/'features'/track;feature_dir.mkdir(parents=True,exist_ok=True)
    native=track=='native_ad448'
    parity_path=RUN/f'ad_{track}_parity.json';parity=read_parity(parity_path, [])
    def extract(image,angle=0):
        path=feature_dir/f'{key(image+"|"+str(angle))}.npz';meta=path.with_suffix('.json')
        if path.exists() or meta.exists():
            info=require_identity(read(meta),meta)
            if info['image']!=image or info['angle']!=angle or sha(path)!=info['array_sha256']:
                raise RuntimeError(f'Feature cache mismatch: {path}')
            with np.load(path,allow_pickle=False) as z:f=z['features'];grid=tuple(z['grid'])
            if f.dtype!=np.float32 or not np.isfinite(f).all():raise RuntimeError(f'Invalid features: {path}')
            return f,grid,info
        t=time.perf_counter()
        source=np.asarray(Image.open(verified_image_path(image)).convert('RGB')).copy() if native else cached_rgb(image)
        if angle:source=rotate_image(source,angle)
        if native:tensor,grid=wrapper.prepare_image(source)
        else:tensor=TF.normalize(TF.to_tensor(source),(.485,.456,.406),(.229,.224,.225));grid=(32,32)
        prep=time.perf_counter()-t
        f,seconds,peak=timed(lambda:wrapper.extract_features(tensor));f=f.astype(np.float32)
        atomic_npz(path,features=f,grid=np.asarray(grid))
        info=dict(encoder_seconds=seconds,preprocess_seconds=prep,gpu_peak_bytes=peak,original_hw=list(source.shape[:2]),angle=angle,image=image,array_sha256=sha(path))
        signed_save(meta,info);return f,grid,info
    for cls,spec in m['classes'].items():
        configs=[(k,seed,config_id('ad',track,k,seed)) for k in p['shots'] for seed in p['seeds']]
        if all(output_exists(cid,cls,s['image']) for s in selected(m,cls) for k,seed,cid in configs):
            if cls not in {row['class_name'] for row in parity}:raise RuntimeError(f'Predictions exist without parity receipt: {cls}')
            class_complete('ad_'+track,cls,[x[2] for x in configs],selected(m,cls))
            progress('ad_'+track,class_name=cls,status='REUSED_COMPLETE_VERIFIED_CLASS')
            continue
        if wrapper is None:
            wrapper=load_dino()
            from src.utils import rotate_image,dists2map
        q=None
        refs=sorted({x for seed in spec['references'].values() for x in seed['8']})
        banks={};info={}
        for r in refs:
            fs=[];times=[]
            for angle in p['ad']['angles']:
                f,_,meta=extract(r,angle);fs.append(f);times.append(meta)
            banks[r]=F.normalize(torch.from_numpy(np.concatenate(fs)).cuda(),dim=1)
            info[r]=dict(items=len(banks[r]),bytes=banks[r].numel()*banks[r].element_size(),encoder_seconds=sum(t['encoder_seconds'] for t in times),preprocess_seconds=sum(t['preprocess_seconds'] for t in times),views=times)
        signed_save(RUN/'banks'/track/f'{cls}.json',dict(references=info))
        for i,s in enumerate(selected(m,cls)):
            configs=[(k,seed,config_id('ad',track,k,seed)) for k in p['shots'] for seed in p['seeds']]
            if all(output_exists(cid,cls,s['image']) for k,seed,cid in configs):continue
            f,grid,meta=extract(s['image']);q=F.normalize(torch.from_numpy(f).cuda(),dim=1)
            t=time.perf_counter();keep=ad_keep(wrapper,f,grid,p['ad'],cls);mask_s=time.perf_counter()-t
            distances={};nn_times={};peak=0
            for r,bank in banks.items():
                def nn():return torch.cat([(1-(chunk@bank.T).max(1).values).clamp_min(0) for chunk in q.split(512)]).cpu().numpy()
                distances[r],nn_times[r],pk=timed(nn);peak=max(peak,pk)
            if cls not in {row['class_name'] for row in parity}:
                if s['role']!='calibration' or s['label']!=0:raise RuntimeError('AD parity requires a normal calibration image')
                import faiss
                faiss.omp_set_num_threads(6)
                r=refs[0];bb=banks[r].cpu().numpy();qq=q.cpu().numpy();index=faiss.IndexFlatL2(bb.shape[1]);index.add(bb);d,_=index.search(qq,1)
                error=float(np.abs(d[:,0]/2-distances[r]).max());assert error<2e-5,error
                parity=[r for r in parity if r['class_name']!=cls]
                parity.append(dict(class_name=cls,reference=r,image=s['image'],role='calibration',label=0,masking_type=p['ad']['masking_by_class'][cls],mask_kept_fraction=float(keep.mean()),faiss_vs_torch_max_abs=error,tolerance=2e-5));save_parity(parity_path,parity)
            def finish_configuration(cid,chosen,d,score):
                t=time.perf_counter()
                if native:
                    post=dists2map(d,tuple(meta['original_hw'])+(3,));amap=cv2.resize(post,(448,448),interpolation=cv2.INTER_LINEAR)
                else:amap=dists2map(d,(448,448,3))
                post_s=time.perf_counter()-t
                export(cid,s,amap,score,dict(**{x:meta[x] for x in ['encoder_seconds','preprocess_seconds']},mask_seconds=mask_s,nn_reference_decomposed_seconds=sum(nn_times[r] for r in chosen),post_seconds=post_s,gpu_peak_bytes=max(peak,meta['gpu_peak_bytes']),bank_bytes=sum(info[r]['bytes'] for r in chosen),bank_items=sum(info[r]['items'] for r in chosen)),dict(reference_ids=chosen,masking_type=p['ad']['masking_by_class'][cls],mask_kept_fraction=float(keep.mean()),cost_note='reference-wise exact minima amortized over K/seeds; peak includes shared resident bank union; isolated benchmark required'),native=d)
            jobs=[]
            for k,seed,cid in configs:
                chosen=spec['references'][str(seed)][str(k)]
                d=np.stack([distances[r] for r in chosen]).min(0).reshape(grid)
                d=np.where(keep,d,0).astype(np.float64);score=top_score(d)
                jobs.append((cid,chosen,d,score))
            cpu_jobs(finish_configuration,jobs,workers=4)
            if i%10==0:progress('ad_'+track,class_name=cls,completed=i+1,total=len(selected(m,cls)))
        del banks,q;torch.cuda.empty_cache()
        class_complete('ad_'+track,cls,[x[2] for x in configs],selected(m,cls))
    signed_save(RUN/f'ad_{track}_{"normal_parity" if NORMAL_ONLY else "complete"}.json',dict(status='COMPLETE',scope='normal_parity' if NORMAL_ONLY else 'full',elapsed_seconds=time.monotonic()-start,parity=parity))


def run_ac(p,m,track):
    start=time.monotonic();model,prompt=load_ac();size=448 if track=='common448' else 518;cid=config_id('ac',track)
    from AnomalyCLIP_lib import compute_similarity,get_similarity_map
    from research.diagnostics.adapters import anomalyclip_encoded
    parity_path=RUN/f'ac_{track}_parity.json';parity=read_parity(parity_path, {})
    with torch.inference_mode():
        prompts,tokenized,compound=prompt(cls_id=None);text=model.encode_text_learn(prompts,tokenized,compound).float();text=torch.stack(torch.chunk(text,2,0),dim=1);text=F.normalize(text,dim=-1)
        signed_save(RUN/f'ac_{track}_text.json',dict(shape=list(text.shape),text_encoder_calls=1,prompt_checkpoint='official VisA-trained; target MVTec AD excluded from prompt training',image_head='global independent probability'))
        for cls in m['classes']:
            for i,s in enumerate(selected(m,cls)):
                if output_exists(cid,cls,s['image']):continue
                t=time.perf_counter();source=cached_rgb(s['image']) if size==448 else rgb(s['image'],518,native=True)
                image=TF.normalize(TF.to_tensor(source),(.48145466,.4578275,.40821073),(.26862954,.26130258,.27577711))[None];prep=time.perf_counter()-t
                def forward():
                    g,patches=model.encode_image(image.cuda(),[24],DPAM_layer=20);raw_global=g;g=F.normalize(g,dim=-1)
                    score=((g@text.permute(0,2,1))/.07).softmax(-1)[0,0,1]
                    pp=[];native=[]
                    for patch in patches:
                        sim,_=compute_similarity(F.normalize(patch,dim=-1),text[0]);sm=get_similarity_map(sim[:,1:,:],size)
                        pp.append((sm[...,1]+1-sm[...,0])/2);ss=sim[:,1:,:];hw=int((ss.shape[1])**.5);native.append(((ss[...,1]+1-ss[...,0])/2).reshape(hw,hw))
                    raw_map=torch.stack(pp).sum(0)[0].cpu().numpy();native_map=torch.stack(native).sum(0).cpu().numpy()
                    if cls not in parity:
                        if s['role']!='calibration' or s['label']!=0:raise RuntimeError('AC parity requires a normal calibration image')
                        record=anomalyclip_encoded(s['image'],raw_global,patches,text,{'input_hw':[size,size]},image_size=size,sigma=4)
                        errors=dict(image_score_abs=abs(float(score)-record.image_scores['official']),native_map_abs_max=float(np.abs(native_map-record.maps['native']).max()),prepost_map_abs_max=float(np.abs(raw_map-record.maps['prepost']).max()),post_map_abs_max=float(np.abs(gaussian_filter(raw_map,4)-record.maps['post']).max()))
                        assert max(errors.values())<2e-5,errors
                        parity[cls]=dict(image=s['image'],role='calibration',label=0,errors=errors,tolerance=2e-5,oracle='independently prepared pinned official-scoring adapter on same encoded tensors')
                        save_parity(parity_path,parity)
                    return float(score),raw_map,native_map
                (score,raw,native_map),seconds,peak=timed(forward)
                t=time.perf_counter();amap=gaussian_filter(raw,sigma=4)
                if size!=448:amap=cv2.resize(amap,(448,448),interpolation=cv2.INTER_LINEAR)
                post=time.perf_counter()-t
                export(cid,s,amap,score,dict(preprocess_seconds=prep,encoder_scoring_transfer_seconds=seconds,post_seconds=post,gpu_peak_bytes=peak,bank_bytes=0),dict(input_size=size,global_readout=True,target_references=0,extra_normal_calibration_only_for_threshold=True),native=native_map)
                if i%20==0:progress('ac_'+track,class_name=cls,completed=i+1,total=len(selected(m,cls)))
            if cls not in parity:raise RuntimeError(f'Predictions exist without parity receipt: {cls}')
            class_complete('ac_'+track,cls,[cid],selected(m,cls))
    signed_save(RUN/f'ac_{track}_{"normal_parity" if NORMAL_ONLY else "complete"}.json',dict(status='COMPLETE',scope='normal_parity' if NORMAL_ONLY else 'full',elapsed_seconds=time.monotonic()-start,parity=parity))


def main():
    global NORMAL_ONLY
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['rgb','template','ae','ad','ac']);ap.add_argument('--track',default='common448');ap.add_argument('--normal-only',action='store_true',help='AD/AC normal calibration parity; no test-image scoring');args=ap.parse_args()
    allowed={'rgb':['common448'],'template':['common448'],'ae':['common448'],'ad':['common448','native_ad448'],'ac':['common448','native_ac518']}
    if args.track not in allowed[args.stage]:ap.error(f'Invalid track for stage {args.stage}')
    if args.normal_only and args.stage not in ['ad','ac']:ap.error('--normal-only applies only to AD/AC parity')
    NORMAL_ONLY=args.normal_only
    import fcntl
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'.execution.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('Another process owns this isolated run; no concurrent writer is allowed')
        p,m=init(args.stage,args.track)
        if args.stage in ['ad','ac']:verify_sources()
        try:
            if args.stage=='rgb':materialize_rgb(m)
            elif args.stage=='template':run_template(p,m)
            elif args.stage=='ae':run_ae(p,m)
            elif args.stage=='ad':run_ad(p,m,args.track)
            else:run_ac(p,m,args.track)
            if args.stage in ['ad','ac']:check_parity_gate(args.stage,args.track,m['classes'])
        except BaseException as error:
            signed_save(RUN/'failures'/f'{args.stage}_{args.track}_{time.time_ns()}.json',dict(
                status='FAILED',stage=args.stage,track=args.track,normal_only=NORMAL_ONLY,
                error_type=type(error).__name__,error=str(error),automatic_retry=False))
            raise


if __name__=='__main__':main()
