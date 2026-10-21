"""Serial, resumable baseline execution on the explicitly authorized course server."""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
os.environ.setdefault('XFORMERS_DISABLED','1');os.environ.setdefault('OMP_NUM_THREADS','6')
import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import torch
from torch.nn import functional as F
from torchvision.transforms import functional as TF
from research.course.common import DATA,MANIFEST,PROTOCOL,RUN,config_id,key,protocol,save,read,sha,progress,cpu_jobs
from research.course.models import ConvAE,load_dino,load_ac,rgb,top_score,verify_sources,align_template


def init(stage,track):
    torch.set_num_threads(6);cv2.setNumThreads(2);torch.manual_seed(17);np.random.seed(17)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    RUN.mkdir(parents=True,exist_ok=True)
    p,m=protocol()
    save(RUN/f'execution_{stage}_{track}.json',dict(protocol_sha256=sha(PROTOCOL),manifest_sha256=sha(MANIFEST),torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),host=__import__('socket').gethostname(),training_scope='compact normal-only AE',artifact_format='stored NPZ; earlier compressed NPZ retained after serialization-only optimization',source_hashes={str(x.relative_to(ROOT)):sha(x) for x in (ROOT/'research/course').glob('*.py')},runner_sha256=sha(Path(__file__))))
    return p,m


def output_exists(cid,cls,image):
    base=RUN/'predictions'/cid/cls/key(image)
    meta=base.with_suffix('.json');arr=base.with_suffix('.npz')
    if not meta.exists():return False
    if not arr.exists() or sha(arr)!=read(meta)['map_sha256']:
        raise RuntimeError(f'Corrupt existing prediction artifact: {base}')
    return True


def export(cid,sample,amap,score,timing,extra=None,native=None):
    assert sample['role'] in ['calibration','test']
    if output_exists(cid,sample['class_name'],sample['image']):return
    folder=RUN/'predictions'/cid/sample['class_name'];folder.mkdir(parents=True,exist_ok=True)
    dest=folder/key(sample['image'])
    amap=np.asarray(amap,dtype=np.float32);assert amap.shape==(448,448) and np.isfinite(amap).all()
    payload={'map':amap}
    if native is not None:payload['native']=np.asarray(native,dtype=np.float32)
    tmp=Path(str(dest)+'.npz.tmp')
    with tmp.open('wb') as f:np.savez(f,**payload)
    os.replace(tmp,Path(str(dest)+'.npz'))
    save(str(dest)+'.json',dict(image=sample['image'],class_name=sample['class_name'],role=sample['role'],configuration=cid,score=float(score),timing=timing,map_sha256=sha(str(dest)+'.npz'),extra=extra or {}))


def timed(fn):
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter();v=fn();torch.cuda.synchronize()
    return v,time.perf_counter()-start,torch.cuda.max_memory_allocated()


def selected(m,cls):return [s for s in m['samples'] if s['class_name']==cls and s['role'] in ['calibration','test']]


def materialize_rgb(m):
    folder=RUN/'rgb448';folder.mkdir(exist_ok=True)
    for i,s in enumerate(m['samples']):
        dest=folder/f'{key(s["image"])}.npy'
        if not dest.exists():np.save(dest,rgb(s['image']))
        if i%100==0:progress('rgb_cache',completed=i,total=len(m['samples']))
    save(RUN/'rgb_cache_complete.json',dict(manifest_sha256=sha(MANIFEST),images=len(m['samples'])))


def cached_rgb(image):return np.load(RUN/'rgb448'/f'{key(image)}.npy')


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
    save(RUN/'template_complete.json',dict(status='COMPLETE',elapsed_seconds=time.monotonic()-start))


class RGBDataset(torch.utils.data.Dataset):
    def __init__(self,paths):self.paths=paths
    def __len__(self):return len(self.paths)
    def __getitem__(self,i):return torch.from_numpy(cached_rgb(self.paths[i]).transpose(2,0,1).copy()).float()/255


def run_ae(p,m):
    torch.backends.cudnn.deterministic=True
    settings=p['ae'];cid=config_id('ae');start=time.monotonic()
    for cls,spec in m['classes'].items():
        folder=RUN/'ae'/cls;folder.mkdir(parents=True,exist_ok=True)
        torch.manual_seed(settings['seed']);model=ConvAE().cuda();opt=torch.optim.Adam(model.parameters(),lr=settings['lr'],weight_decay=settings['weight_decay'])
        generator=torch.Generator().manual_seed(settings['seed'])
        train=torch.utils.data.DataLoader(RGBDataset(spec['train']),batch_size=settings['batch_size'],shuffle=True,num_workers=4,pin_memory=True,persistent_workers=True,generator=generator)
        val=torch.utils.data.DataLoader(RGBDataset(spec['validation']),batch_size=settings['batch_size'],shuffle=False,num_workers=2,pin_memory=True,persistent_workers=True)
        history=[];best=float('inf');stale=0;first_epoch=0
        last=folder/'last.pth';best_path=folder/'best.pth';trained=(folder/'training_complete.json').exists()
        if last.exists() and not trained:
            state=torch.load(last,map_location='cpu',weights_only=False)
            assert state['manifest_sha256']==sha(MANIFEST)
            model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);history=state['history'];best=state['best'];stale=state['stale'];first_epoch=state['epoch']+1
            torch.set_rng_state(state['rng']);generator.set_state(state['loader_rng']);torch.cuda.set_rng_state(state['cuda_rng'])
        training_start=time.monotonic()
        if not trained:
            for epoch in range(first_epoch,settings['max_epochs']):
                model.train();loss_sum=0;n=0;t=time.perf_counter()
                for x in train:
                    x=x.cuda(non_blocking=True);opt.zero_grad(set_to_none=True);pred=model(x);loss=F.mse_loss(pred,x);loss.backward();opt.step();loss_sum+=float(loss.detach())*len(x);n+=len(x)
                model.eval();val_sum=0;vn=0
                with torch.inference_mode():
                    for x in val:
                        x=x.cuda(non_blocking=True);val_sum+=float(F.mse_loss(model(x),x))*len(x);vn+=len(x)
                value=val_sum/vn;history.append(dict(epoch=epoch+1,train_mse=loss_sum/n,validation_normal_mse=value,seconds=time.perf_counter()-t))
                if value<best:
                    best=value;stale=0;torch.save(dict(model=model.state_dict(),epoch=epoch+1,normal_validation_mse=value,manifest_sha256=sha(MANIFEST),protocol_sha256=sha(PROTOCOL)),best_path)
                else:stale+=1
                torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),history=history,best=best,stale=stale,epoch=epoch,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),loader_rng=generator.get_state(),manifest_sha256=sha(MANIFEST)),last)
                save(folder/'learning_curve.json',history)
                progress('ae_train',class_name=cls,epoch=epoch+1,train_mse=loss_sum/n,normal_val_mse=value,best_normal_val_mse=best,stale_epochs=stale)
                if epoch+1>=settings['min_epochs'] and stale>=settings['patience']:break
            save(folder/'training_complete.json',dict(status='COMPLETE',epochs=len(history),best_normal_validation_mse=best,training_images=len(spec['train']),validation_images=len(spec['validation']),wall_seconds=time.monotonic()-training_start,trainable_parameters=sum(x.numel() for x in model.parameters()),checkpoint_sha256=sha(best_path),cudnn_deterministic=True,selection='normal validation MSE; no test image/mask loaded'))
        state=torch.load(best_path,map_location='cpu',weights_only=True);model.load_state_dict(state['model']);model.eval().requires_grad_(False)
        for i,s in enumerate(selected(m,cls)):
            if output_exists(cid,cls,s['image']):continue
            t=time.perf_counter();x=torch.from_numpy(cached_rgb(s['image']).transpose(2,0,1).copy()).float()[None]/255;prep=time.perf_counter()-t
            with torch.inference_mode():
                errors,seconds,peak=timed(lambda:(model(x.cuda())-x.cuda()).square().mean(1)[0].cpu().numpy())
            t=time.perf_counter();amap=gaussian_filter(errors,sigma=4);score=top_score(amap);post=time.perf_counter()-t
            export(cid,s,amap,score,dict(preprocess_seconds=prep,inference_transfer_seconds=seconds,post_seconds=post,gpu_peak_bytes=peak,bank_bytes=0),dict(checkpoint_epoch=state['epoch'],normal_validation_mse=state['normal_validation_mse']))
            if i%40==0:progress('ae_inference',class_name=cls,completed=i+1,total=len(selected(m,cls)))
        del train,val,model,opt;torch.cuda.empty_cache()
    save(RUN/'ae_complete.json',dict(status='COMPLETE',elapsed_seconds=time.monotonic()-start))


def run_ad(p,m,track):
    wrapper=None;start=time.monotonic();feature_dir=RUN/'features'/track;feature_dir.mkdir(parents=True,exist_ok=True)
    native=track=='native_ad448'
    parity_path=RUN/f'ad_{track}_parity.json';parity=read(parity_path) if parity_path.exists() else []
    def extract(image,angle=0):
        path=feature_dir/f'{key(image+"|"+str(angle))}.npz';meta=path.with_suffix('.json')
        if path.exists() and meta.exists():
            with np.load(path) as z:f=z['features'];grid=tuple(z['grid'])
            return f,grid,read(meta)
        t=time.perf_counter()
        source=np.asarray(Image.open(DATA/image).convert('RGB')).copy() if native else cached_rgb(image)
        if angle:source=rotate_image(source,angle)
        if native:tensor,grid=wrapper.prepare_image(source)
        else:tensor=TF.normalize(TF.to_tensor(source),(.485,.456,.406),(.229,.224,.225));grid=(32,32)
        prep=time.perf_counter()-t
        f,seconds,peak=timed(lambda:wrapper.extract_features(tensor));f=f.astype(np.float32)
        np.savez(path,features=f,grid=np.asarray(grid))
        info=dict(encoder_seconds=seconds,preprocess_seconds=prep,gpu_peak_bytes=peak,original_hw=list(source.shape[:2]),angle=angle,image=image)
        save(meta,info);return f,grid,info
    for cls,spec in m['classes'].items():
        configs=[(k,seed,config_id('ad',track,k,seed)) for k in p['shots'] for seed in p['seeds']]
        if all(output_exists(cid,cls,s['image']) for s in selected(m,cls) for k,seed,cid in configs):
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
        save(RUN/'banks'/track/f'{cls}.json',info)
        for i,s in enumerate(selected(m,cls)):
            configs=[(k,seed,config_id('ad',track,k,seed)) for k in p['shots'] for seed in p['seeds']]
            if all(output_exists(cid,cls,s['image']) for k,seed,cid in configs):continue
            f,grid,meta=extract(s['image']);q=F.normalize(torch.from_numpy(f).cuda(),dim=1)
            t=time.perf_counter();np.random.seed(0);keep=wrapper.compute_background_mask(f,grid,threshold=10,masking_type=True).reshape(grid);mask_s=time.perf_counter()-t
            distances={};nn_times={};peak=0
            for r,bank in banks.items():
                def nn():return torch.cat([(1-(chunk@bank.T).max(1).values).clamp_min(0) for chunk in q.split(512)]).cpu().numpy()
                distances[r],nn_times[r],pk=timed(nn);peak=max(peak,pk)
            if i==0:
                import faiss
                faiss.omp_set_num_threads(6)
                r=refs[0];bb=banks[r].cpu().numpy();qq=q.cpu().numpy();index=faiss.IndexFlatL2(bb.shape[1]);index.add(bb);d,_=index.search(qq,1)
                error=float(np.abs(d[:,0]/2-distances[r]).max());assert error<2e-5,error
                parity=[r for r in parity if r['class_name']!=cls]
                parity.append(dict(class_name=cls,reference=r,image=s['image'],faiss_vs_torch_max_abs=error,tolerance=2e-5));save(RUN/f'ad_{track}_parity.json',parity)
            def finish_configuration(cid,chosen,d,score):
                t=time.perf_counter()
                if native:
                    post=dists2map(d,tuple(meta['original_hw'])+(3,));amap=cv2.resize(post,(448,448),interpolation=cv2.INTER_LINEAR)
                else:amap=dists2map(d,(448,448,3))
                post_s=time.perf_counter()-t
                export(cid,s,amap,score,dict(**{x:meta[x] for x in ['encoder_seconds','preprocess_seconds']},mask_seconds=mask_s,nn_reference_decomposed_seconds=sum(nn_times[r] for r in chosen),post_seconds=post_s,gpu_peak_bytes=max(peak,meta['gpu_peak_bytes']),bank_bytes=sum(info[r]['bytes'] for r in chosen),bank_items=sum(info[r]['items'] for r in chosen)),dict(reference_ids=chosen,mask_kept_fraction=float(keep.mean()),cost_note='reference-wise exact minima amortized over K/seeds; peak includes shared resident bank union; isolated benchmark required'),native=d)
            jobs=[]
            for k,seed,cid in configs:
                chosen=spec['references'][str(seed)][str(k)]
                d=np.stack([distances[r] for r in chosen]).min(0).reshape(grid)
                d=np.where(keep,d,0).astype(np.float64);score=top_score(d)
                jobs.append((cid,chosen,d,score))
            cpu_jobs(finish_configuration,jobs,workers=4)
            if i%10==0:progress('ad_'+track,class_name=cls,completed=i+1,total=len(selected(m,cls)))
        del banks,q;torch.cuda.empty_cache()
    save(RUN/f'ad_{track}_complete.json',dict(status='COMPLETE',elapsed_seconds=time.monotonic()-start,parity=parity))


def run_ac(p,m,track):
    start=time.monotonic();model,prompt=load_ac();size=448 if track=='common448' else 518;cid=config_id('ac',track)
    from AnomalyCLIP_lib import compute_similarity,get_similarity_map
    from research.diagnostics.adapters import anomalyclip_encoded
    parity_path=RUN/f'ac_{track}_parity.json';parity=read(parity_path) if parity_path.exists() else {}
    with torch.inference_mode():
        prompts,tokenized,compound=prompt(cls_id=None);text=model.encode_text_learn(prompts,tokenized,compound).float();text=torch.stack(torch.chunk(text,2,0),dim=1);text=F.normalize(text,dim=-1)
        save(RUN/f'ac_{track}_text.json',dict(shape=list(text.shape),text_encoder_calls=1,prompt_checkpoint='official MVTec-trained',image_head='global independent probability'))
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
                        record=anomalyclip_encoded(s['image'],raw_global,patches,text,{'input_hw':[size,size]},image_size=size,sigma=4)
                        errors=dict(image_score_abs=abs(float(score)-record.image_scores['official']),native_map_abs_max=float(np.abs(native_map-record.maps['native']).max()),prepost_map_abs_max=float(np.abs(raw_map-record.maps['prepost']).max()),post_map_abs_max=float(np.abs(gaussian_filter(raw_map,4)-record.maps['post']).max()))
                        assert max(errors.values())<2e-5,errors
                        parity[cls]=dict(image=s['image'],errors=errors,tolerance=2e-5,oracle='independently prepared pinned official-scoring adapter on same encoded tensors')
                        save(parity_path,parity)
                    return float(score),raw_map,native_map
                (score,raw,native_map),seconds,peak=timed(forward)
                t=time.perf_counter();amap=gaussian_filter(raw,sigma=4)
                if size!=448:amap=cv2.resize(amap,(448,448),interpolation=cv2.INTER_LINEAR)
                post=time.perf_counter()-t
                export(cid,s,amap,score,dict(preprocess_seconds=prep,encoder_scoring_transfer_seconds=seconds,post_seconds=post,gpu_peak_bytes=peak,bank_bytes=0),dict(input_size=size,global_readout=True,target_references=0,extra_normal_calibration_only_for_threshold=True),native=native_map)
                if i%20==0:progress('ac_'+track,class_name=cls,completed=i+1,total=len(selected(m,cls)))
    save(RUN/f'ac_{track}_complete.json',dict(status='COMPLETE',elapsed_seconds=time.monotonic()-start,parity=parity))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['rgb','template','ae','ad','ac']);ap.add_argument('--track',default='common448');args=ap.parse_args()
    p,m=init(args.stage,args.track)
    if args.stage in ['ad','ac']:verify_sources()
    if args.stage=='rgb':materialize_rgb(m)
    elif args.stage=='template':run_template(p,m)
    elif args.stage=='ae':run_ae(p,m)
    elif args.stage=='ad':run_ad(p,m,args.track)
    else:run_ac(p,m,args.track)
