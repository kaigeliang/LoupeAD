"""D043 bounded six-direction execution. Prediction stages never decode real GT."""
import os
os.environ.setdefault('XFORMERS_DISABLED','1')
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import gzip
import json
import math
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.transforms import functional as TF
from research.course.common import read,save,sha,key,DATA,RUN,MANIFEST
from research.course.models import load_dino,load_ac,verify_sources
from research.course.p3_af import SEEDS,CONDITIONS,RAW_ARMS,ARMS,stress,top,render,scale50,norm,combine_grids,seed_for,synthetic
from research.course.p3_readout import normal_threshold

OUT=ROOT/'research/outputs/course_p3_af_v1'
WORK=ROOT/'runs/course_p3_af_v1'
PROTO=OUT/'execution_protocol.json'
SPLIT=ROOT/'research/outputs/p3_design_20261022/normal_split_design.json'
PARAM=ROOT/'research/outputs/course_p3_crossmodel_v1/parameters/primary.json'

def log(stage,**kw):
    obj=dict(stage=stage,time_unix=time.time(),pid=os.getpid(),**kw)
    save(WORK/'progress.json',obj);print(json.dumps(obj),flush=True)

def gpu_snapshot():
    return dict(gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.used,memory.free,utilization.gpu','--format=csv,noheader'],text=True).strip(),
                processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],text=True).strip())

def init_gpu():
    snap=gpu_snapshot()
    free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
    if free<14000:raise RuntimeError('RESOURCE_WAIT: need14GB free; do not stop other jobs')
    torch.set_num_threads(4);cv2.setNumThreads(1)
    torch.manual_seed(20261022);np.random.seed(0)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(.24)
    WORK.mkdir(parents=True,exist_ok=True)
    save(WORK/f'resource_{os.getpid()}.json',dict(snapshot=snap,torch=torch.__version__,cuda=torch.version.cuda,
                                              max_allocator_fraction=.24,interference='do not terminate other jobs; concurrent timings disclosed'))
    return snap

def check():
    p=read(PROTO)
    for name,digest in p['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise RuntimeError('FROZEN_SOURCE_CHANGED '+name)
    return p

def freeze():
    if PROTO.exists():check();return
    OUT.mkdir(parents=True,exist_ok=True);WORK.mkdir(parents=True,exist_ok=True)
    m=read(MANIFEST);s=read(SPLIT)
    for cls,spec in m['classes'].items():
        groups=s['classes'][cls];a,b=groups['normal_fit'],groups['normal_threshold']
        assert len(a)==len(b)==50 and not set(a)&set(b)
        assert set(a+b)==set(spec['calibration'])
        assert not (set(spec['test'])&set(a+b))
        for seed in SEEDS: assert not set(spec['references'][str(seed)]['4'])&set(a+b)
    sources=['scripts/course/run_p3_af.py','scripts/course/run_p3_af_pipeline.sh','docs/P3_AF_EXECUTION.md','research/course/p3_af.py','tests/test_p3_af.py',
             'research/course/models.py','research/course/common.py','research/course/metrics.py',
             'research/course/p3_readout.py','research/course/p3_crossmodel.py',
             'research/course/protocol.json',str(MANIFEST.relative_to(ROOT)),str(SPLIT.relative_to(ROOT)),
             str(PARAM.relative_to(ROOT)),'docs/P3_AF_SCREENING_PLAN.md']
    save(PROTO,dict(version='course-p3-af-v1',decision='D043_EXECUTES_D042',classes=list(m['classes']),seeds=list(SEEDS),
        conditions=list(CONDITIONS),raw_arms=list(RAW_ARMS),arms=list(ARMS),normal_fit=50,normal_threshold=50,
        threshold_rank=49,strict_threshold=True,alpha=.05,backbone_updates=0,reference_K=4,angles=list(range(0,360,45)),
        source_sha256={p:sha(ROOT/p) for p in sources},normal_groups=s['classes'],
        A=dict(scales=[448,672],bank_and_query=True,grid=48,normalization='50fit native image top1% median/IQR per scale',
               fusion='equal normalized native distances on48grid; top1% before final render',render='all448 gaussian sigma4 equivalent physical sigma6@672'),
        B=dict(pca=10,pca_seed=0,reference_rotation_mask='same pinned official PCA code as baseline',dilation_control='extra3x3 on reshaped32grid',query_mask='unchanged'),
        C=dict(families=['cutpaste','scar'],variants_per_source=8,validation_variants=4,
               source_split='lexicographic3 train1 validation within K4',backbone='frozen',architecture=[384,64,1],
               optimizer='Adam',lr=.001,batch=128,max_updates=200,validation_every=20,
               checkpoint='minimum synthetic validation BCE',seed=20261022,
               patch_label='occupancy>=.10 positive; occupancy==0 negative; omit mixed',
               generation='same source copy rectangles28:84; scars length42:112 width3:8; contrast1.1 offset+/-32; foreground>=.8; visibleMAE>=8; max32 attempts',
               shuffle='cutpaste train/validation labels independently permuted once; same optimizer and checkpoint rule',
               scoring='sigmoid head then same query keep mask; separate head-only and equal normal-standardized AD+head native grid'),
        D=dict(parameters='exact D040 primary expert/alignment parameters; new condition scores only',pixel='original corresponding AD map unchanged'),
        E=dict(fractions=[.5,.25],kcenter='exact greedy cosine float32 distances; fixed hash start; prefix nested; no projection',
               random='fixed hash permutation50%; same K4 and all original rotations',construction_cost='separately measured'),
        F=dict(deltas=[0,.25,.5,1],experts=['AD','E_mean'],rule='NG if s>tau+delta*fitIQR; OK if s<=tau-delta*fitIQR; else UNCERTAIN',
               zero='exact original strict> decision',uncertain='not TP and not correct by default'),
        stress=dict(frame='448 RGB before optional672 resize',brightness='multiply float64 round clip',
                    shift=[12,-8],image_border='reflect101',gt_border='constant0; original GT fractional-coordinate transform; cropped regions counted'),
        numerical=dict(parity_tolerance=2e-5,histogram_bins=[65536,131072],pixel_sensitivity_tolerance=.001),
        budgets=dict(target_normals=100,new_normals=0,maximum_head_updates=200,allocator_fraction=.24,single_gpu=True,
                     no_new_checkpoint_download=True,no_more_arms_after_scores=True),
        evidence='already exposed six-class development; no independent confirmation',created_unix=time.time()))
    log('FROZEN',protocol_sha256=sha(PROTO))

def audit():
    check();m=read(MANIFEST);verify_sources();files={};start=time.time()
    material=read(ROOT/'data/visa_course/materialization.json')
    needed={x for spec in m['classes'].values() for x in spec['calibration']+spec['test']}
    needed|={x for spec in m['classes'].values() for seed in SEEDS for x in spec['references'][str(seed)]['4']}
    actual={v['path']:v['sha256'] for v in material['files']}
    for name in sorted(needed):
        digest=sha(DATA/name);assert digest==actual[name],name;files[str((DATA/name).relative_to(ROOT))]=digest
    for cls,spec in m['classes'].items():
        refs={x for seed in SEEDS for x in spec['references'][str(seed)]['4']}
        feature_pairs=[(x,0) for x in spec['calibration']+spec['test']]+[(x,a) for x in refs for a in range(0,360,45)]
        for image,angle in feature_pairs:
            p=RUN/'features/common448'/f'{key(image+"|"+str(angle))}.npz'
            assert p.exists() and p.with_suffix('.json').exists()
            files[str(p.relative_to(ROOT))]=sha(p);files[str(p.with_suffix('.json').relative_to(ROOT))]=sha(p.with_suffix('.json'))
        for cid in ['ac_common448']+[f'ad_common448_k4_s{x}' for x in SEEDS]:
            for image in spec['calibration']+spec['test']:
                p=RUN/'predictions'/cid/cls/f'{key(image)}.npz';info=read(p.with_suffix('.json'))
                digest=sha(p);assert digest==info['map_sha256'] and info['image']==image
                files[str(p.relative_to(ROOT))]=digest
        log('AUDIT',class_name=cls,files=len(files))
    with gzip.open(OUT/'input_inventory.json.gz','wt') as f:json.dump(files,f)
    save(OUT/'input_audit.json',dict(status='PASS',files=len(files),raw_image_count=len(needed),
        inventory_sha256=sha(OUT/'input_inventory.json.gz'),seconds=time.time()-start,
        historical_feature_integrity='metadata lacked historic feature SHA; current feature identity frozen now',gt_decode_calls=0))

def source_rgb(image):
    return np.load(RUN/'rgb448'/f'{key(image)}.npy')

class Engine:
    def __init__(self):
        self.wrapper=load_dino()
        from src.utils import rotate_image
        self.rotate=rotate_image
    def mask(self,f,grid):
        np.random.seed(0)
        return self.wrapper.compute_background_mask(f,grid,threshold=10,masking_type=True).reshape(grid)
    def feature(self,image,condition='clean',size=448,angle=0,synthetic_spec=None):
        tag='|'.join(map(str,[image,condition,size,angle,synthetic_spec]))
        dest=WORK/'features'/f'{key(tag)}.npz';meta=dest.with_suffix('.json')
        if dest.exists() and meta.exists():
            with np.load(dest) as z:return z['features'],z['keep'].astype(bool),read(meta)
        old=RUN/'features/common448'/f'{key(image+"|"+str(angle))}.npz'
        encoder=0.;gen=None
        if condition=='clean' and size==448 and synthetic_spec is None:
            with np.load(old) as z:f=z['features'].astype(np.float32);grid=tuple(z['grid'])
            inherited=sha(old)
        else:
            rgb=stress(source_rgb(image),condition)
            if synthetic_spec is not None:
                orig,keep,_=self.feature(image)
                rgb,occ,gen=synthetic(rgb,keep,*synthetic_spec,image)
            if angle:rgb=self.rotate(rgb,angle)
            if size!=448:rgb=cv2.resize(rgb,(size,size),interpolation=cv2.INTER_LINEAR)
            tensor=TF.normalize(TF.to_tensor(rgb),(.485,.456,.406),(.229,.224,.225))
            torch.cuda.synchronize();t=time.perf_counter();f=self.wrapper.extract_features(tensor).astype(np.float32)
            torch.cuda.synchronize();encoder=time.perf_counter()-t;grid=(size//14,size//14);inherited=None
            time.sleep(.005)
        t=time.perf_counter();keep=self.mask(f,grid);mask_seconds=time.perf_counter()-t
        dest.parent.mkdir(parents=True,exist_ok=True)
        values=dict(features=f,keep=keep.astype(np.uint8))
        if synthetic_spec is not None:values['occupancy']=occ
        np.savez(dest,**values)
        info=dict(image=image,condition=condition,size=size,angle=angle,synthetic_spec=synthetic_spec,
                  encoder_seconds=encoder,new_forward=int(inherited is None),inherited_sha256=inherited,
                  mask_seconds=mask_seconds,sha256=sha(dest),generation=gen)
        save(meta,info)
        return f,keep,info

def exact_coreset(bank):
    n=len(bank);t=time.perf_counter();torch.cuda.synchronize()
    # Full Gram fits <=4GiB for32768 reference vectors. Exact cosine, no projection.
    distance=(1-bank@bank.T).clamp_min_(0)
    current=seed_for('af-kcenter-v1',n,float(bank[0,0]))%n
    closest=torch.full((n,),float('inf'),device='cuda');indices=[]
    for _ in range(n//2):
        indices.append(current)
        torch.minimum(closest,distance[current],out=closest)
        closest[current]=-1
        current=int(torch.argmax(closest))
    torch.cuda.synchronize();seconds=time.perf_counter()-t
    del distance,closest
    return np.asarray(indices,dtype=np.int32),seconds

def banks():
    check();init_gpu();e=Engine();m=read(MANIFEST);cost=[]
    for cls,spec in m['classes'].items():
        for seed in SEEDS:
            dest=WORK/'banks'/cls/f'{seed}.npz'
            if dest.exists():continue
            refs=spec['references'][str(seed)]['4'];fs=[];mask=[];dil=[];hi=[]
            for image in refs:
                for angle in range(0,360,45):
                    f,k,_=e.feature(image,angle=angle);fs.append(f);mask.append(k.ravel())
                    dil.append(cv2.dilate(k.astype(np.uint8),np.ones((3,3),np.uint8)).ravel().astype(bool))
                    h,_,_=e.feature(image,size=672,angle=angle);hi.append(h)
            bank=F.normalize(torch.from_numpy(np.concatenate(fs)).cuda(),dim=1)
            high=F.normalize(torch.from_numpy(np.concatenate(hi)).cuda(),dim=1)
            ids,seconds=exact_coreset(bank)
            rng=np.random.default_rng(seed_for('af-random-bank-v1',cls,seed))
            dest.parent.mkdir(parents=True,exist_ok=True)
            np.savez(dest,bank=bank.cpu().numpy(),high=high.cpu().numpy(),Bmask=np.flatnonzero(np.concatenate(mask)),
                     Bdilate=np.flatnonzero(np.concatenate(dil)),E50=ids,E25=ids[:len(bank)//4],
                     Erandom=rng.permutation(len(bank))[:len(bank)//2].astype(np.int32))
            if not np.concatenate(mask).any():raise RuntimeError('EMPTY_FOREGROUND_BANK '+cls)
            info=dict(class_name=cls,seed=seed,references=refs,full_items=len(bank),high_items=len(high),
                      Bmask_items=int(np.concatenate(mask).sum()),Bdilate_items=int(np.concatenate(dil).sum()),
                      coreset_seconds=seconds,peak_gpu_bytes=torch.cuda.max_memory_allocated(),sha256=sha(dest),
                      resources=gpu_snapshot())
            save(dest.with_suffix('.json'),info);cost.append(info)
            log('BANK',class_name=cls,seed=seed,coreset_seconds=seconds)
            del bank,high;torch.cuda.empty_cache()
    save(OUT/'banks_complete.json',dict(status='COMPLETE',files=18))

def head():return nn.Sequential(nn.Linear(384,64),nn.ReLU(),nn.Linear(64,1))

def synthetic_data(e,images,family,count):
    features=[];labels=[]
    for image in images:
        f,_,_=e.feature(image);features.append(f);labels.append(np.zeros(len(f),np.float32))
        for index in range(count):
            f,_,_=e.feature(image,synthetic_spec=(family,index))
            tag='|'.join(map(str,[image,'clean',448,0,(family,index)]))
            with np.load(WORK/'features'/f'{key(tag)}.npz') as z:occ=z['occupancy'].ravel()
            valid=(occ==0)|(occ>=.1);features.append(f[valid]);labels.append((occ[valid]>=.1).astype(np.float32))
    return np.concatenate(features),np.concatenate(labels)

def synth():
    check();init_gpu();e=Engine();m=read(MANIFEST)
    for cls,spec in m['classes'].items():
        for seed in SEEDS:
            refs=sorted(spec['references'][str(seed)]['4'])
            for family in ('cutpaste','scar','shuffle'):
                dest=WORK/'heads'/cls/f'{seed}_{family}.pt'
                if dest.exists() and dest.with_suffix('.json').exists():continue
                source='cutpaste' if family=='shuffle' else family
                x,y=synthetic_data(e,refs[:3],source,8);vx,vy=synthetic_data(e,refs[3:],source,4)
                rng=np.random.default_rng(20261022)
                true_vy=vy.copy()
                if family=='shuffle':y=rng.permutation(y);vy=rng.permutation(vy)
                x=torch.from_numpy(x).cuda();vx=torch.from_numpy(vx).cuda()
                y=torch.from_numpy(y).cuda();vy=torch.from_numpy(vy).cuda()
                torch.manual_seed(20261022);net=head().cuda();opt=torch.optim.Adam(net.parameters(),lr=.001)
                pos=torch.where(y==1)[0];neg=torch.where(y==0)[0];assert len(pos) and len(neg)
                best=float('inf');history=[];state=None;t=time.perf_counter()
                for step in range(1,201):
                    idx=torch.cat((pos[torch.randint(len(pos),(64,),device='cuda')],neg[torch.randint(len(neg),(64,),device='cuda')]))
                    net.train();loss=F.binary_cross_entropy_with_logits(net(x[idx]).squeeze(1),y[idx]);opt.zero_grad();loss.backward();opt.step()
                    if step%20==0:
                        net.eval()
                        with torch.no_grad():val=float(F.binary_cross_entropy_with_logits(net(vx).squeeze(1),vy))
                        history.append(dict(step=step,loss=float(loss),validation_bce=val))
                        if val<best:best=val;state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()};best_step=step
                torch.cuda.synchronize();elapsed=time.perf_counter()-t
                dest.parent.mkdir(parents=True,exist_ok=True);torch.save(state,dest)
                net.load_state_dict(state);net.eval()
                with torch.no_grad():pred=net(vx).sigmoid().squeeze(1).cpu().numpy()
                save(dest.with_suffix('.json'),dict(class_name=cls,seed=seed,family=family,train_sources=refs[:3],validation_sources=refs[3:],
                      updates=200,selected_step=best_step,validation_bce=best,training_seconds=elapsed,
                      parameters=sum(p.numel() for p in net.parameters()),history=history,
                      true_synthetic_validation_accuracy=float(((pred>.5)==true_vy).mean()),
                      synthetic_positives=int(true_vy.sum()),state_sha256=sha(dest),backbone_updates=0))
                log('HEAD',class_name=cls,seed=seed,family=family,seconds=elapsed)
                del net,opt,x,y,vx,vy;torch.cuda.empty_cache()
            transfer=[]
            from sklearn.metrics import average_precision_score,roc_auc_score
            for target in ['cutpaste','scar']:
                vx,vy=synthetic_data(e,refs[3:],target,4);vx=torch.from_numpy(vx).cuda()
                for family in ['cutpaste','scar','shuffle']:
                    net=head().cuda();net.load_state_dict(torch.load(WORK/'heads'/cls/f'{seed}_{family}.pt',map_location='cuda',weights_only=True));net.eval()
                    with torch.no_grad():v=net(vx).sigmoid().squeeze(1).cpu().numpy()
                    transfer.append(dict(source=family,target=target,auroc=float(roc_auc_score(vy,v)),ap=float(average_precision_score(vy,v))))
                    del net
                del vx
            save(WORK/'heads'/cls/f'{seed}_transfer.json',transfer)
    save(OUT/'heads_complete.json',dict(status='COMPLETE',heads=54,updates_per_head=200))

def raw_path(seed,cls,image,condition):
    return WORK/'raw'/str(seed)/cls/f'{key(image+"|"+condition)}.npz'

def old_prediction(cid,cls,image):
    p=RUN/'predictions'/cid/cls/f'{key(image)}.npz'
    return p,read(p.with_suffix('.json'))

def raw_samples(spec):
    return [(image,'calibration','clean') for image in spec['calibration']]+[(image,'test',c) for image in spec['test'] for c in CONDITIONS]

def score_ad():
    check();init_gpu();e=Engine();m=read(MANIFEST);parity=[]
    for cls,spec in m['classes'].items():
        bs={};hs={}
        for seed in SEEDS:
            with np.load(WORK/'banks'/cls/f'{seed}.npz') as z:
                bs[seed]={k:torch.from_numpy(z[k]).cuda() for k in ['bank','high','Bmask','Bdilate','E50','E25','Erandom']}
            hs[seed]={}
            for family in ['cutpaste','scar','shuffle']:
                net=head().cuda();net.load_state_dict(torch.load(WORK/'heads'/cls/f'{seed}_{family}.pt',map_location='cuda',weights_only=True))
                hs[seed][family]=net.eval().requires_grad_(False)
        for i,(image,role,condition) in enumerate(raw_samples(spec)):
            if all(raw_path(seed,cls,image,condition).with_suffix('.json').exists() for seed in SEEDS):continue
            f,keep,fi=e.feature(image,condition);h,hkeep,hi=e.feature(image,condition,size=672)
            q=F.normalize(torch.from_numpy(f).cuda(),dim=1);qh=F.normalize(torch.from_numpy(h).cuda(),dim=1)
            for seed in SEEDS:
                dest=raw_path(seed,cls,image,condition)
                if dest.with_suffix('.json').exists():continue
                b=bs[seed];torch.cuda.synchronize();start=time.perf_counter()
                sim=q@b['bank'].T
                arrays={'AD':np.where(keep,(1-sim.max(1).values).clamp_min(0).cpu().numpy().reshape(32,32),0).astype(np.float32)}
                for arm in ['Bmask','Bdilate','E50','E25','Erandom']:
                    arrays[arm]=np.where(keep,(1-sim[:,b[arm]].max(1).values).clamp_min(0).cpu().numpy().reshape(32,32),0).astype(np.float32)
                del sim
                arrays['A672']=np.where(hkeep,(1-(qh@b['high'].T).max(1).values).clamp_min(0).cpu().numpy().reshape(48,48),0).astype(np.float32)
                arrays['Ainterp']=cv2.resize(arrays['AD'],(48,48),interpolation=cv2.INTER_LINEAR)
                with torch.inference_mode():
                    for family in hs[seed]:
                        a=hs[seed][family](torch.from_numpy(f).cuda()).sigmoid().squeeze(1).cpu().numpy().reshape(32,32)
                        arrays['H'+family]=np.where(keep,a,0).astype(np.float32)
                torch.cuda.synchronize();seconds=time.perf_counter()-start
                gs={arm:top(a) for arm,a in arrays.items()}
                if condition=='clean':
                    op,om=old_prediction(f'ad_common448_k4_s{seed}',cls,image)
                    with np.load(op) as z:
                        error=float(np.max(np.abs(arrays['AD']-z['native'])))
                        if error>2e-5:raise RuntimeError(f'OLD_NATIVE_PARITY {cls} {seed} {image} {error}')
                        arrays['AD']=z['native'].copy();arrays['Ainterp']=cv2.resize(arrays['AD'],(48,48),interpolation=cv2.INTER_LINEAR)
                    gs['AD']=float(om['score']);gs['Ainterp']=top(arrays['Ainterp'])
                    if i<2:parity.append(dict(class_name=cls,seed=seed,image=image,max_abs=error))
                dest.parent.mkdir(parents=True,exist_ok=True);np.savez(dest,**arrays)
                save(dest.with_suffix('.json'),dict(image=image,class_name=cls,seed=seed,condition=condition,role=role,
                     scores=gs,scoring_seconds=seconds,features=[fi,hi],sha256=sha(dest),keep_fraction=float(keep.mean()),
                     peak_gpu_bytes=torch.cuda.max_memory_allocated()))
            if i%20==0:log('SCORE_AD',class_name=cls,completed=i+1,total=len(raw_samples(spec)))
        del bs,hs,q,qh;torch.cuda.empty_cache()
    save(OUT/'ad_complete.json',dict(status='COMPLETE',raw_predictions=13320,parity=parity))

def ac_path(cls,image,condition):return WORK/'ac'/cls/f'{key(image+"|"+condition)}.npz'

def score_ac():
    check();init_gpu();m=read(MANIFEST);model,prompt=load_ac()
    from AnomalyCLIP_lib import compute_similarity,get_similarity_map
    with torch.inference_mode():
        prompts,tokens,compound=prompt(cls_id=None);text=model.encode_text_learn(prompts,tokens,compound).float()
        text=F.normalize(torch.stack(torch.chunk(text,2,0),dim=1),dim=-1)
        for cls,spec in m['classes'].items():
            for i,(image,role,c) in enumerate(raw_samples(spec)):
                dest=ac_path(cls,image,c)
                if dest.with_suffix('.json').exists():continue
                if c=='clean':
                    op,info=old_prediction('ac_common448',cls,image)
                    save(dest.with_suffix('.json'),dict(image=image,class_name=cls,condition=c,role=role,
                         global_score=info['score'],inherited=str(op.relative_to(ROOT)),sha256=info['map_sha256'],encoder_seconds=0,new_forward=0))
                    continue
                rgb=stress(source_rgb(image),c)
                tensor=TF.normalize(TF.to_tensor(rgb),(.48145466,.4578275,.40821073),(.26862954,.26130258,.27577711))[None].cuda()
                torch.cuda.synchronize();start=time.perf_counter()
                g,patches=model.encode_image(tensor,[24],DPAM_layer=20);g=F.normalize(g,dim=-1)
                score=float(((g@text.permute(0,2,1))/.07).softmax(-1)[0,0,1]);maps=[]
                for patch in patches:
                    sim,_=compute_similarity(F.normalize(patch,dim=-1),text[0]);sm=get_similarity_map(sim[:,1:,:],448)
                    maps.append((sm[...,1]+1-sm[...,0])/2)
                a=torch.stack(maps).sum(0)[0].cpu().numpy();a=gaussian_filter(a,4).astype(np.float32)
                torch.cuda.synchronize();seconds=time.perf_counter()-start
                dest.parent.mkdir(parents=True,exist_ok=True);np.savez(dest,map=a)
                save(dest.with_suffix('.json'),dict(image=image,class_name=cls,condition=c,role=role,global_score=score,
                     sha256=sha(dest),encoder_seconds=seconds,new_forward=1,peak_gpu_bytes=torch.cuda.max_memory_allocated()))
                if i%20==0:log('SCORE_AC',class_name=cls,completed=i+1,total=len(raw_samples(spec)))
                time.sleep(.005)
    save(OUT/'ac_complete.json',dict(status='COMPLETE',new_forwards=2880))

def ac_map(cls,image,condition):
    dest=ac_path(cls,image,condition);info=read(dest.with_suffix('.json'))
    path=ROOT/info['inherited'] if 'inherited' in info else dest
    with np.load(path) as z:a=z['map'].copy()
    return a,info

def expert(g,l,parameters):
    fit=parameters['fit'];p=max(float(norm(g,fit['global'])),float(norm(l,fit['local'])))
    return p,float(norm(p,parameters['alignment']))

def raw_records():
    m=read(MANIFEST)
    for cls,spec in m['classes'].items():
        for seed in SEEDS:
            for image,role,c in raw_samples(spec):
                yield cls,seed,image,role,c,raw_path(seed,cls,image,c)

def finalize():
    check();m=read(MANIFEST);splits=read(SPLIT)['classes'];old=read(PARAM);fits={};records=[];paths={}
    assert read(OUT/'ad_complete.json')['status']=='COMPLETE' and read(OUT/'ac_complete.json')['status']=='COMPLETE'
    for cls,spec in m['classes'].items():
        fits[cls]={}
        for seed in SEEDS:
            gs={arm:[] for arm in RAW_ARMS}
            for image in splits[cls]['normal_fit']:
                info=read(raw_path(seed,cls,image,'clean').with_suffix('.json'))
                for arm in gs:gs[arm].append(info['scores'][arm])
            fits[cls][str(seed)]={arm:scale50(v) for arm,v in gs.items()}
    save(OUT/'normal_fits.json',fits)
    for cls,seed,image,role,c,path in raw_records():
        meta=read(path.with_suffix('.json'));assert meta['sha256']==sha(path)
        with np.load(path) as z:grids={name:z[name] for name in RAW_ARMS}
        fit=fits[cls][str(seed)];gs=meta['scores'].copy()
        grids['Amulti']=combine_grids(grids['AD'],grids['A672'],fit['AD'],fit['A672'],48)
        for family in ['cutpaste','scar','shuffle']:
            grids['C'+family]=combine_grids(grids['AD'],grids['H'+family],fit['AD'],fit['H'+family],32)
        for name in ['Amulti','Ccutpaste','Cscar','Cshuffle']:gs[name]=top(grids[name])
        if c=='clean':
            op,_=old_prediction(f'ad_common448_k4_s{seed}',cls,image)
            with np.load(op) as z:admap=z['map'].copy()
        else:admap=render(grids['AD'])
        ac,ainfo=ac_map(cls,image,c);params=old[f'ad_common448_k4_s{seed}'][cls]
        ap,ua=expert(ainfo['global_score'],float(ac.max()),params['experts']['AC'])
        dp,ud=expert(gs['AD'],float(admap.max()),params['experts']['AD'])
        gs.update(AD_P=dp,AC=ainfo['global_score'],AC_P=ap,E_mean=(ua+ud)/2,E_max=max(ua,ud),E_soft=float(np.logaddexp(ua,ud)-np.log(2)))
        records.append(dict(class_name=cls,seed=seed,image=image,role=role,condition=c,scores=gs,ad_map_max=float(admap.max()),
                            ac_map_max=float(ac.max()),raw_sha256=meta['sha256']))
        paths[str(path.relative_to(ROOT))]=meta['sha256']
    thresholds={}
    for cls in m['classes']:
        thresholds[cls]={}
        for seed in SEEDS:
            rr=[r for r in records if r['class_name']==cls and r['seed']==seed and r['condition']=='clean']
            cal=[r for r in rr if r['image'] in splits[cls]['normal_threshold']]
            thresholds[cls][str(seed)]={a:normal_threshold([r['scores'][a] for r in cal]) for a in ARMS}
            # F uses independently fitted score IQR for E_mean, never test margins.
            fitrows=[r for r in rr if r['image'] in splits[cls]['normal_fit']]
            fits[cls][str(seed)]['E_mean']=scale50([r['scores']['E_mean'] for r in fitrows])
            for a in ['AD_P','AC_P','E_mean','E_max','E_soft']:
                assert abs(thresholds[cls][str(seed)][a]-old[f'ad_common448_k4_s{seed}'][cls]['thresholds'][a])<2e-5,(cls,seed,a)
    save(OUT/'normal_fits.json',fits);save(OUT/'thresholds.json',thresholds)
    with gzip.GzipFile(filename=str(OUT/'scores.json.gz'),mode='wb',mtime=0) as f:f.write(json.dumps(records,allow_nan=False).encode())
    with gzip.open(OUT/'raw_inventory.json.gz','wt') as f:json.dump(paths,f)
    features=list((WORK/'features').glob('*.json'));feature_info=[read(p) for p in features]
    save(OUT/'score_receipt.json',dict(status='SCORES_FROZEN_BEFORE_LABEL_EVALUATION',records=len(records),
        protocol_sha256=sha(PROTO),scores_sha256=sha(OUT/'scores.json.gz'),fits_sha256=sha(OUT/'normal_fits.json'),
        thresholds_sha256=sha(OUT/'thresholds.json'),raw_inventory_sha256=sha(OUT/'raw_inventory.json.gz'),
        new_dino_forwards=sum(v['new_forward'] for v in feature_info),new_ac_forwards=2880,head_count=54,
        real_gt_decode_calls=0,resources=gpu_snapshot(),completed_unix=time.time()))
    log('SCORES_FROZEN',records=len(records))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['freeze','audit','banks','synth','score-ad','score-ac','finalize'])
    args=parser.parse_args()
    {'freeze':freeze,'audit':audit,'banks':banks,'synth':synth,'score-ad':score_ad,'score-ac':score_ac,'finalize':finalize}[args.stage]()
