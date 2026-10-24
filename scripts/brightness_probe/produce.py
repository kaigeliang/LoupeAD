"""Fixed fit50 paired brightness probe; no test score or label reads."""
import os
os.environ.setdefault('XFORMERS_DISABLED','1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import sys,argparse,time,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.ea_calibration.common import *

def main(base,preflight,out,allow_shared_gpu=False):
    import torch,cv2
    from torch.nn import functional as F
    from torchvision.transforms import functional as TF
    from PIL import Image
    from scipy.ndimage import gaussian_filter
    check();began=time.time();assert not out.exists()
    protocol=read(ROOT/'research/outputs/course_p3_brightness_probe_v1/plan.json')
    for name,h in protocol['source_sha256'].items():assert sha(ROOT/name)==h,name
    gpu_uuid=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    assert gpu_uuid=='GPU-33996de9-eec4-e94b-5ce9-97e14150f401'
    free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip());assert free>=14336
    audit=read(preflight/'receipt.json');assert audit['status']=='PASS_ID_AND_EXACT_CONTENT'
    for n,h in audit['artifacts'].items():assert sha(preflight/n)==h
    occupied=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],text=True).strip()
    if occupied and not allow_shared_gpu:raise RuntimeError('GPU_BUSY; shared execution requires user authorization')
    util=int(subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu','--format=csv,noheader,nounits'],text=True).strip())
    if util>5 and not allow_shared_gpu:raise RuntimeError('GPU_BUSY_UTILIZATION')
    torch.set_num_threads(2);cv2.setNumThreads(1);torch.manual_seed(20261024);np.random.seed(0)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(.20);out.mkdir(parents=True)
    save(out/'resource_start.json',dict(pid=os.getpid(),shared_authorized=allow_shared_gpu,existing_processes=occupied,gpu=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,name,memory.used,utilization.gpu','--format=csv'],text=True),max_allocator_fraction=.20))
    # Original loaders use ROOT; point their read-only model paths at the verified source repository.
    from research.course import models
    for relative in ('research/course/source_snapshots.json','scripts/p1/run_diagnostic.py'):
        assert sha(base/relative)==sha(ROOT/relative),('REMOTE_SOURCE_DRIFT',relative)
    models.ROOT=base;models.verify_sources()
    params=read(CM/'parameters/primary.json');images={};parity_ids={};photo={}
    for cls,ids in protocol['normal_ids'].items():
        for seed in SEEDS:assert sorted(params[f'ad_common448_k4_s{seed}'][cls]['normal_fit'])==ids
        parity_ids[cls]=[]
        images[cls]=[i+'|'+c for i in ids for c in ('dim_070','bright_130')]
    with (preflight/'images.csv').open() as f:content={r['image']:r for r in csv.DictReader(f)}
    from research.course.p3_af import stress
    def rgb(token):
        image,condition=token.split('|');path=base/'data/visa_course/raw'/image;assert sha(path)==content[image]['sha256']
        clean=np.asarray(Image.open(path).convert('RGB').resize((448,448),Image.Resampling.BILINEAR)).copy()
        changed=stress(clean,condition)
        lum=lambda x:float((x.astype(np.float64)/255@np.array([.2126,.7152,.0722])).mean())
        photo[token]=dict(clean_luminance=lum(clean),changed_luminance=lum(changed))
        return changed
    records=[];parity=[];banks=read(AF/'banks_metadata.json');bpins={(r['class_name'],r['seed']):r['sha256'] for r in banks};source_pins={};forwards={'DINO':0,'AC':0}
    wrapper=models.load_dino()
    for cls,ids in images.items():
        bs={}
        for seed in SEEDS:
            bp=base/'runs/course_p3_af_v1/banks'/cls/f'{seed}.npz';assert sha(bp)==bpins[cls,seed];source_pins[str(bp)]=bpins[cls,seed]
            with np.load(bp) as z:bs[seed]=torch.from_numpy(z['bank']).cuda()
        for i,image in enumerate(ids):
            tensor=TF.normalize(TF.to_tensor(rgb(image)),(.485,.456,.406),(.229,.224,.225))
            f=wrapper.extract_features(tensor).astype(np.float32);forwards['DINO']+=1
            np.random.seed(0);keep=wrapper.compute_background_mask(f,(32,32),threshold=10,masking_type=True).reshape(32,32)
            q=F.normalize(torch.from_numpy(f).cuda(),dim=1)
            for seed in SEEDS:
                distance=torch.cat([(1-(chunk@bs[seed].T).max(1).values).clamp_min(0) for chunk in q.split(512)]).cpu().numpy().reshape(32,32)
                native=np.where(keep,distance,0).astype(np.float64)
                amap=gaussian_filter(cv2.resize(native,(448,448),interpolation=cv2.INTER_LINEAR),4).astype(np.float32)
                flat=native.ravel();g=float(np.partition(flat,len(flat)-10)[-10:].mean());flat=amap.astype(np.float64).ravel();top=float(np.partition(flat,len(flat)-2007)[-2007:].mean())
                row=dict(configuration=f'ad_common448_k4_s{seed}',class_name=cls,image=image,role='normal_fit_probe',global_score=g,local_max=float(amap.max()),top1=top)
                records.append(row)
            if i%20==0:print('DINO',cls,i+1,len(ids),'elapsed',round(time.time()-began),flush=True)
            assert time.time()-began<3600,'WALL_CAP';time.sleep(.02)
        del bs,q;torch.cuda.empty_cache()
    del wrapper;torch.cuda.empty_cache()
    # Seal first stage so errors remain auditable and do not silently trigger full reruns.
    save(out/'dino_scalars.json',records)
    model,prompt=models.load_ac()
    from AnomalyCLIP_lib import compute_similarity,get_similarity_map
    with torch.inference_mode():
        prompts,tokens,compound=prompt(cls_id=None);text=model.encode_text_learn(prompts,tokens,compound).float();text=F.normalize(torch.stack(torch.chunk(text,2,0),dim=1),dim=-1)
        for cls,ids in images.items():
            for i,image in enumerate(ids):
                tensor=TF.normalize(TF.to_tensor(rgb(image)),(.48145466,.4578275,.40821073),(.26862954,.26130258,.27577711))[None].cuda()
                g,patches=model.encode_image(tensor,[24],DPAM_layer=20);forwards['AC']+=1;g=F.normalize(g,dim=-1)
                score=float(((g@text.permute(0,2,1))/.07).softmax(-1)[0,0,1]);maps=[]
                for patch in patches:
                    sim,_=compute_similarity(F.normalize(patch,dim=-1),text[0]);sm=get_similarity_map(sim[:,1:,:],448);maps.append((sm[...,1]+1-sm[...,0])/2)
                amap=gaussian_filter(torch.stack(maps).sum(0)[0].cpu().numpy(),4).astype(np.float32);flat=amap.astype(np.float64).ravel()
                row=dict(configuration='ac_common448',class_name=cls,image=image,role='normal_fit_probe',global_score=score,local_max=float(amap.max()),top1=float(np.partition(flat,len(flat)-2007)[-2007:].mean()))
                records.append(row)
                if i%20==0:print('AC',cls,i+1,len(ids),'elapsed',round(time.time()-began),flush=True)
                assert time.time()-began<3600,'WALL_CAP';time.sleep(.02)
    save(out/'scalar_features.json',records)
    lookup={(r['configuration'],r['image']):r for r in records};scored=[]
    for cls,ids in images.items():
        for seed in SEEDS:
            cid=f'ad_common448_k4_s{seed}'
            for token in ids:
                v=transform(lookup['ac_common448',token],lookup[cid,token],params[cid][cls])
                image,condition=token.split('|')
                scored.append(dict(class_name=cls,seed=seed,image=image,condition=condition,role='normal_fit_probe',scores=v,**photo[token]))
    assert len(records)==2400 and len(scored)==1800
    assert forwards=={'DINO':600,'AC':600}
    save(out/'scores.json',scored);save(out/'source_pins.json',source_pins)
    save(out/'receipt.json',dict(status='NORMAL_PROBE_SEALED',source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),plan_sha256=sha(ROOT/'research/outputs/course_p3_brightness_probe_v1/plan.json'),preflight_sha256=sha(preflight/'receipt.json'),unique_normal_images=300,transformed_images=600,encoder_forwards=forwards,GT_open_calls=0,test_score_reads=0,device='cuda:0',shared_gpu=bool(occupied),elapsed_seconds=time.time()-began,peak_gpu_bytes=torch.cuda.max_memory_allocated(),artifacts={p.name:sha(p) for p in out.iterdir()},no_test_score_updates=True,no_map_updates=True))
    print('NORMAL_PROBE_SEALED',time.time()-began,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('base','preflight','out'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--allow-shared-gpu',action='store_true');main(**vars(p.parse_args()))
