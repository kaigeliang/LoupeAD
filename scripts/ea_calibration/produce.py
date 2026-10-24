"""Score only frozen extra normal IDs and normal parity controls; never test GT."""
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
    budget=read(ROOT/'research/outputs/p3_direction_d041/normal_budget_plan.json');params=read(CM/'parameters/primary.json');features=gz(ROOT/'research/outputs/course_p3_readout_v1/scalar_features.json.gz')
    old={(r['configuration'],r['image']):r for r in features};oldaf={(r['class_name'],r['seed'],r['image']):r for r in gz(AF/'scores.json.gz') if r['condition']=='clean'}
    images={};parity_ids={}
    for cls,sp in budget['classes'].items():
        pp=params['ad_common448_k4_s17'][cls]
        parity_ids[cls]=sorted(pp['normal_fit'])[:1]+sorted(pp['normal_threshold'])[:2]
        images[cls]=parity_ids[cls]+sp['additional_threshold_ids']
    with (preflight/'images.csv').open() as f:content={r['image']:r for r in csv.DictReader(f)}
    def rgb(image):
        path=base/'data/visa_course/raw'/image;assert sha(path)==content[image]['sha256']
        return np.asarray(Image.open(path).convert('RGB').resize((448,448),Image.Resampling.BILINEAR)).copy()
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
                row=dict(configuration=f'ad_common448_k4_s{seed}',class_name=cls,image=image,role='parity' if image in parity_ids[cls] else 'additional_threshold',global_score=g,local_max=float(amap.max()),top1=top)
                if row['role']=='parity':
                    orig=old[row['configuration'],image];errs={a:abs(row[a]-orig[a]) for a in ('global_score','local_max','top1')};assert max(errs.values())<2e-5,(image,errs);parity.append(dict(configuration=row['configuration'],image=image,errors=errs))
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
                row=dict(configuration='ac_common448',class_name=cls,image=image,role='parity' if image in parity_ids[cls] else 'additional_threshold',global_score=score,local_max=float(amap.max()),top1=float(np.partition(flat,len(flat)-2007)[-2007:].mean()))
                if row['role']=='parity':
                    orig=old[row['configuration'],image];errs={a:abs(row[a]-orig[a]) for a in ('global_score','local_max','top1')};assert max(errs.values())<2e-5,(image,errs);parity.append(dict(configuration=row['configuration'],image=image,errors=errs))
                records.append(row)
                if i%20==0:print('AC',cls,i+1,len(ids),'elapsed',round(time.time()-began),flush=True)
                assert time.time()-began<3600,'WALL_CAP';time.sleep(.02)
    lookup={(r['configuration'],r['image']):r for r in records};scored=[];final_parity=[]
    for cls,ids in images.items():
        for seed in SEEDS:
            cid=f'ad_common448_k4_s{seed}'
            for image in ids:
                v=transform(lookup['ac_common448',image],lookup[cid,image],params[cid][cls])
                if image in parity_ids[cls]:
                    prior=oldaf[cls,seed,image];err=max(abs(v[a]-prior['scores'][a]) for a in ('E_mean','AD_P'));assert err<.002,(cls,seed,image,err)
                    for a in ('E_mean','AD_P'):assert (v[a]>params[cid][cls]['thresholds'][a])==(prior['scores'][a]>params[cid][cls]['thresholds'][a])
                    final_parity.append(dict(class_name=cls,seed=seed,image=image,max_score_error=err))
                scored.append(dict(class_name=cls,seed=seed,image=image,role=lookup[cid,image]['role'],scores=v))
    assert len(records)==3744 and len(scored)==2808
    save(out/'scalar_features.json',records);save(out/'scores.json',scored);save(out/'parity.json',dict(scalars=parity,transformed=final_parity));save(out/'source_pins.json',source_pins)
    save(out/'receipt.json',dict(status='NORMAL_SCORES_SEALED',source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),plan_sha256=sha(OUT/'plan.json'),preflight_sha256=sha(preflight/'receipt.json'),normal_images=918,parity_images=18,encoder_forwards=forwards,GT_open_calls=0,device='cuda:0',shared_gpu=bool(occupied),elapsed_seconds=time.time()-began,peak_gpu_bytes=torch.cuda.max_memory_allocated(),artifacts={p.name:sha(p) for p in out.iterdir()},no_test_score_updates=True,no_map_updates=True))
    print('NORMAL_SCORES_SEALED',time.time()-began,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('base','preflight','out'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--allow-shared-gpu',action='store_true');main(**vars(p.parse_args()))
