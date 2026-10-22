"""Fresh batch1 timing of fixed D043 methods; no real masks or labels."""
import os
os.environ.setdefault('XFORMERS_DISABLED','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('OMP_NUM_THREADS','4');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torchvision.transforms import functional as TF
from research.course.common import read,save,sha,MANIFEST
from research.course.models import load_ac,rgb
from research.course.p3_af import SEEDS,top,render,combine_grids,norm,selective
from scripts.course.run_p3_af import OUT,WORK,Engine,init_gpu,gpu_snapshot,head,expert,PARAM
from scripts.course.evaluate_p3_af import csvwrite

def main(mode):
    if mode=='selective':
        fits=read(OUT/'normal_fits.json');tau=read(OUT/'thresholds.json');rows=[]
        for cls in fits:
            for seed in SEEDS:
                for arm in ['AD','E_mean']:
                    t=tau[cls][str(seed)][arm];s=fits[cls][str(seed)][arm]['scale']
                    for delta in [0,.25,.5,1]:
                        times=[]
                        for i in range(1020):
                            v=np.asarray([t+[-.5,0,.5,2][i%4]*s]);start=time.perf_counter();selective(v,t,s,delta)
                            duration=time.perf_counter()-start
                            if i>=20:times.append(duration*1e6)
                        rows.append(dict(class_name=cls,seed=seed,arm=arm,delta=delta,mean_dispatch_us=float(np.mean(times)),p95_dispatch_us=float(np.quantile(times,.95))))
        csvwrite(OUT/'benchmark_selective.csv',rows)
        save(OUT/'benchmark_selective_receipt.json',dict(status='COMPLETE',rows=len(rows),calls_per_row=1000,source_sha256=sha(Path(__file__)),gpu=False))
        return
    initial=init_gpu();m=read(MANIFEST);fits=read(OUT/'normal_fits.json');old=read(PARAM)
    rows=[];e=Engine() if mode!='ac' else None
    if mode in ('ac','joint'):
        model,prompt=load_ac()
        from AnomalyCLIP_lib import compute_similarity,get_similarity_map
        with torch.inference_mode():
            p,t,c=prompt(cls_id=None);text=model.encode_text_learn(p,t,c).float()
            text=F.normalize(torch.stack(torch.chunk(text,2,0),dim=1),dim=-1)
    arms=(['AD','A672','Ainterp','Amulti','Bmask','Bdilate','E50','E25','Erandom','Ccutpaste','Cscar','Cshuffle'] if mode=='dino'
          else ['AC'] if mode=='ac' else ['E_mean','E_max','E_soft'])
    for cls,spec in m['classes'].items():
        images=[spec['test'][i] for i in np.linspace(0,len(spec['test'])-1,8,dtype=int)]
        seeds=SEEDS if mode!='ac' else [17]
        for seed in seeds:
            fit=fits[cls][str(seed)]
            with np.load(WORK/'banks'/cls/f'{seed}.npz') as z:cpu={k:z[k] for k in z.files}
            for arm in arms:
                bank=high=net=None
                if mode!='ac':
                    idx=cpu[arm] if arm in ['Bmask','Bdilate','E50','E25','Erandom'] else np.arange(len(cpu['bank']))
                    if arm=='A672':bank=torch.from_numpy(cpu['high']).cuda()
                    else:bank=torch.from_numpy(cpu['bank'][idx]).cuda()
                    if arm=='Amulti':high=torch.from_numpy(cpu['high']).cuda()
                    if arm.startswith('C'):
                        net=head().cuda();net.load_state_dict(torch.load(WORK/'heads'/cls/f'{seed}_{arm[1:]}.pt',map_location='cuda',weights_only=True));net.eval()
                start_resources=gpu_snapshot()
                for j,image in enumerate(images[:2]+images):
                    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
                    source=rgb(image);torch.cuda.synchronize();encode_start=time.perf_counter()
                    if mode!='ac':
                        size=672 if arm=='A672' else 448
                        rr=cv2.resize(source,(size,size),interpolation=cv2.INTER_LINEAR) if size!=448 else source
                        tensor=TF.normalize(TF.to_tensor(rr),(.485,.456,.406),(.229,.224,.225))
                        f=e.wrapper.extract_features(tensor).astype(np.float32);keep=e.mask(f,(size//14,size//14))
                        q=F.normalize(torch.from_numpy(f).cuda(),dim=1)
                        extra=None
                        if arm=='Amulti':
                            tr=TF.normalize(TF.to_tensor(cv2.resize(source,(672,672),interpolation=cv2.INTER_LINEAR)),(.485,.456,.406),(.229,.224,.225))
                            fh=e.wrapper.extract_features(tr).astype(np.float32);kh=e.mask(fh,(48,48))
                            extra=(F.normalize(torch.from_numpy(fh).cuda(),dim=1),kh)
                    if mode in ('ac','joint'):
                        tensor=TF.normalize(TF.to_tensor(source),(.48145466,.4578275,.40821073),(.26862954,.26130258,.27577711))[None].cuda()
                        with torch.inference_mode():g,patches=model.encode_image(tensor,[24],DPAM_layer=20)
                    torch.cuda.synchronize();encoded=time.perf_counter()
                    if mode!='ac':
                        d=np.where(keep,(1-(q@bank.T).max(1).values).clamp_min(0).cpu().numpy().reshape(keep.shape),0).astype(np.float32)
                        base=d.copy()
                        if arm=='Amulti':
                            qh,kh=extra
                            dh=np.where(kh,(1-(qh@high.T).max(1).values).clamp_min(0).cpu().numpy().reshape(48,48),0)
                            d=combine_grids(d,dh,fit['AD'],fit['A672'],48)
                        if arm=='Ainterp':d=cv2.resize(d,(48,48),interpolation=cv2.INTER_LINEAR)
                        if arm.startswith('C'):
                            with torch.inference_mode():hh=net(torch.from_numpy(f).cuda()).sigmoid().squeeze(1).cpu().numpy().reshape(32,32)
                            hh=np.where(keep,hh,0)
                            d=combine_grids(d,hh,fit['AD'],fit['H'+arm[1:]],32)
                        score=top(d);amap=render(d)
                    if mode in ('ac','joint'):
                        with torch.inference_mode():
                            gg=F.normalize(g,dim=-1);ag=float(((gg@text.permute(0,2,1))/.07).softmax(-1)[0,0,1]);maps=[]
                            for patch in patches:
                                sim,_=compute_similarity(F.normalize(patch,dim=-1),text[0]);sm=get_similarity_map(sim[:,1:,:],448)
                                maps.append((sm[...,1]+1-sm[...,0])/2)
                            aa=__import__('scipy').ndimage.gaussian_filter(torch.stack(maps).sum(0)[0].cpu().numpy(),4)
                        if mode=='ac':score=ag;amap=aa
                        else:
                            pp=old[f'ad_common448_k4_s{seed}'][cls]
                            _,ua=expert(ag,float(aa.max()),pp['experts']['AC'])
                            _,ud=expert(top(base),float(amap.max()),pp['experts']['AD'])
                            score={'E_mean':(ua+ud)/2,'E_max':max(ua,ud),'E_soft':float(np.logaddexp(ua,ud)-np.log(2))}[arm]
                    torch.cuda.synchronize();end=time.perf_counter()
                    if j>=2:
                        rows.append(dict(class_name=cls,seed=seed,arm=arm,image=image,total_ms=1000*(end-start),
                             encoder_preprocess_mask_ms=1000*(encoded-encode_start),decode_ms=1000*(encode_start-start),
                             scoring_post_ms=1000*(end-encoded),peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                             bank_bytes=(0 if bank is None else bank.numel()*bank.element_size())+(0 if high is None else high.numel()*high.element_size()),
                             score=score))
                save(OUT/'benchmarks'/f'{cls}_{seed}_{arm}_resources.json',dict(before=start_resources,after=gpu_snapshot()))
                print(f'BENCH {mode} {cls} {seed} {arm}',flush=True)
                del bank,high,net;torch.cuda.empty_cache()
    csvwrite(OUT/f'benchmark_{mode}.csv',rows)
    save(OUT/f'benchmark_{mode}_receipt.json',dict(status='COMPLETE',mode=mode,rows=len(rows),warmup=2,repeats=8,
        source_sha256=sha(Path(__file__)),initial_resources=initial,final_resources=gpu_snapshot(),
        protocol='fresh batch1 RGB decode, transform, encoder, PCA query mask, retrieval/head/fusion, CPU post; no export IO',
        peak='per-process allocated; excludes CUDA context and other processes; includes model+configured bank',completed_unix=time.time()))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['dino','ac','joint','selective']);main(p.parse_args().mode)
