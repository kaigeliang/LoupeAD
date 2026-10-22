"""Additional fixed numeric checks: score equations, CPU FAISS and encoded AC oracle."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4');os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('XFORMERS_DISABLED','1');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from pathlib import Path
import json
import gzip
import math
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import cv2
import numpy as np
import faiss
import torch
from torch.nn import functional as F
from torchvision.transforms import functional as TF
from research.course.common import read,save,sha,key,MANIFEST
from research.course.models import load_ac
from research.course.p3_af import RAW_ARMS,SEEDS,CONDITIONS,stress
from scripts.course.run_p3_af import OUT,WORK,raw_path,source_rgb,ac_map,init_gpu

def mean_top(a):
    s=np.sort(np.asarray(a,dtype=np.float64).ravel());n=max(1,int(len(s)*.01))
    return float(np.sum(s[-n:])/n)

def equations():
    with gzip.open(OUT/'scores.json.gz','rt') as f:rr=json.load(f)
    fits=read(OUT/'normal_fits.json');maximum=0.;raw_error=0.;count=0
    for r in rr:
        cls,seed=r['class_name'],r['seed'];fit=fits[cls][str(seed)]
        with np.load(raw_path(seed,cls,r['image'],r['condition'])) as z:
            for a in RAW_ARMS:raw_error=max(raw_error,abs(mean_top(z[a])-r['scores'][a]))
            for target,b,size in [('Amulti','A672',48),('Ccutpaste','Hcutpaste',32),('Cscar','Hscar',32),('Cshuffle','Hshuffle',32)]:
                x=cv2.resize(z['AD'],(size,size),interpolation=cv2.INTER_LINEAR).astype(np.float64)
                y=cv2.resize(z[b],(size,size),interpolation=cv2.INTER_LINEAR).astype(np.float64)
                mixed=(((x-fit['AD']['median'])/fit['AD']['scale']+(y-fit[b]['median'])/fit[b]['scale'])/2).astype(np.float32)
                maximum=max(maximum,abs(mean_top(mixed)-r['scores'][target]));count+=1
    assert raw_error<2e-5 and maximum<1e-10,(raw_error,maximum)
    return dict(raw_max_abs=raw_error,derived_max_abs=maximum,derived_equations=count)

def nn_oracle():
    faiss.omp_set_num_threads(4);m=read(MANIFEST);maximum=0.;points=0
    for cls,spec in m['classes'].items():
        image=spec['test'][0]
        for seed in SEEDS:
            with np.load(WORK/'banks'/cls/f'{seed}.npz') as z:
                b=z['bank'];high=z['high'];indices={a:z[a] for a in ['Bmask','Bdilate','E50','E25','Erandom']}
            banks={'AD':b,'A672':high,**{a:b[idx] for a,idx in indices.items()}}
            for a,bank in banks.items():
                index=faiss.IndexFlatIP(384);index.add(np.ascontiguousarray(bank))
                size=672 if a=='A672' else 448
                for condition in CONDITIONS:
                    tag='|'.join(map(str,[image,condition,size,0,None]))
                    with np.load(WORK/'features'/f'{key(tag)}.npz') as z:f=z['features'];keep=z['keep'].ravel().astype(bool)
                    with np.load(raw_path(seed,cls,image,condition)) as z:actual=z[a].ravel().copy()
                    ids=sorted(set([0,len(f)//2,len(f)-1,int(np.argmax(actual))]))
                    q=f[ids]/np.maximum(np.linalg.norm(f[ids],axis=1,keepdims=True),1e-12)
                    similarity,_=index.search(np.ascontiguousarray(q),1)
                    expected=np.where(keep[ids],np.maximum(0,1-similarity[:,0]),0)
                    maximum=max(maximum,float(np.max(np.abs(actual[ids]-expected))));points+=len(ids)
                del index
    assert maximum<2e-5,maximum
    return dict(faiss_point_comparisons=points,max_abs=maximum,sampling='first manifest test ID/class, four conditions, all seeds and7distance arms; four fixed/native-argmax points')

def ac_oracle():
    init_gpu();m=read(MANIFEST);model,prompt=load_ac()
    from research.diagnostics.adapters import anomalyclip_encoded
    values=[]
    with torch.inference_mode():
        p,t,c=prompt(cls_id=None);text=model.encode_text_learn(p,t,c).float()
        text=F.normalize(torch.stack(torch.chunk(text,2,0),dim=1),dim=-1)
        for cls,spec in m['classes'].items():
            image=spec['test'][0];source=stress(source_rgb(image),'dim_070')
            tensor=TF.normalize(TF.to_tensor(source),(.48145466,.4578275,.40821073),(.26862954,.26130258,.27577711))[None].cuda()
            g,patches=model.encode_image(tensor,[24],DPAM_layer=20)
            oracle=anomalyclip_encoded(image,g,patches,text,{'input_hw':[448,448]},image_size=448,sigma=4)
            actual,info=ac_map(cls,image,'dim_070')
            ge=abs(oracle.image_scores['official']-info['global_score']);me=float(np.max(np.abs(oracle.maps['post']-actual)))
            assert max(ge,me)<2e-5,(cls,ge,me)
            values.append(dict(class_name=cls,image=image,condition='dim_070',score_max_abs=ge,map_max_abs=me))
    return dict(comparisons=values,extra_ac_image_forwards=6,extra_dino_image_forwards=0,
                adapter_sha256=sha(ROOT/'research/diagnostics/adapters.py'),real_gt_decodes=0)

def main():
    result=dict(status='PASS',equations=equations(),nearest_neighbor=nn_oracle(),ac_encoded_oracle=ac_oracle(),
                source_sha256=sha(Path(__file__)),scores_sha256=sha(OUT/'scores.json.gz'))
    save(OUT/'numeric_audit.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':main()
