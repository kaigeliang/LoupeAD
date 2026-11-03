"""Frozen MPDD qualification and inference. Masks are never decoded by these stages.
Usage: --stage qualify|infer --run RUN --source PINNED_BASELINE --protocol FILE
"""
import argparse, hashlib, json, os, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image

CLASSES=['bracket_black','bracket_brown','bracket_white','connector','metal_plate','tubes']
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def write(p,obj):p.write_text(json.dumps(obj,indent=2)+'\n')
def read(p):return json.loads(p.read_text())
def qualify(a):
    manifest=read(a.run/'data/download_manifest.json');raw=a.run/'data/raw';groups=defaultdict(list);paths=[]
    for i,x in enumerate(manifest['files']):
        p=raw/x['path'];assert p.stat().st_size==x['size'] and sha(p)==x['sha256'],x['path']
        parts=Path(x['path']).parts
        if 'ground_truth' in parts:continue
        if p.suffix.lower() not in ['.png','.jpg','.jpeg','.bmp']:raise ValueError('Unexpected file '+str(p))
        assert parts[0] in CLASSES and parts[1] in ['train','test'] and len(parts)==4,parts
        im=np.asarray(Image.open(p).convert('RGB'));h=hashlib.sha256(str(im.shape).encode()+im.tobytes()).hexdigest()
        groups[h].append(x['path']);paths.append(x['path'])
        if i%200==0:print('RGB audit',i,flush=True)
    duplicates=[v for v in groups.values() if len(v)>1]
    # Entire exact-source groups excluded, within or across splits, without label-dependent selection.
    excluded={p for v in duplicates for p in v};kept=sorted(set(paths)-excluded)
    specs={};all_paths={x['path'] for x in manifest['files']}
    for c in CLASSES:
        train=[p for p in kept if p.startswith(c+'/train/good/')]
        test=[p for p in kept if p.startswith(c+'/test/')]
        assert len(train)>=24 and test,c
        masks={}
        for p in test:
            parts=Path(p).parts
            if parts[2]!='good':
                candidates=[c+'/ground_truth/'+parts[2]+'/'+Path(p).stem+s+'.png' for s in ['_mask','']]
                found=[v for v in candidates if v in all_paths];assert len(found)==1,(p,found)
                masks[p]=found[0]
        pool=train[20:];refs={str(s):sorted(pool,key=lambda p:hashlib.sha256(f'{s}|{c}|{p}'.encode()).hexdigest())[:4] for s in range(3)}
        specs[c]=dict(calibration=train[:20],references=refs,test=test,masks=masks)
    q=sum(len(v['test'])+20 for v in specs.values());r=sum(len(set(p for ref in v['references'].values() for p in ref)) for v in specs.values())
    assert q<=3000 and r<=100,(q,r)
    assert sha(a.protocol)=='ef75cead5faab76d2cbe97e5b1376584e4f6aa2bd7cebdbbcdda19ae6cf2396b'
    write(a.run/'qualification.json',dict(status='QUALIFIED',classes=specs,duplicate_groups=duplicates,excluded=sorted(excluded),query_forwards=q,reference_forwards=r,download_manifest_sha256=sha(a.run/'data/download_manifest.json'),protocol_sha256=sha(a.protocol),mask_decodes=0))
    print('QUALIFIED',q,r,flush=True)
def infer(a):
    assert not (a.run/'inference_started.json').exists(),'No automatic repeat of frozen run'
    qual=read(a.run/'qualification.json');assert qual['status']=='QUALIFIED'
    assert sha(a.run/'data/download_manifest.json')==qual['download_manifest_sha256']
    source=a.source;weight=source/'weights/dinov2_vits14_pretrain.pth'
    assert sha(weight)=='b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9'
    pins=read(a.run/'code/source_snapshots.json');verified={}
    for name in ['dinov2','AnomalyDINO']:
        for path,h in pins[name]['files'].items():
            full=source/'third_party'/name/path;assert sha(full)==h,(name,path);verified[str(full)]=h
    assert sha(a.protocol)==qual['protocol_sha256']
    write(a.run/'inference_started.json',dict(time=time.time(),qualification_sha256=sha(a.run/'qualification.json'),code_sha256=sha(__file__),sources=verified,weight_sha256=sha(weight),mask_decodes=0))
    os.environ['XFORMERS_DISABLED']='1';sys.path[:0]=[str(source/'third_party/dinov2'),str(source/'third_party/AnomalyDINO')]
    import torch
    import torch.nn.functional as F
    from torchvision.transforms import functional as TF
    from dinov2.hub.backbones import dinov2_vits14
    from src.utils import dists2map
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(8*1024**3/torch.cuda.get_device_properties(0).total_memory)
    start=time.monotonic();model=dinov2_vits14(pretrained=False);model.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True),strict=True);model.eval().requires_grad_(False).cuda()
    counts={'query':0,'reference':0};raw=a.run/'data/raw';out=a.run/'predictions';out.mkdir()
    def guard():
        assert time.monotonic()-start<3600,'Wall budget'
        assert torch.cuda.max_memory_allocated()<=8*1024**3,'Memory budget'
    def extract(p,kind):
        guard();counts[kind]+=1;assert counts[kind]<=(3000 if kind=='query' else 100)
        rgb=Image.open(raw/p).convert('RGB').resize((448,448),Image.Resampling.BILINEAR)
        tensor=TF.normalize(TF.to_tensor(rgb),(.485,.456,.406),(.229,.224,.225)).unsqueeze(0).cuda()
        with torch.inference_mode():features=model.get_intermediate_layers(tensor)[0].squeeze(0)
        result=F.normalize(features,dim=1);assert result.shape==(1024,384) and torch.isfinite(result).all();return result
    def distance(q,b):return torch.cat([(1-(x@b.T).max(1).values).clamp_min(0) for x in q.split(512)])
    def score(m):
        f=m.ravel();n=max(1,int(len(f)*.01));return float(np.partition(f,len(f)-n)[-n:].mean())
    records=[];smoked=False
    for c,spec in qual['classes'].items():
        bank={p:extract(p,'reference') for p in sorted({p for rr in spec['references'].values() for p in rr})}
        thresholds={};cal={str(s):{str(k):[] for k in [1,4]} for s in range(3)}
        for j,p in enumerate(spec['calibration']+spec['test']):
            q=extract(p,'query');ds={r:distance(q,b).cpu().numpy() for r,b in bank.items()}
            if not smoked:
                b=next(iter(bank.values()));cos=distance(q[:32],b[:32]);l2=torch.cdist(q[:32],b[:32],compute_mode='donot_use_mm_for_euclid_dist').square().min(1).values/2
                error=float((cos-l2).abs().max());assert error<2e-6,error
                write(a.run/'normal_smoke.json',dict(status='PASS',image=p,cosine_l2_max_error=error,shape=list(q.shape),test_masks_decoded=0));smoked=True
            for s in range(3):
                refs=spec['references'][str(s)];d1=ds[refs[0]];d4=np.min([ds[r] for r in refs],axis=0);assert np.all(d4<=d1+1e-7)
                for k,d in [(1,d1),(4,d4)]:
                    m=dists2map(d.reshape(32,32),(448,448,3)).astype(np.float32);assert np.isfinite(m).all();sc=score(m)
                    if j<20:cal[str(s)][str(k)].append([sc,float(m.max())]);continue
                    dest=out/f'{c}_s{s}_k{k}_{j-20:04d}.npy';np.save(dest,m)
                    records.append(dict(class_name=c,seed=s,k=k,image=p,map=dest.name,score=sc,sha256=sha(dest)))
            if j==19:
                for s in range(3):
                    for k in [1,4]:thresholds[f'{s}:{k}']=np.max(cal[str(s)][str(k)],axis=0).tolist()
                write(out/f'{c}_thresholds.json',dict(thresholds=thresholds,calibration=cal))
            if j%50==0:print(c,j,counts,flush=True)
            guard()
        del bank,q
    write(out/'index.json',records)
    sealed={p.name:sha(p) for p in sorted(out.iterdir())}
    write(a.run/'prediction_seal.json',dict(status='SEALED_BEFORE_MASK_DECODE',files=sealed,counts=counts,gpu_seconds=time.monotonic()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated(),mask_decodes=0))
    print('PREDICTIONS_SEALED',counts,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['qualify','infer'],required=True);ap.add_argument('--run',type=Path,required=True);ap.add_argument('--source',type=Path);ap.add_argument('--protocol',type=Path,required=True);a=ap.parse_args()
    (qualify if a.stage=='qualify' else infer)(a)
