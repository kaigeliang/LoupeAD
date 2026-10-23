"""D050 normal-only data preparation. Never loads true anomaly labels or masks."""
import os
os.environ.setdefault('XFORMERS_DISABLED','1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('OMP_NUM_THREADS','4')
import sys,time,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np,cv2,torch
from torch.nn import functional as F
from research.course.common import read,save,sha,key,RUN,MANIFEST
from research.course.models import load_dino,verify_sources
from research.course.p3_af import SEEDS,seed_for
from research.course.p3_dpm import make_edit,transform
from scripts.course import run_p3_af as af
OUT=ROOT/'research/outputs/course_p3_dpm_v1';WORK=ROOT/'runs/course_p3_dpm_v1'

def log(stage,**kw):
    obj=dict(stage=stage,time_unix=time.time(),pid=os.getpid(),**kw)
    save(WORK/'progress.json',obj);print(json.dumps(obj),flush=True)

def gpu():
    torch.set_num_threads(4);cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True)
    # User explicitly authorizes all free VRAM: no inherited 24% allocator cap.
    snap=af.gpu_snapshot();save(WORK/f'resource_{os.getpid()}.json',dict(snapshot=snap,allocator_limit='default full device',torch=torch.__version__))
    return snap

def old_feature(image,size=448,angle=0):
    if size==448:p=RUN/'features/common448'/f'{key(image+"|"+str(angle))}.npz'
    else:p=af.WORK/'features'/f'{key("|".join(map(str,[image,"clean",672,angle,None])))}.npz'
    with np.load(p) as z:f=z['features'].astype(np.float32)
    # AF feature includes a precomputed mask at BOTH scales.
    ap=af.WORK/'features'/f'{key("|".join(map(str,[image,"clean",size,angle,None])))}.npz'
    with np.load(ap) as z:keep=z['keep'].astype(bool)
    return F.normalize(torch.from_numpy(f),dim=-1).numpy(),keep,p,ap

def freeze():
    if (OUT/'data_protocol.json').exists():check();return
    verify_sources();m=read(MANIFEST);groups=read(af.SPLIT)['classes'];split={}
    for cls,s in groups.items():
        ids=sorted(s['normal_fit']);split[cls]=dict(train=ids[:40],holdout=ids[40:],threshold=s['normal_threshold'])
        assert len(ids)==50 and not set(ids)&set(s['normal_threshold'])
        for seed in SEEDS:assert not set(ids)&set(m['classes'][cls]['references'][str(seed)]['4'])
    names=['research/course/p3_dpm.py','scripts/course/run_p3_dpm_data.py','tests/test_p3_dpm.py','docs/P3_DPM_EXECUTION.md','docs/P3_DEFECT_PRESERVING_METRIC_PLAN.md']
    save(OUT/'data_protocol.json',dict(status='FROZEN_BEFORE_SYNTHESIS',classes=list(groups),splits=split,seeds=list(SEEDS),
        source_sha256={n:sha(ROOT/n) for n in names},normal_training=40,heldout_sources=10,normal_threshold=50,
        real_GT_access=False,created_unix=time.time()))

def check():
    p=read(OUT/'data_protocol.json')
    for n,h in p['source_sha256'].items():assert sha(ROOT/n)==h,n
    return p

def tensor_batch(rgb):
    x=torch.from_numpy(np.stack(rgb).transpose(0,3,1,2).copy()).cuda().float()/255
    return (x-torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None])/torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]

@torch.inference_mode()
def encode(wrapper,rgbs,size,batch=24):
    ans=[]
    for start in range(0,len(rgbs),batch):
        images=[cv2.resize(x,(size,size),interpolation=cv2.INTER_LINEAR) if size!=448 else x for x in rgbs[start:start+batch]]
        f=wrapper.model.get_intermediate_layers(tensor_batch(images))[0]
        ans.append(F.normalize(f,dim=-1).cpu().numpy())
    return np.concatenate(ans)

def prepare():
    freeze();p=check();gpu();wrapper=load_dino();parity=[]
    # Batched normalized features checked against verified existing clean features.
    for cls,g in p['splits'].items():
        ids=g['train'][:2];images=[af.source_rgb(x) for x in ids]
        for size in [448,672]:
            a=encode(wrapper,images,size)
            for i,x in enumerate(ids):
                b,_,_,_=old_feature(x,size);err=float(abs(a[i]-b).max());assert err<2e-5,(x,size,err)
                parity.append(dict(image=x,size=size,max_feature_error=err))
    save(OUT/'encoder_preflight.json',dict(status='PASS',rows=parity,new_forwards=24,batch=24))
    # Single image bank stores two baseline views then two views per valid edit.
    allrows=[];exclusions=[];inventory={};forwards=24
    for cls,g in p['splits'].items():
        for source_index,image in enumerate(g['train']+g['holdout']):
            dest=WORK/'synthetic'/cls/key(image);meta=dest/'metadata.json'
            if meta.exists():
                d=read(meta);allrows.extend(d['records']);exclusions.extend(d['exclusions']);forwards+=d['new_forwards']
                for n,h in d['hashes'].items():assert sha(dest/n)==h;inventory[str((dest/n).relative_to(ROOT))]=h
                continue
            heldout=image in g['holdout'];rgb=af.source_rgb(image);_,keep,_,_=old_feature(image)
            kind='gamma' if heldout else 'gain';value=[.8,1.2][source_index%2]
            tx=transform(rgb,kind,value);fg=cv2.resize(keep.astype(np.uint8),(448,448),interpolation=cv2.INTER_NEAREST).astype(bool)
            added=((tx==255).any(2)&~(rgb==255).any(2))[fg].mean()
            records=[];excluded=[];images=[rgb,tx];masks=[]
            for family in (['phase','color','copy'] if heldout else ['phase','color']):
                for index in range(8):
                    edit,mask,info=make_edit(rgb,keep,image,family,index,source_index)
                    row=dict(class_name=cls,image=image,heldout=heldout,family=family,index=index,transform=kind,value=value,**info)
                    if edit is None or added>.01:
                        row['excluded']=row.get('excluded','normal_transform_clipping');excluded.append(row);continue
                    td=transform(edit,kind,value)
                    saturation=((td==255).any(2)&~(edit==255).any(2))[fg].mean()
                    if saturation>.01:row['excluded']='edited_transform_clipping';excluded.append(row);continue
                    row.update(view_index=len(images),mask_index=len(masks),saturation_added=float(max(added,saturation)))
                    images.extend([edit,td]);masks.append((cv2.resize(mask.astype(float),(48,48),interpolation=cv2.INTER_AREA)>=.1).astype(np.uint8));records.append(row)
            dest.mkdir(parents=True,exist_ok=True);hashes={}
            for size in [448,672]:
                features=encode(wrapper,images,size);np.save(dest/f'features_{size}.npy',features)
                _,k,_,_=old_feature(image,size);np.save(dest/f'keep_{size}.npy',k)
                hashes[f'features_{size}.npy']=sha(dest/f'features_{size}.npy');hashes[f'keep_{size}.npy']=sha(dest/f'keep_{size}.npy')
            np.save(dest/'masks.npy',np.asarray(masks,dtype=np.uint8).reshape(-1,48,48));hashes['masks.npy']=sha(dest/'masks.npy')
            # Fixed first accepted example per class/family, never selected by scores.
            for fam in ['phase','color','copy']:
                rr=next((r for r in records if r['family']==fam),None);pic=OUT/'synthetic_examples'/f'{cls}_{fam}.png'
                if rr is not None and not pic.exists():
                    strip=np.concatenate([images[0],images[1],images[rr['view_index']],images[rr['view_index']+1]],axis=1)
                    pic.parent.mkdir(parents=True,exist_ok=True);cv2.imwrite(str(pic),cv2.cvtColor(strip,cv2.COLOR_RGB2BGR))
            save(meta,dict(image=image,records=records,exclusions=excluded,hashes=hashes,new_forwards=2*len(images)))
            allrows.extend(records);exclusions.extend(excluded);forwards+=2*len(images)
            inventory.update({str((dest/n).relative_to(ROOT)):h for n,h in hashes.items()})
            log('SYNTHETIC',class_name=cls,source=source_index+1,accepted=len(records),excluded=len(excluded),new_forwards=forwards)
    save(OUT/'synthetic_manifest.json',dict(records=allrows,exclusions=exclusions))
    save(OUT/'feature_inventory.json',inventory)
    save(OUT/'data_receipt.json',dict(status='COMPLETE',accepted=len(allrows),excluded=len(exclusions),new_forwards=forwards,
         real_GT_decodes=0,manifest_sha256=sha(OUT/'synthetic_manifest.json'),inventory_sha256=sha(OUT/'feature_inventory.json')))

if __name__=='__main__':globals()[sys.argv[1]]()
