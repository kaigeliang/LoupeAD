"""D046 RHPM prediction stages. No real GT decoding or label evaluation."""
import os
os.environ.setdefault('XFORMERS_DISABLED','1');os.environ.setdefault('OMP_NUM_THREADS','4');os.environ.setdefault('OPENBLAS_NUM_THREADS','4');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import sys,time,json,gzip,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from torch.nn import functional as F
from torchvision.transforms import functional as TF
from research.course.common import read,save,sha,key,MANIFEST,RUN
from research.course.models import load_dino,verify_sources
from research.course.p3_rhpm_v1 import STATES,CORE,IDENTITY,ARMS,maps,projection_basis,random_basis
from research.course.p3_af import SEEDS,CONDITIONS,top,render
from research.course.p3_readout import fit_scale,normal_threshold
from scripts.course import run_p3_af as af
OUT=ROOT/'research/outputs/course_p3_rhpm_v1';WORK=ROOT/'runs/course_p3_rhpm_v1'
SPLIT=af.SPLIT

def gzread(p):
 with gzip.open(p,'rt') as f:return json.load(f)
def gzsave(p,j):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with gzip.open(str(p)+'.tmp','wt') as f:json.dump(j,f,separators=(',',':'),allow_nan=False)
 os.replace(str(p)+'.tmp',p)
def log(stage,**kw):
 j=dict(stage=stage,time_unix=time.time(),pid=os.getpid(),**kw);save(WORK/'progress.json',j);print(json.dumps(j),flush=True)
def raw_path(seed,cls,image,condition):return WORK/'raw'/str(seed)/cls/f'{key(image+"|"+condition)}.npz'
def ref_path(image,state):return WORK/'references'/f'{key(image+"|"+str(state))}.npy'
def query_path(image,condition):return af.WORK/'features'/f'{key("|".join(map(str,[image,condition,448,0,None])))}.npz'
def check():
 p=read(OUT/'execution_protocol.json')
 for name,digest in p['source_sha256'].items():
  if sha(ROOT/name)!=digest:raise RuntimeError('FROZEN_SOURCE_CHANGED '+name)
 return p

def freeze():
 OUT.mkdir(parents=True,exist_ok=True);WORK.mkdir(parents=True,exist_ok=True)
 if (OUT/'execution_protocol.json').exists():check();return
 m=read(MANIFEST);split=read(SPLIT)['classes'];refs=set()
 for cls,spec in m['classes'].items():
  f,t=split[cls]['normal_fit'],split[cls]['normal_threshold'];assert len(f)==len(t)==50 and not set(f)&set(t)
  assert set(f+t)==set(spec['calibration']) and not set(f+t)&set(spec['test'])
  for seed in SEEDS:
   r=spec['references'][str(seed)]['4'];assert not set(r)&set(f+t+spec['test']);refs.update(r)
 names=['scripts/course/run_p3_rhpm_pipeline.sh','scripts/course/run_p3_rhpm.py','research/course/p3_rhpm_v1.py','tests/test_p3_rhpm.py','docs/P3_REGION_HELDOUT_MATCHING_PLAN.md','research/course/p3_readout.py','research/course/p3_af.py','research/course/models.py','research/course/common.py','scripts/course/run_p3_af.py',str(MANIFEST.relative_to(ROOT)),str(SPLIT.relative_to(ROOT))]
 save(OUT/'execution_protocol.json',dict(version='rhpm-v1',classes=list(m['classes']),seeds=list(SEEDS),conditions=list(CONDITIONS),arms=list(ARMS),normal_groups=split,states=STATES.tolist(),core_indices=CORE.tolist(),reference_sources=len(refs),normal_fit=50,normal_threshold=50,threshold_rank=49,source_sha256={n:sha(ROOT/n) for n in names},created_unix=time.time(),scope='exposed development; no real labels used for prediction',bootstrap_seed=20261023,followup='S2/S3 only if preset gates pass'))
 log('FROZEN')

def audit():
 check();verify_sources();m=read(MANIFEST);needed=set();refs=set()
 for spec in m['classes'].values():
  needed.update(query_path(x,c) for x,_,c in af.raw_samples(spec))
  refs.update(x for seed in SEEDS for x in spec['references'][str(seed)]['4'])
 for x in refs:
  for angle in range(0,360,45):needed.add(RUN/'features/common448'/f'{key(x+"|"+str(angle))}.npz')
 old={}
 for name in ['input_inventory.json.gz','new_feature_inventory.json.gz','additional_asset_inventory.json.gz']:
  old.update(gzread(af.OUT/name))
 used={}
 for i,p in enumerate(sorted(needed)):
  rel=str(p.relative_to(ROOT));assert rel in old,rel
  h=sha(p);assert h==old[rel],rel
  with np.load(p) as z:assert z['features'].shape==(1024,384) and np.isfinite(z['features']).all()
  used[rel]=h
  if i%500==0:log('INPUT_AUDIT',checked=i,total=len(needed))
 for image in sorted(refs):
  p=RUN/'rgb448'/f'{key(image)}.npy';rel=str(p.relative_to(ROOT));assert rel in old,rel
  used[rel]=sha(p);assert used[rel]==old[rel],rel
 gzsave(OUT/'input_inventory.json.gz',used)
 save(OUT/'input_audit.json',dict(status='PASS',files=len(used),sha256=sha(OUT/'input_inventory.json.gz'),query_cache_complete=True,real_gt_decodes=0))

def gpu():
 old=af.WORK;af.WORK=WORK
 try:return af.init_gpu()
 finally:af.WORK=old

def normalized(a):return F.normalize(torch.from_numpy(a).cuda(),dim=1)
def load_ref(image,state):return np.load(ref_path(image,state),mmap_mode='r')

def preflight():
 check();gpu();m=read(MANIFEST);rows=[]
 for cls,spec in m['classes'].items():
  for seed in SEEDS:
   source=[]
   for image in spec['references'][str(seed)]['4']:
    views=[]
    for angle in range(0,360,45):
     with np.load(RUN/'features/common448'/f'{key(image+"|"+str(angle))}.npz') as z:views.append(z['features'])
    source.append(normalized(np.concatenate(views)))
   whole=torch.cat(source)
   with np.load(af.WORK/'banks'/cls/f'{seed}.npz') as z:bankerr=float(np.max(np.abs(whole.cpu().numpy()-z['bank'])))
   assert bankerr<2e-6,bankerr
   for image in [spec['calibration'][0],spec['test'][0]]:
    with np.load(query_path(image,'clean')) as z:q=normalized(z['features']);keep=z['keep'].astype(bool)
    values=torch.stack([(1-(q@b.T).max(1).values).clamp_min(0) for b in source],1).min(1).values.cpu().numpy().reshape(32,32)
    with np.load(af.raw_path(seed,cls,image,'clean')) as z:err=float(np.abs(np.where(keep,values,0)-z['AD']).max())
    assert err<=2e-5,err
    rows.append(dict(class_name=cls,seed=seed,image=image,bank_error=bankerr,map_error=err))
 save(OUT/'identity_preflight.json',dict(status='PASS',checks=rows))

def references():
 check();gpu();m=read(MANIFEST);wrapper=load_dino()
 from src.utils import rotate_image
 refs=sorted({x for spec in m['classes'].values() for seed in SEEDS for x in spec['references'][str(seed)]['4']})
 (WORK/'references').mkdir(exist_ok=True)
 for i,image in enumerate(refs):
  for state,a in enumerate(STATES):
   dest=ref_path(image,state)
   if dest.exists() and dest.with_suffix('.json').exists():assert sha(dest)==read(dest.with_suffix('.json'))['sha256'];continue
   rgb=np.load(RUN/'rgb448'/f'{key(image)}.npy');trans=np.clip(np.rint(rgb.astype(np.float64)*a),0,255).astype(np.uint8)
   fs=[];seconds=0
   for angle in range(0,360,45):
    if state==IDENTITY:
     with np.load(RUN/'features/common448'/f'{key(image+"|"+str(angle))}.npz') as z:f=z['features'].astype(np.float32)
    else:
     rr=rotate_image(trans,angle) if angle else trans
     tensor=TF.normalize(TF.to_tensor(rr),(.485,.456,.406),(.229,.224,.225))
     torch.cuda.synchronize();start=time.perf_counter()
     with torch.inference_mode():f=wrapper.extract_features(tensor).astype(np.float32)
     torch.cuda.synchronize();seconds+=time.perf_counter()-start
    fs.append(f)
   a_np=normalized(np.concatenate(fs)).cpu().numpy();np.save(dest,a_np)
   save(dest.with_suffix('.json'),dict(image=image,state=state,multiplier=float(a),encoder_seconds=seconds,new_forwards=0 if state==IDENTITY else 8,saturation=float((rgb.astype(float)*a>255).mean()),sha256=sha(dest)))
  log('REFERENCE',completed=i+1,total=len(refs))
 save(OUT/'reference_receipt.json',dict(status='COMPLETE',sources=len(refs),states=9,new_forwards=sum(read(p)['new_forwards'] for p in (WORK/'references').glob('*.json'))))

def bases():
 check();gpu();m=read(MANIFEST)
 for cls,spec in m['classes'].items():
  for seed in SEEDS:
   dest=WORK/'bases'/cls/f'{seed}.npz'
   if dest.exists():continue
   cov=torch.zeros((384,384),dtype=torch.float64,device='cuda');count=0
   for image in spec['references'][str(seed)]['4']:
    base=torch.tensor(np.array(load_ref(image,IDENTITY)),device='cuda',dtype=torch.float64)
    for state in CORE:
     if state==IDENTITY:continue
     delta=torch.tensor(np.array(load_ref(image,state)),device='cuda',dtype=torch.float64)-base
     cov+=delta.T@delta;count+=len(delta)
   b,v=projection_basis((cov/count).cpu().numpy());r=random_basis(b.shape[1],cls,seed)
   dest.parent.mkdir(parents=True,exist_ok=True);np.savez(dest,paired=b.astype(np.float32),random=r.astype(np.float32),eigenvalues=v)
   save(dest.with_suffix('.json'),dict(rank=b.shape[1],displacements=count,sha256=sha(dest)))
   log('BASIS',class_name=cls,seed=seed,rank=b.shape[1])

def banks_for(spec,seed):
 refs=spec['references'][str(seed)]['4']
 return [[torch.tensor(np.array(load_ref(x,state)),device='cuda') for state in range(9)] for x in refs]

def projection_bank(banks,b):
 old=torch.cat([r[IDENTITY] for r in banks]);p=old-(old@b)@b.T
 return F.normalize(p,dim=1),int((p.norm(dim=1)<1e-12).sum())

def distances(q,banks,states=range(9)):
 d=np.zeros((1024,4,9),np.float32);ix=np.zeros((1024,4,9),np.int16)
 for r,bank in enumerate(banks):
  for a in states:
   val,idx=(q@bank[a].T).max(1);d[:,r,a]=(1-val).clamp_min(0).cpu().numpy();ix[:,r,a]=idx.cpu().numpy()
 return d,ix

def synthetic():
 check();gpu();m=read(MANIFEST);split=read(SPLIT)['classes'];wrapper=load_dino();records=[]
 folder=WORK/'synthetic';folder.mkdir(exist_ok=True)
 for cls,spec in m['classes'].items():
  images=sorted(split[cls]['normal_fit'])[:8]
  for image in images:
   rgb=np.load(RUN/'rgb448'/f'{key(image)}.npy');block=int(key(image),16)%4
   y=56+(block//2)*224;x=56+(block%2)*224
   for kind in ['global','local','copy']:
    dest=folder/f'{key(image+"|"+kind)}.npz'
    if dest.exists():continue
    rr=rgb.copy()
    if kind=='global':rr=np.clip(np.rint(rr.astype(np.float64)*1.15),0,255).astype(np.uint8)
    elif kind=='local':rr[y:y+112,x:x+112]=np.clip(np.rint(rr[y:y+112,x:x+112].astype(np.float64)*1.15),0,255).astype(np.uint8)
    else:
     sy=280 if y==56 else 56;sx=280 if x==56 else 56
     rr[y:y+112,x:x+112]=rgb[sy:sy+112,sx:sx+112]
    tensor=TF.normalize(TF.to_tensor(rr),(.485,.456,.406),(.229,.224,.225))
    with torch.inference_mode():f=wrapper.extract_features(tensor).astype(np.float32)
    np.random.seed(0);keep=wrapper.compute_background_mask(f,(32,32),threshold=10,masking_type=True).reshape(32,32)
    np.savez(dest,features=f,keep=keep,xy=np.array([x,y]))
  for seed in SEEDS:
   banks=banks_for(spec,seed)
   for image in images:
    for kind in ['clean','global','local','copy']:
     path=query_path(image,'clean') if kind=='clean' else folder/f'{key(image+"|"+kind)}.npz'
     with np.load(path) as z:q=normalized(z['features']);keep=z['keep'].astype(bool)
     d,ix=distances(q,banks);a,details,_=maps(d,keep,seed,cls,image,False)
     dest=folder/f'{key(str(seed)+"|"+image+"|"+kind)}_scores.npz';np.savez(dest,**a,distance=d,keep=keep)
     records.append(dict(class_name=cls,seed=seed,image=image,kind=kind,top={k:top(v) for k,v in a.items()},states={k:details[k] for k in ['C2','C3']},sha256=sha(dest)))
   del banks;torch.cuda.empty_cache()
  log('SYNTHETIC',class_name=cls)
 gzsave(OUT/'synthetic_diagnostics.json.gz',records)
 save(OUT/'synthetic_receipt.json',dict(status='COMPLETE',source_images=48,new_query_forwards=144,scored_records=len(records),real_anomaly_labels=False,decision='diagnostic only; no parameter selection'))

def score():
 check();gpu();m=read(MANIFEST);parity=[]
 for cls,spec in m['classes'].items():
  for seed in SEEDS:
   banks=banks_for(spec,seed)
   with np.load(WORK/'bases'/cls/f'{seed}.npz') as z:bases_={a:torch.from_numpy(z[n]).cuda() for a,n in [('C7','paired'),('C8','random')]}
   projected={};zero={}
   for a,b in bases_.items():projected[a],zero[a]=projection_bank(banks,b)
   for i,(image,role,condition) in enumerate(af.raw_samples(spec)):
    dest=raw_path(seed,cls,image,condition)
    if dest.with_suffix('.json').exists():continue
    with np.load(query_path(image,condition)) as z:q=normalized(z['features']);keep=z['keep'].astype(bool)
    torch.cuda.synchronize();t=time.perf_counter();d,ix=distances(q,banks)
    arrays,audit_,retained=maps(d,keep,seed,cls,image)
    qzero={}
    for a,b in bases_.items():
     p=q-(q@b)@b.T;qzero[a]=int((p.norm(dim=1)<1e-12).sum());p=F.normalize(p,dim=1)
     arrays[a]=np.where(keep,(1-(p@projected[a].T).max(1).values).clamp_min(0).cpu().numpy().reshape(32,32),0).astype(np.float32)
    with np.load(af.raw_path(seed,cls,image,condition)) as z:old=z['AD'].copy()
    error=float(np.abs(old-arrays['C0']).max());assert error<=2e-5,(cls,seed,image,error)
    # Preserve the historical identity arrays after verifying the newly computed distances.
    arrays['C0']=old
    torch.cuda.synchronize();seconds=time.perf_counter()-t
    dest.parent.mkdir(parents=True,exist_ok=True)
    np.savez(dest,**arrays,distance=d,neighbor_indices=ix,keep=keep)
    retained_path=dest.with_name(dest.stem+'_retained.npz');np.savez_compressed(retained_path,**retained)
    gzsave(dest.with_suffix('.audit.json.gz'),audit_)
    gs={a:top(arrays[a]) for a in ARMS}
    if condition=='clean':gs['C0']=float(af.old_prediction(f'ad_common448_k4_s{seed}',cls,image)[1]['score'])
    save(dest.with_suffix('.json'),dict(image=image,class_name=cls,seed=seed,condition=condition,role=role,global_scores=gs,seconds=seconds,identity_error=error,projection_query_near_zero=qzero,projection_bank_near_zero=zero,sha256=sha(dest),retained_sha256=sha(retained_path),audit_sha256=sha(dest.with_suffix('.audit.json.gz'))))
    if i%20==0:log('SCORING',class_name=cls,seed=seed,completed=i+1,total=len(af.raw_samples(spec)))
   del banks,projected,bases_;torch.cuda.empty_cache()
 save(OUT/'prediction_receipt.json',dict(status='COMPLETE',expected_records=13320))

def load_maps(cls,seed,image,c,fit=None):
 with np.load(raw_path(seed,cls,image,c)) as z:out={a:render(z[a]) for a in ARMS}
 if c=='clean':
  with np.load(af.old_prediction(f'ad_common448_k4_s{seed}',cls,image)[0]) as z:out['C0']=z['map'].copy()
 return out

def finalize():
 check();m=read(MANIFEST);split=read(SPLIT)['classes'];rows=[];fits={};taus={};inventory={}
 for cls,spec in m['classes'].items():
  fits[cls]={};taus[cls]={}
  for seed in SEEDS:
   raw=[]
   for image,role,c in af.raw_samples(spec):
    path=raw_path(seed,cls,image,c);meta=read(path.with_suffix('.json'));assert sha(path)==meta['sha256']
    inventory[str(path.relative_to(ROOT))]=meta['sha256']
    mm=load_maps(cls,seed,image,c);raw.append(dict(image=image,class_name=cls,seed=seed,condition=c,role=role,global_scores=meta['global_scores'],local_max={a:float(mm[a].max()) for a in ARMS}))
   ff={};tt={}
   for a in ARMS:
    normal=[r for r in raw if r['role']=='calibration' and r['image'] in split[cls]['normal_fit']]
    ff[a]=dict(global_=fit_scale([r['global_scores'][a] for r in normal]),local=fit_scale([r['local_max'][a] for r in normal]))
   for r in raw:
    r['scores']={a:max((r['global_scores'][a]-ff[a]['global_']['median'])/ff[a]['global_']['scale'],(r['local_max'][a]-ff[a]['local']['median'])/ff[a]['local']['scale']) for a in ARMS}
   for a in ARMS:tt[a]=normal_threshold([r['scores'][a] for r in raw if r['role']=='calibration' and r['image'] in split[cls]['normal_threshold']])
   fits[cls][str(seed)]=ff;taus[cls][str(seed)]=tt;rows.extend(raw)
   log('FINALIZE',class_name=cls,seed=seed)
 assert len(rows)==13320
 gzsave(OUT/'scores.json.gz',rows);gzsave(OUT/'raw_inventory.json.gz',inventory);save(OUT/'normal_fits.json',fits);save(OUT/'thresholds.json',taus)
 save(OUT/'score_receipt.json',dict(status='SCORES_FROZEN_BEFORE_LABEL_EVALUATION',records=len(rows),scores_sha256=sha(OUT/'scores.json.gz'),fits_sha256=sha(OUT/'normal_fits.json'),thresholds_sha256=sha(OUT/'thresholds.json'),real_gt_decodes=0))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','audit','preflight','references','bases','synthetic','score','finalize']);args=p.parse_args();globals()[args.stage]()
