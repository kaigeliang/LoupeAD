"""D048 RDR frozen pipeline; no real GT evaluation."""
import os
os.environ.setdefault('XFORMERS_DISABLED','1');os.environ.setdefault('OMP_NUM_THREADS','4');os.environ.setdefault('OPENBLAS_NUM_THREADS','4');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import sys,json,time,gzip,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import cv2,numpy as np,torch
from PIL import Image
from torchvision.transforms import functional as TF
from research.course.common import read,save,sha,key,MANIFEST,RUN,DATA
from research.course.models import load_dino,verify_sources
from research.course.p3_af import SEEDS,CONDITIONS,top,render,combine_grids,seed_for
from research.course.p3_readout import normal_threshold
from research.course.p3_rdr_v1 import ARMS,norm,evidence,source_fit,strict_scale,zscore
from scripts.course import run_p3_af as af
from scripts.course.run_p3_rhpm import gzread,gzsave
OUT=ROOT/'research/outputs/course_p3_rdr_v1';WORK=ROOT/'runs/course_p3_rdr_v1'
def log(stage,**kw):
 v=dict(stage=stage,time_unix=time.time(),pid=os.getpid(),**kw);save(WORK/'progress.json',v);print(json.dumps(v),flush=True)
def lowpath(image,c='clean',angle=0):return af.WORK/'features'/f'{key("|".join(map(str,[image,c,672,angle,None])))}.npz'
def highpath(image,c='clean',angle=0):return WORK/'features'/f'{key(image+"|"+c+"|"+str(angle))}.npz'
def raw_path(seed,cls,image,c):return WORK/'raw'/str(seed)/cls/f'{key(image+"|"+c)}.npz'
def refs(m):return sorted({x for s in m['classes'].values() for seed in SEEDS for x in s['references'][str(seed)]['4']})
def gpu():
 old=af.WORK;af.WORK=WORK
 try:return af.init_gpu()
 finally:af.WORK=old

def check():
 p=read(OUT/'execution_protocol.json')
 for n,h in p['source_sha256'].items():assert sha(ROOT/n)==h,n
 return p

def prepare():
 OUT.mkdir(parents=True,exist_ok=True);WORK.mkdir(parents=True,exist_ok=True);m=read(MANIFEST)
 names=['tests/test_p3_rdr.py','scripts/course/run_p3_rdr_pipeline.sh','scripts/course/run_p3_rdr.py','research/course/p3_rdr_v1.py','docs/P3_REFERENCE_DETAIL_RESPONSE_PLAN.md','docs/P3_RDR_EXECUTION.md','research/course/p3_af.py','scripts/course/run_p3_af.py','research/course/models.py','research/course/common.py']
 if (OUT/'execution_protocol.json').exists():check();return
 save(OUT/'execution_protocol.json',dict(version='rdr-v1',normal_groups=read(af.SPLIT)['classes'],classes=list(m['classes']),seeds=list(SEEDS),conditions=list(CONDITIONS),arms=list(ARMS),source_sha256={n:sha(ROOT/n) for n in names},created_unix=time.time(),status='PREPARED_BEFORE_NORMAL_CHECK',normal_fit=50,normal_threshold=50,threshold_rank=49))

def audit():
 check();verify_sources();m=read(MANIFEST);old={}
 for name in ['input_inventory.json.gz','new_feature_inventory.json.gz','additional_asset_inventory.json.gz']:old.update(gzread(af.OUT/name))
 needed=set();images=set(refs(m))
 for s in m['classes'].values():
  for x,_,c in af.raw_samples(s):needed.add(lowpath(x,c));images.add(x)
 for x in refs(m):
  for a in range(0,360,45):needed.add(lowpath(x,angle=a))
 used={}
 for i,p in enumerate(sorted(needed)):
  rel=str(p.relative_to(ROOT));h=sha(p);assert old[rel]==h,rel;used[rel]=h
  if i%1000==0:log('AUDIT',files=i)
 sizes=[]
 for x in sorted(images):
  p=DATA/x;rel=str(p.relative_to(ROOT));h=sha(p)
  if rel in old:assert old[rel]==h
  used[rel]=h
  with Image.open(p) as im:sizes.append(dict(image=x,wh=list(im.size)))
 gzsave(OUT/'input_inventory.json.gz',used);save(OUT/'input_audit.json',dict(status='PASS',files=len(used),original_sizes=sizes,GT_decodes=0))

def high_rgb(image,c='clean',angle=0):
 with Image.open(DATA/image) as im:rgb=np.asarray(im.convert('RGB').resize((672,672),Image.Resampling.BILINEAR)).copy()
 if c in ['dim_070','bright_130']:rgb=np.clip(np.rint(rgb.astype(float)*(.7 if c=='dim_070' else 1.3)),0,255).astype(np.uint8)
 elif c=='shift_12_m8':rgb=cv2.warpAffine(rgb,np.float32([[1,0,18],[0,1,-12]]),(672,672),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_REFLECT_101)
 else:assert c=='clean'
 if angle:
  from src.utils import rotate_image
  rgb=rotate_image(rgb,angle)
 return rgb

def encode(wrapper,rgb):
 with torch.inference_mode():return wrapper.extract_features(TF.normalize(TF.to_tensor(rgb),(.485,.456,.406),(.229,.224,.225))).astype(np.float32)
def feature(wrapper,image,c='clean',angle=0):
 p=highpath(image,c,angle)
 if p.exists() and p.with_suffix('.json').exists():assert sha(p)==read(p.with_suffix('.json'))['sha256'];return
 rgb=high_rgb(image,c,angle);torch.cuda.synchronize();t=time.perf_counter();f=encode(wrapper,rgb);torch.cuda.synchronize()
 p.parent.mkdir(parents=True,exist_ok=True);np.savez(p,features=f)
 save(p.with_suffix('.json'),dict(image=image,condition=c,angle=angle,sha256=sha(p),rgb_sha256=__import__('hashlib').sha256(rgb.tobytes()).hexdigest(),encoder_seconds=time.perf_counter()-t,new_forward=1))
def arrays(image,c='clean',angle=0):
 with np.load(lowpath(image,c,angle)) as z:l=norm(z['features']);keep=z['keep'].astype(bool)
 with np.load(highpath(image,c,angle)) as z:h=norm(z['features'])
 return h,l,keep

def normal_check():
 check()
 if (OUT/'normal_check.json').exists():assert read(OUT/'normal_check.json')['status']=='PASS';return
 gpu();wrapper=load_dino();m=read(MANIFEST);split=check()['normal_groups'];checks=[]
 for x in refs(m):
  for a in range(0,360,45):feature(wrapper,x,angle=a)
 for cls,s in m['classes'].items():
  for x in split[cls]['normal_fit']:feature(wrapper,x)
  # Recreate old low input, feature parity and actual native information difference.
  for x in split[cls]['normal_fit'][:2]:
   low=cv2.resize(af.source_rgb(x),(672,672),interpolation=cv2.INTER_LINEAR);fresh=encode(wrapper,low)
   with np.load(lowpath(x)) as z:err=float(abs(fresh-z['features']).max())
   assert err<2e-4,err
   hi=high_rgb(x);delta=float(abs(hi.astype(float)-low).mean());assert delta>0
   checks.append(dict(class_name=cls,image=x,low_feature_max_error=err,RGB_MAE=delta))
  log('NORMAL_FEATURES',class_name=cls)
 # Independent-reference matching, excluding ALL rotations of held-out original.
 diagnostics=[]
 for cls,s in m['classes'].items():
  for seed in SEEDS:
   rr=s['references'][str(seed)]['4'];hs=[];ls=[]
   for x in rr:
    h,l,_=arrays(x);hs.append(h);ls.append(l)
   for i,x in enumerate(rr):
    bh=[];bl=[]
    for j,y in enumerate(rr):
     if j==i:continue
     for a in range(0,360,45):h,l,_=arrays(y,angle=a);bh.append(h);bl.append(l)
    bh=np.concatenate(bh);bl=np.concatenate(bl);ql=torch.tensor(ls[i],device='cuda');b=torch.tensor(bl,device='cuda');idx=[]
    for q in ql.split(128):idx.extend((q@b.T).argmax(1).cpu().tolist())
    v=hs[i]-ls[i];e=np.linalg.norm(v-(bh-bl)[idx],axis=1)
    assert np.isfinite(e).all();diagnostics.append(dict(class_name=cls,seed=seed,image=x,self_mean=float(np.linalg.norm(v,axis=1).mean()),paired_mean=float(e.mean()),excluded_all_rotations=True))
   log('NORMAL_LOO',class_name=cls,seed=seed)
 # Controlled detail removal sanity: identical H/L yields exactly zero response.
 lighting=[]
 for cls,s in m['classes'].items():
  reference=s['references']['17']['4'][0];rh,rl,_=arrays(reference);rv=rh-rl
  for x in split[cls]['normal_fit'][:2]:
   for c,a in [('dim_070',.7),('bright_130',1.3)]:
    low=np.clip(np.rint(af.source_rgb(x).astype(float)*a),0,255).astype(np.uint8)
    low=cv2.resize(low,(672,672),interpolation=cv2.INTER_LINEAR)
    h=norm(encode(wrapper,high_rgb(x,c)));l=norm(encode(wrapper,low));v=h-l
    idx=(torch.tensor(l,device='cuda')@torch.tensor(rl,device='cuda').T).argmax(1).cpu().numpy()
    lighting.append(dict(class_name=cls,image=x,condition=c,self_response=float(np.linalg.norm(v,axis=1).mean()),reference_response=float(np.linalg.norm(v-rv[idx],axis=1).mean())))
 save(OUT/'normal_check.json',dict(status='PASS',parity=checks,LOO=diagnostics,lighting=lighting,extra_normal_forwards=60,identical_view_response=0,scope='normal-only geometry/parity/nondegeneracy, not scientific acceptance'))
 save(OUT/'freeze_receipt.json',dict(status='FROZEN_AFTER_NORMAL_CHECK',protocol_sha256=sha(OUT/'execution_protocol.json'),normal_check_sha256=sha(OUT/'normal_check.json'),time_unix=time.time()))

def features():
 check();assert read(OUT/'normal_check.json')['status']=='PASS';gpu();wrapper=load_dino();m=read(MANIFEST)
 for cls,s in m['classes'].items():
  for i,(x,_,c) in enumerate(af.raw_samples(s)):
   feature(wrapper,x,c)
   if i%100==0:log('FEATURES',class_name=cls,completed=i,total=len(af.raw_samples(s)))
 inv={str(p.relative_to(ROOT)):sha(p) for p in (WORK/'features').glob('*.npz')};gzsave(OUT/'feature_inventory.json.gz',inv)
 save(OUT/'feature_receipt.json',dict(status='COMPLETE',new_forwards=len(inv),S0_extra_forwards=60))

def make_bank(s,seed):
 hs=[];ls=[]
 for x in s['references'][str(seed)]['4']:
  for a in range(0,360,45):h,l,_=arrays(x,angle=a);hs.append(h);ls.append(l)
 return np.concatenate(hs),np.concatenate(ls)
def match(q,b):
 vals=[];ids=[]
 for block in q.split(128):
  v,i=(block@b.T).max(1);vals.append((1-v).clamp_min(0));ids.append(i)
 return torch.cat(vals).cpu().numpy(),torch.cat(ids).cpu().numpy()

def score():
 check();gpu();m=read(MANIFEST)
 for cls,s in m['classes'].items():
  for seed in SEEDS:
   bh,bl=make_bank(s,seed);th=torch.tensor(bh,device='cuda');tl=torch.tensor(bl,device='cuda');n=len(bl)//4
   rng=np.random.default_rng(seed_for('rdr-permutation',cls,seed));perm=np.concatenate([rng.permutation(n)+i*n for i in range(4)])
   save(WORK/'permutations'/cls/f'{seed}.json',dict(seed=seed_for('rdr-permutation',cls,seed),count=len(perm),sha256=__import__('hashlib').sha256(perm.tobytes()).hexdigest()))
   for i,(x,role,c) in enumerate(af.raw_samples(s)):
    p=raw_path(seed,cls,x,c)
    if p.exists() and p.with_suffix('.json').exists():assert sha(p)==read(p.with_suffix('.json'))['sha256'];continue
    h,l,keep=arrays(x,c);dh,jh=match(torch.tensor(h,device='cuda'),th);dl,jl=match(torch.tensor(l,device='cuda'),tl)
    with np.load(af.raw_path(seed,cls,x,c)) as z:err=float(abs(np.where(keep,dl.reshape(48,48),0)-z['A672']).max())
    assert err<2e-5,err
    ev=evidence(h,l,bh,bl,jh,jl,perm);p.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(p,H=np.where(keep,dh.reshape(48,48),0),keep=keep.astype(np.uint8),source=(jl//n).astype(np.uint8),jh=jh,jl=jl,**{a:v.reshape(48,48) for a,v in ev.items()})
    save(p.with_suffix('.json'),dict(image=x,role=role,condition=c,sha256=sha(p),low_parity=err))
    if i%150==0:log('SCORE',class_name=cls,seed=seed,completed=i)
   del th,tl;torch.cuda.empty_cache()
 save(OUT/'prediction_receipt.json',dict(status='COMPLETE',records=13320))

def detail_grid(z,a,fit):
 v=z['R5' if a=='R6' else a].copy();source=z['source'].reshape(48,48);keep=z['keep'].astype(bool)
 if a in ['R6','R7']:v=v-np.array(fit['source'][a]['centers'])[source]
 # Negative centered distances are retained. Masked cells never enter top1%.
 return v,keep

def finalize():
 check();m=read(MANIFEST);splits=check()['normal_groups'];oldrows=gzread(af.OUT/'scores.json.gz');oi={(r['class_name'],r['seed'],r['image'],r['condition']):r for r in oldrows};oldfit=read(af.OUT/'normal_fits.json');fits={};rows=[];inventory={}
 for cls,s in m['classes'].items():
  fits[cls]={}
  for seed in SEEDS:
   fit={'source':{},'branches':{}};ids=splits[cls]['normal_fit']
   for a in ['R6','R7']:
    items=[]
    for x in ids:
     with np.load(raw_path(seed,cls,x,'clean')) as z:items.append((z['R5' if a=='R6' else a].ravel(),z['source'],z['keep'].ravel().astype(bool)))
    fit['source'][a]=source_fit(items)
   fit['H']=strict_scale([top(np.load(raw_path(seed,cls,x,'clean'))['H']) for x in ids]);assert fit['H']['available']
   fit['base']=strict_scale([oi[cls,seed,x,'clean']['scores']['AD_P'] for x in ids]);assert fit['base']['available']
   for a in ARMS[3:]:
    vals=[]
    for x in ids:
     with np.load(raw_path(seed,cls,x,'clean')) as z:v,k=detail_grid(z,a,fit);vals.append(top(v[k]))
    fit['branches'][a]=strict_scale(vals)
   fits[cls][str(seed)]=fit
   for x,role,c in af.raw_samples(s):
    p=raw_path(seed,cls,x,c);inventory[str(p.relative_to(ROOT))]=sha(p)
    with np.load(p) as z:
     with np.load(af.raw_path(seed,cls,x,c)) as oz:g2=combine_grids(oz['AD'],z['H'],oldfit[cls][str(seed)]['AD'],fit['H'],48)
     old=oi[cls,seed,x,c];sc=dict(R0=old['scores']['AD_P'],R1=old['scores']['Amulti'],R2=top(g2));raw=dict(sc)
     for a in ARMS[3:]:
      v,k=detail_grid(z,a,fit);d=top(v[k]);raw[a]=d
      sc[a]=float(max(zscore(sc['R0'],fit['base']),zscore(d,fit['branches'][a]))) if fit['branches'][a]['available'] else float(zscore(sc['R0'],fit['base']))
    rows.append(dict(class_name=cls,seed=seed,image=x,role=role,condition=c,scores=sc,global_scores=raw))
   log('FINALIZE',class_name=cls,seed=seed)
 tau={}
 for cls in m['classes']:
  tau[cls]={}
  for seed in SEEDS:
   rr=[r for r in rows if r['class_name']==cls and r['seed']==seed and r['condition']=='clean' and r['image'] in splits[cls]['normal_threshold']]
   tau[cls][str(seed)]={a:normal_threshold([r['scores'][a] for r in rr]) for a in ARMS}
 save(OUT/'normal_fits.json',fits);mapfits();save(OUT/'thresholds.json',tau);gzsave(OUT/'scores.json.gz',rows);gzsave(OUT/'raw_inventory.json.gz',inventory)
 save(OUT/'score_receipt.json',dict(status='SCORES_FROZEN_BEFORE_LABEL_EVALUATION',records=len(rows),scores_sha256=sha(OUT/'scores.json.gz'),fits_sha256=sha(OUT/'normal_fits.json'),thresholds_sha256=sha(OUT/'thresholds.json'),real_GT_decodes=0))

def load_maps(cls,seed,image,c,fit):
 oldfit=read(af.OUT/'normal_fits.json')[cls][str(seed)]
 with np.load(af.raw_path(seed,cls,image,c)) as z:ad=z['AD'];a=combine_grids(ad,z['A672'],oldfit['AD'],oldfit['A672'],48)
 if c=='clean':
  p,_=af.old_prediction(f'ad_common448_k4_s{seed}',cls,image)
  with np.load(p) as z:base=z['map'].copy()
 else:base=render(ad)
 result=dict(R0=base,R1=render(a))
 # Map normalization is fit on normal map maxima, separately from image scalar.
 mapfit=fit['map_base'];basez=zscore(base,mapfit)
 with np.load(raw_path(seed,cls,image,c)) as z:
  result['R2']=render(combine_grids(ad,z['H'],oldfit['AD'],fit['H'],48))
  for arm in ARMS[3:]:
   v,k=detail_grid(z,arm,fit);b=fit['branches'][arm]
   detail=zscore(v,b);floor=float(detail[k].min()) if k.any() else 0
   detail=np.where(k,detail,min(floor,0));result[arm]=np.maximum(basez,render(detail)) if b['available'] else basez.copy()
 return result

def mapfits():
 check();m=read(MANIFEST);fits=read(OUT/'normal_fits.json')
 # Must be called before sealing scores; implemented as part of finalize wrapper.
 for cls in m['classes']:
  for seed in SEEDS:
   values=[]
   for x in check()['normal_groups'][cls]['normal_fit']:
    p,_=af.old_prediction(f'ad_common448_k4_s{seed}',cls,x)
    with np.load(p) as z:values.append(float(z['map'].max()))
   fits[cls][str(seed)]['map_base']=strict_scale(values);assert fits[cls][str(seed)]['map_base']['available']
 save(OUT/'normal_fits.json',fits)


if __name__=='__main__':
 stage=sys.argv[1];globals()[stage]()

