"""Fixed six-class crop expansion. Shared query encoding, seed-specific banks.
No label/GT arrays are loaded by this producer. Frozen normal calibration only.
"""
import os
os.environ['XFORMERS_DISABLED']='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['OMP_NUM_THREADS']='4'
os.environ['OPENBLAS_NUM_THREADS']='4'
import argparse,hashlib,json,time,sys
from pathlib import Path
import numpy as np
import pilot_core as core
from geometry import load_views,foreground_mask
ROOT=Path(__file__).resolve().parent;core.ROOT=ROOT
read,save,sha=core.read,core.save,core.sha
SEEDS=(17,29,43)
CONDITIONS=('clean','dim_070','bright_130','shift_12_m8')
CLASSES=('candle','capsules','cashew','chewinggum','fryum','pipe_fryum')
WORKERS={'0':['candle','fryum','pipe_fryum'],'1':['capsules','cashew','chewinggum']}
PILOT=ROOT.parent/'p3_native_crop_v1_20261023'
SOURCE_NAMES=('run.py','pilot_core.py','geometry.py')
PILOT_RECEIPT_SHA='517ad47f68719cba1ada92175ecbdc5bc501862b05c5a6cab383c8348b65900e'
PILOT_PRODUCER_SHA='c3c3e5561da845d2847fb21a5b4371bd636cf2dff69ecdbaafada84dabb706d5'
def verify_pilot():
 assert sha(PILOT/'score_receipt.json')==PILOT_RECEIPT_SHA
 r=read(PILOT/'score_receipt.json');assert r['status']=='SCORES_SEALED'
 assert r['producer_sha256']==PILOT_PRODUCER_SHA==sha(ROOT/'pilot_core.py')==sha(PILOT/'run.py')
 for name in ('rawmaps.npy','index.json','parameters.json','scores.json','protocol.json'):
  assert sha(PILOT/name)==r['artifacts'][name],('PILOT_ARTIFACT',name)
 return dict(receipt_sha256=PILOT_RECEIPT_SHA,producer_sha256=PILOT_PRODUCER_SHA,artifacts=r['artifacts'])
def evaluation_bindings():
 plan=read(ROOT/'evaluation_plan.json');assert plan['status']=='FROZEN_BEFORE_RESULTS'
 assert plan['source_sha256']==sha(ROOT/'evaluate.py')
 return {n:sha(ROOT/n) for n in ('evaluate.py','evaluation_plan.json')}

def log(stage,worker='main',**kw):
 o=dict(stage=stage,worker=worker,pid=os.getpid(),time_unix=time.time(),**kw)
 save(ROOT/f'progress_{worker}.json',o);print(json.dumps(o),flush=True)
def sources():return {n:sha(ROOT/n) for n in SOURCE_NAMES}
def verify():
 p=read(ROOT/'protocol.json');assert p['source_sha256']==sources()
 assert p['pilot_anchor']==verify_pilot()
 assert p['evaluation_bindings']==evaluation_bindings()
 for n,h in p['input_files'].items():assert sha(ROOT/n)==h,n
 return p
def freeze():
 assert not (ROOT/'protocol.json').exists()
 pilot_anchor=verify_pilot();eval_bind=evaluation_bindings()
 m=read(ROOT/'assets/manifest.json');assert set(m['classes'])==set(CLASSES)
 assert len(m['records'])==4440
 refs=set()
 for cls,s in m['classes'].items():
  groups=[set(s[x]) for x in ('normal_fit','normal_threshold','test')]
  assert len(groups[0])==len(groups[1])==50
  assert all(not a&b for i,a in enumerate(groups) for b in groups[i+1:])
  for seed in SEEDS:
   rr=s['references'][str(seed)];assert len(rr)==len(set(rr))==4
   assert not set(rr)&set.union(*groups);refs.update(rr)
 assert len(refs)==71
 gt=read(ROOT/'evaluation_package_receipt.json')
 evfiles={f'evaluation/{n}':v['sha256'] for n,v in gt['inventory'].items()}
 save(ROOT/'evaluationinput_seal.json',dict(status='SEALED_BEFORE_SCORES',artifacts=evfiles,package_receipt_sha256=sha(ROOT/'evaluation_package_receipt.json'),time_unix=time.time()))
 inputs={str(f.relative_to(ROOT)):sha(f) for f in sorted((ROOT/'assets').rglob('*')) if f.is_file() and '__pycache__' not in str(f)}
 save(ROOT/'protocol.json',dict(version='crop6-v1',pilot_anchor=pilot_anchor,evaluation_bindings=eval_bind,classes=list(CLASSES),seeds=list(SEEDS),K=4,conditions=list(CONDITIONS),normal_fit=50,normal_threshold=50,threshold='rank49 strict greater; fit/threshold clean only, shared acrossconditions',primary='HiFusion',arms=['AD_P']+list(core.ARMS),geometry='unchanged pilot2x2 round4/7source dimension,25%nominaloverlap,reference crop-then-rotate8angles,448bilinear',maps='unchanged pilot rawdistance/overlapmean/sharedwholekeep/sigma4',fusion='unchanged scale-only equal whole/crop normalized by cleanfit50map-top1%IQR',readout='AD_P native32top +rendermax; others448top +rendermax; max of cleanfit50 median/IQR zscores',stress_version='matched-original-space-v2',stress='source RGB float64rint clip .7/1.3; native shift round(12*w/448),round(-8*h/448),nearest reflect101; derive ALL whole/Hi/Lo views afterward',GT='same native shift and reflect101 then PILnearest448; original labels retained; emptypositive audit makes affected condition gate ineligible',reference='alwaysclean,4 original images and8rotations; all reference tokens',foreground='clean cached exactbaseline keep; stress pinned official raw-feature PCA seed0threshold10 adaptive+legacyflatteneddilation; all arms sharekeep',old_AF='old stress operates on448 first; not matchedprimary comparison',new_forward_images=45072,unique_queries=4440,unique_reference_sources=71,scored_records=13320,source_sha256=sources(),input_files=inputs,worker_classes=WORKERS,worker_gpu_wallclock_cap_seconds=3600,gpu_cards=2,allocator_fraction=.45,query_chunk=256,batch=8,training_updates=0,evaluationinput_seal_sha256=sha(ROOT/'evaluationinput_seal.json'),pilot_root=str(PILOT),pilot_protocol_sha256=sha(PILOT/'protocol.json'),authorization='User authorized oldsix,three seeds,light+shift conditions aftercomputeestimate; preserveDPM; local-only,no push',created_unix=time.time()))
 log('FROZEN',records=13320,forwards=45072)
def whole_features(model,rgbs):
 import torch
 from torch.nn import functional as F
 with torch.inference_mode():
  x=torch.from_numpy(np.stack(rgbs).transpose(0,3,1,2).copy()).cuda().float()/255
  x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
  raw=model.get_intermediate_layers(x)[0]
  return raw.cpu().numpy(),F.normalize(raw,dim=-1).cpu().numpy()
def make_banks(model,spec):
 import torch,cv2
 ref_ids=sorted(set(x for seed in SEEDS for x in spec['references'][str(seed)]));byimage={};hashes={}
 for image in ref_ids:
  whole,hi,lo,_=load_views(ROOT,image,'clean');views=[[],[],[]]
  for angle in range(0,360,45):
   mat=cv2.getRotationMatrix2D((224,224),angle,1.)
   def rot(v):return v if angle==0 else cv2.warpAffine(v,mat,(448,448),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_DEFAULT)
   views[0].append(rot(whole));views[1].extend(rot(v) for v in hi);views[2].extend(rot(v) for v in lo)
  byimage[image]=[core.encode(model,vs).reshape(-1,384) for vs in views]
  hashes[image]=[hashlib.sha256(v.tobytes()).hexdigest() for v in byimage[image]]
 result={};bankhash={}
 for seed in SEEDS:
  arrays=[np.concatenate([byimage[x][branch] for x in spec['references'][str(seed)]]) for branch in range(3)]
  assert [len(x) for x in arrays]==[32768,131072,131072]
  bankhash[str(seed)]=[hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]
  result[seed]=[torch.from_numpy(a).cuda() for a in arrays]
 return result,dict(reference_feature_hashes=hashes,bank_hashes=bankhash,new_forward_images=len(ref_ids)*72)
def query(model,row,base,cleanloc):
 t=time.perf_counter();whole,hi,lo,wh=load_views(ROOT,row['image'],row['condition']);prep=time.perf_counter()-t
 t=time.perf_counter();raw,w=whole_features(model,[whole]);c=core.encode(model,hi+lo);encode=time.perf_counter()-t
 t=time.perf_counter()
 if row['condition']=='clean':keep=base['keep'][cleanloc[row['image']]].astype(bool)
 else:keep=foreground_mask(raw[0],ROOT/'assets/third_party/AnomalyDINO/src/backbones.py').reshape(32,32)
 return (w,c[:4],c[4:],wh,keep),dict(prepare=prep,encode=encode,mask=time.perf_counter()-t)
def maps_from_query(q,banks):
 w,hi,lo,wh,keep=q
 native=np.where(keep,core.match(w,banks[0])[0],0).astype(np.float32)
 h=core.match(hi,banks[1]);l=core.match(lo,banks[2])
 return np.stack([core.render_whole(native),core.stitch(h,wh,keep),core.stitch(l,wh,keep)]),core.top(native),native
def clean_lookup(spec):return {x:i for i,x in enumerate(spec['normal_fit']+spec['normal_threshold']+spec['test'])}
def benchmark():
 p=verify();assert not (ROOT/'benchmark.json').exists();import torch
 start=time.perf_counter();model,snap=core.setup();m=read(ROOT/'assets/manifest.json')
 with np.load(ROOT/'assets/parity.npz') as z:expected=z['features'];ids=z['images'].tolist()
 fresh=[];mask_checks=[]
 for j,image in enumerate(ids):
  whole,*_=load_views(ROOT,image,'clean');raw,f=whole_features(model,[whole]);fresh.append(f[0])
  cls=image.split('/')[0];spec=m['classes'][cls];b=np.load(ROOT/'assets/clean_baseline'/f'{cls}.npz');expected_keep=b['keep'][clean_lookup(spec)[image]].astype(bool)
  observed=foreground_mask(raw[0],ROOT/'assets/third_party/AnomalyDINO/src/backbones.py').reshape(32,32)
  n=int((expected_keep!=observed).sum());assert n==0,(image,'PCA_MASK_PARITY',n)
  mask_checks.append(dict(image=image,mask_disagreement=n))
 feature_error=float(abs(np.array(fresh)-expected/np.linalg.norm(expected,axis=-1,keepdims=True)).max());assert feature_error<2e-5
 cls='candle';spec=m['classes'][cls];base=np.load(ROOT/'assets/clean_baseline'/f'{cls}.npz');loc=clean_lookup(spec)
 t=time.perf_counter();banks,binfo=make_banks(model,spec);torch.cuda.synchronize();bankseconds=time.perf_counter()-t
 times=[];native_errors=[]
 scratch=np.lib.format.open_memmap(ROOT/'benchmark_normal_maps.npy',mode='w+',dtype=np.float32,shape=(8,3,3,448,448))
 k=0
 for condition in CONDITIONS:
  for image in spec['normal_fit'][:2]:
   t=time.perf_counter();q,qt=query(model,dict(image=image,condition=condition),base,loc)
   for si,seed in enumerate(SEEDS):
    out,_,native=maps_from_query(q,banks[seed]);scratch[k,si]=out
    if condition=='clean':
     err=float(abs(native-base['nativeAD'][si,loc[image]]).max());assert err<2e-5;native_errors.append(err)
   scratch.flush();torch.cuda.synchronize();times.append(dict(image=image,condition=condition,total_seconds=time.perf_counter()-t,**qt));k+=1
 mean=float(np.mean([r['total_seconds'] for r in times]));estimate=4440*mean+bankseconds*71/len(binfo['reference_feature_hashes'])
 perworker={worker:(sum(100+4*len(m['classes'][c]['test']) for c in classes)*mean+bankseconds*sum(len(set(x for ss in SEEDS for x in m['classes'][c]['references'][str(ss)])) for c in classes)/len(binfo['reference_feature_hashes'])) for worker,classes in WORKERS.items()}
 status='PASS' if max(perworker.values())*2<3600 else 'BUDGET_BLOCKED'
 save(ROOT/'benchmark.json',dict(status=status,protocol_sha256=sha(ROOT/'protocol.json'),source_sha256=sources(),feature_max_error=feature_error,mask_checks=mask_checks,native_clean_max_error=max(native_errors),benchmark_queries=times,reference_build_seconds=bankseconds,reference_images=len(binfo['reference_feature_hashes']),estimated_total_card_seconds=estimate,estimated_worker_seconds=perworker,conservative_2x_worker_seconds={k:2*v for k,v in perworker.items()},estimate_excludes='assettransfer,CPUevaluation,finalmaphash/scalarcalibration,coldmodelstartup',new_forward_images=12+binfo['new_forward_images']+8*9,peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),wall_seconds=time.perf_counter()-start,resources_before=snap,resources_after=core.resource(),torch_version=torch.__version__))
 log('BENCHMARK_COMPLETE',status=status,card_seconds=estimate,workers=perworker)
def score_group(directory,index,raw,native_top,protocol):
 fi=np.array([i for i,r in enumerate(index) if r['group']=='normal_fit']);ti=np.array([i for i,r in enumerate(index) if r['group']=='normal_threshold'])
 scales={a:core.fit([core.top(raw[i,k]) for i in fi]) for k,a in enumerate(('W','H','L'))}
 allarms=('AD_P',)+core.ARMS;scalar={a:np.empty((len(index),2)) for a in allarms}
 for i in range(len(index)):
  scalar['AD_P'][i]=native_top[i],float(raw[i,0].max())
  for a,v in core.arm_maps(raw[i],scales).items():scalar[a][i]=core.top(v),float(v.max())
 params={};scores=[dict(**r,index=i,scores={}) for i,r in enumerate(index)]
 for a in allarms:
  tp=core.fit(scalar[a][fi,0]);mp=core.fit(scalar[a][fi,1]);ss=np.maximum(core.z(scalar[a][:,0],tp),core.z(scalar[a][:,1],mp))
  tau=float(np.sort(ss[ti])[48]);params[a]=dict(top=tp,max=mp,threshold=tau)
  for i,s in enumerate(ss):scores[i]['scores'][a]=float(s)
 save(directory/'parameters.json',dict(scales=scales,arms=params));save(directory/'scores.json',scores)
 files=('rawmaps.npy','native_top.npy','index.json','parameters.json','scores.json')
 save(directory/'score_receipt.json',dict(status='SCORES_SEALED',artifacts={n:sha(directory/n) for n in files},protocol_sha256=sha(ROOT/'protocol.json'),source_sha256=sources(),records=len(index),time_unix=time.time()))
def pilot_parity(cls,seed,index,raw,directory):
 if cls not in ('capsules','cashew') or seed!=17:return None
 oldindex=read(PILOT/'index.json');oldraw=np.load(PILOT/'rawmaps.npy',mmap_mode='r');oldscore=read(PILOT/'scores.json');scores=read(directory/'scores.json');params=read(directory/'parameters.json');op=read(PILOT/'parameters.json')[cls]
 loc={r['image']:i for i,r in enumerate(oldindex) if r['class_name']==cls};errs=[];se=[];mismatch=0
 for i,r in enumerate(index):
  if r['condition']!='clean':continue
  j=loc[r['image']];errs.append(float(abs(raw[i]-oldraw[j]).max()))
  for a in ('AD_P',)+core.ARMS:
   se.append(abs(scores[i]['scores'][a]-oldscore[j]['scores'][a]))
   mismatch+=int((scores[i]['scores'][a]>params['arms'][a]['threshold'])!=(oldscore[j]['scores'][a]>op['arms'][a]['threshold']))
 assert max(errs)<2e-5 and max(se)<2e-4 and mismatch==0,(cls,'PILOT_PARITY',max(errs),max(se),mismatch)
 return dict(class_name=cls,seed=seed,map_max_error=max(errs),P_max_error=max(se),decision_mismatches=mismatch,rows=len(errs),pilot_score_receipt_sha256=sha(PILOT/'score_receipt.json'))
def clean_adp_parity(seed,index,directory,base,loc):
 si=SEEDS.index(seed);old=base['historical_ad_p'][si]
 scores=read(directory/'scores.json');params=read(directory/'parameters.json')
 oldtau=float(np.sort(old[50:100])[48]);newtau=params['arms']['AD_P']['threshold']
 errors=[];mismatches=0
 for i,r in enumerate(index):
  if r['condition']!='clean':continue
  a=scores[i]['scores']['AD_P'];b=float(old[loc[r['image']]])
  errors.append(abs(a-b));mismatches+=int((a>newtau)!=(b>oldtau))
 assert max(errors)<2e-4 and abs(newtau-oldtau)<2e-4 and mismatches==0,('CLEAN_ADP_PARITY',seed,max(errors),newtau,oldtau,mismatches)
 return dict(seed=seed,rows=len(errors),score_max_error=max(errors),threshold_error=abs(newtau-oldtau),decision_mismatches=mismatches)
def score(worker):
 p=verify();bench=read(ROOT/'benchmark.json');assert bench['status']=='PASS' and bench['protocol_sha256']==sha(ROOT/'protocol.json')
 import torch
 start=time.perf_counter();model,snap=core.setup();m=read(ROOT/'assets/manifest.json');forwards=0;groupnames=[];parities=[];cleanparities=[];costs=[]
 for cls in WORKERS[worker]:
  def guard():
   if time.perf_counter()-start>p['worker_gpu_wallclock_cap_seconds']:raise RuntimeError('WORKER_BUDGET_STOP_NO_AUTO_EXPAND')
  guard();ct=time.perf_counter();spec=m['classes'][cls];index0=[r for r in m['records'] if r['class_name']==cls];loc=clean_lookup(spec);base=np.load(ROOT/'assets/clean_baseline'/f'{cls}.npz')
  assert list(base['images'])==list(loc)
  t=time.perf_counter();banks,binfo=make_banks(model,spec);torch.cuda.synchronize();bankseconds=time.perf_counter()-t;forwards+=binfo['new_forward_images']
  stores={}
  for seed in SEEDS:
   name=f'{cls}_s{seed}';d=ROOT/'groups'/name;d.mkdir(parents=True,exist_ok=False)
   idx=[dict(**r,seed=seed) for r in index0];save(d/'index.json',idx)
   maps=np.lib.format.open_memmap(d/'rawmaps.npy',mode='w+',dtype=np.float32,shape=(len(idx),3,448,448));tops=np.lib.format.open_memmap(d/'native_top.npy',mode='w+',dtype=np.float64,shape=(len(idx),));stores[seed]=(d,idx,maps,tops);groupnames.append(name)
  parity=0.;times=[]
  for i,r in enumerate(index0):
   guard();t=time.perf_counter();q,qt=query(model,r,base,loc);forwards+=9
   for si,seed in enumerate(SEEDS):
    out,nt,native=maps_from_query(q,banks[seed]);d,idx,raw,tops=stores[seed];raw[i]=out;tops[i]=nt
    if r['condition']=='clean':
     err=float(abs(native-base['nativeAD'][si,loc[r['image']]]).max());parity=max(parity,err);assert err<2e-5,('CLEAN_NATIVE_PARITY',cls,seed,r['image'],err)
   times.append(time.perf_counter()-t)
   if i%50==0:
    for _,_,rr,tt in stores.values():rr.flush();tt.flush()
    log('SCORE_MAPS',worker,class_name=cls,completed=i+1,total=len(index0),forwards=forwards,elapsed_seconds=time.perf_counter()-start)
  for _,_,rr,tt in stores.values():rr.flush();tt.flush()
  del banks;torch.cuda.empty_cache();gpu_class_seconds=time.perf_counter()-ct
  for seed,(d,idx,raw,tops) in stores.items():
   score_group(d,idx,raw,tops,p);par=pilot_parity(cls,seed,idx,raw,d)
   cleanparities.append(dict(class_name=cls,**clean_adp_parity(seed,idx,d,base,loc)))
   if par:parities.append(par)
  costs.append(dict(class_name=cls,unique_queries=len(index0),records=len(index0)*3,bank_seconds=bankseconds,mean_query_seconds=float(np.mean(times)),gpu_class_wall_seconds=gpu_class_seconds,clean_native_max_error=parity,bank_receipt=binfo))
  log('CLASS_SEALED',worker,class_name=cls,seconds=time.perf_counter()-ct)
 save(ROOT/f'worker_{worker}_receipt.json',dict(status='COMPLETE',worker=worker,groups=groupnames,new_forward_images=forwards,pilot_parity=parities,clean_adp_parity=cleanparities,costs=costs,wall_seconds=time.perf_counter()-start,peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),protocol_sha256=sha(ROOT/'protocol.json'),source_sha256=sources(),resources_before=snap,resources_after=core.resource(),torch_version=torch.__version__,time_unix=time.time()))
 log('WORKER_COMPLETE',worker,forwards=forwards,seconds=time.perf_counter()-start)
def seal():
 p=verify();assert not (ROOT/'score_receipt.json').exists();workers=[read(ROOT/f'worker_{w}_receipt.json') for w in WORKERS]
 assert all(x['status']=='COMPLETE' and x['source_sha256']==sources() for x in workers)
 assert sum(x['new_forward_images'] for x in workers)==45072
 groups={}
 for worker in workers:
  for name in worker['groups']:
   f=ROOT/'groups'/name/'score_receipt.json';r=read(f);assert r['status']=='SCORES_SEALED'
   for n,h in r['artifacts'].items():assert sha(f.parent/n)==h,(name,n)
   groups[name]=dict(receipt=str(f.relative_to(ROOT)),sha256=sha(f))
 assert len(groups)==18 and sum(read(ROOT/v['receipt'])['records'] for v in groups.values())==13320
 par=[r for w in workers for r in w['pilot_parity']];assert len(par)==2
 cleanparities=[r for w in workers for r in w['clean_adp_parity']];assert len(cleanparities)==18 and sum(x['rows'] for x in cleanparities)==4680
 assert all(x['decision_mismatches']==0 for x in cleanparities)
 names=['evaluate.py','evaluation_plan.json','protocol.json','assets/manifest.json','evaluationinput_seal.json','worker_0_receipt.json','worker_1_receipt.json','benchmark.json']
 save(ROOT/'score_receipt.json',dict(status='SCORES_SEALED',groups=groups,artifacts={n:sha(ROOT/n) for n in names},source_sha256=sources(),new_forward_images=45072,benchmark_forward_images=read(ROOT/'benchmark.json')['new_forward_images'],total_records=13320,pilot_parity=par,clean_adp_parity=cleanparities,training_updates=0,GT_decodes=0,time_unix=time.time()))
 log('ALL_SCORES_SEALED',records=13320)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('command',choices=['freeze','benchmark','score','seal']);ap.add_argument('--worker',choices=['0','1']);a=ap.parse_args()
 try:
  if a.command=='score':assert a.worker is not None;score(a.worker)
  else:globals()[a.command]()
 except Exception as e:
  save(ROOT/f'{a.command}_{a.worker or "main"}_failure.json',dict(status='FAILED',error=repr(e),time_unix=time.time(),source_sha256=sources()))
  raise
