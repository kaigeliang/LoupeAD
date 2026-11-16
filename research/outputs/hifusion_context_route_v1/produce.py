"""Normal-only structural context routing, fixed before test-label evaluation."""
import os
os.environ.update(XFORMERS_DISABLED='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
from pathlib import Path
import sys,json,time,hashlib
import numpy as np
import cv2,torch
from PIL import Image
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parent;SOURCE=Path.home()/'runs/hifusion_context_halo_20261115/source'
sys.path.insert(0,str(SOURCE));import pilot_core as core;import geometry
core.ROOT=SOURCE
read,save,sha=core.read,core.save,core.sha
SEEDS=(17,29,43);CLASSES=('capsules','chewinggum','candle');ARMS=('HiFusion','ContextRouteHi','DetailRouteHi')
START=time.monotonic();FORWARDS=0

def budget():
 assert time.monotonic()-START<14400,'WALL_CAP'
 assert FORWARDS<=14472,'FORWARD_CAP'
 if torch.cuda.is_initialized():assert torch.cuda.max_memory_allocated()<8*1024**3,'GPU_MEMORY_CAP'
def descriptor(features):
 v=np.asarray(features,dtype=np.float64).reshape(-1,384).mean(0);n=np.linalg.norm(v);assert n>1e-12
 return v/n

def views(image,condition):
 with Image.open(SOURCE/'assets/rgb'/image) as f:a=np.asarray(f.convert('RGB'))
 h,w=a.shape[:2];im=Image.fromarray(geometry.stress_rgb(a,condition))
 def crops(fraction):
  cw,ch=round(fraction*w/7),round(fraction*h/7)
  return [np.asarray(im.crop((x,y,x+cw,y+ch)).resize((448,448),Image.Resampling.BILINEAR)) for y in (0,h-ch) for x in (0,w-cw)]
 return np.asarray(im.resize((448,448),Image.Resampling.BILINEAR)),crops(4),crops(5),(w,h)
def rotations(vs):
 out=[]
 for angle in range(0,360,45):
  mat=cv2.getRotationMatrix2D((224,224),angle,1.)
  out.extend(v if angle==0 else cv2.warpAffine(v,mat,(448,448),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_DEFAULT) for v in vs)
 return out

def encode(model,images):
 global FORWARDS
 budget();v=core.encode(model,images);FORWARDS+=len(images);budget();return v

def whole(model,im):
 global FORWARDS
 budget()
 with torch.inference_mode():
  x=torch.from_numpy(im.transpose(2,0,1).copy()).unsqueeze(0).cuda().float()/255
  x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
  raw=model.get_intermediate_layers(x)[0];FORWARDS+=1
  return raw.cpu().numpy()[0],F.normalize(raw,dim=-1).cpu().numpy()[0]

def init():
 assert os.environ.get('CUDA_VISIBLE_DEVICES')=='GPU-33996de9-eec4-e94b-5ce9-97e14150f401','WRONG_GPU'
 torch.set_num_threads(4);cv2.setNumThreads(1);torch.manual_seed(20261023);np.random.seed(0)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True);torch.cuda.set_per_process_memory_fraction(.16)
 sys.path.insert(0,str(SOURCE/'assets/third_party/dinov2'))
 from dinov2.hub.backbones import dinov2_vits14
 m=dinov2_vits14(pretrained=False);m.load_state_dict(torch.load(SOURCE/'assets/weights/dinov2_vits14_pretrain.pth',map_location='cpu'),strict=True)
 return m.eval().requires_grad_(False).cuda()

def banks(model,spec):
 cache={};metadata={}
 for image in sorted(set(x for refs in spec['references'].values() for x in refs)):
  w,hi,halo,_=views(image,'clean');wf=encode(model,rotations([w])).reshape(-1,384);hf=encode(model,rotations(hi)).reshape(-1,384);cf=encode(model,rotations(halo))
  dp,cp=descriptor(hf),descriptor(cf);cache[image]={'whole':torch.from_numpy(wf).cuda(),'detail':torch.from_numpy(hf).cuda(),'dp':dp,'cp':cp}
  metadata[image]={'whole_bank_sha256':hashlib.sha256(wf.tobytes()).hexdigest(),'detail_bank_sha256':hashlib.sha256(hf.tobytes()).hexdigest(),'detail_prototype':dp.tolist(),'context_prototype':cp.tolist()}
 combined={s:{'whole':torch.cat([cache[x]['whole'] for x in spec['references'][str(s)]]),'detail':torch.cat([cache[x]['detail'] for x in spec['references'][str(s)]])} for s in SEEDS}
 return cache,combined,metadata

def fused(w,h,sc):return (.5*w/sc['W']['iqr']+.5*h/sc['H']['iqr']).astype(np.float32)
def scoring(m,p):return float(max(core.z(core.top(m),p['top']),core.z(float(m.max()),p['max'])))

def run():
 p=read(ROOT/'protocol.json');assert not (ROOT/'score_seal.json').exists()
 for f,h in p['code_hashes'].items():assert sha(ROOT/f)==h,f
 for f,h in p['input_hashes'].items():assert sha(ROOT/f)==h,f
 deps=read(ROOT/'dependencies.json')
 for f,h in deps['files'].items():assert sha(SOURCE/f)==h,f
 manifest=read(ROOT/'inputs/manifest.json')
 # Scalar unit: tie follows source order; descriptor is invariant to equal replication.
 x=np.eye(384,dtype=np.float32)[:4];assert np.allclose(descriptor(x),descriptor(np.tile(x,(3,1))));assert np.argmax([1.,1.])==0
 save(ROOT/'preflight.json',{'status':'PASS','protocol_sha256':sha(ROOT/'protocol.json'),'dependencies_sha256':sha(ROOT/'dependencies.json'),'resources':core.resource(),'descriptor_unit':'PASS'})
 model=init();files=[];parities=[];subset_max_violation=0.
 for cls in CLASSES:
  spec=manifest['classes'][cls];ix=read(ROOT/'inputs'/cls/'halo_index.json');rows=ix['rows'];source_ids=ix['source_indices'];n=len(rows)
  assert [i for i,r in enumerate(rows) if r['group']=='normal_fit']==list(range(50))
  assert [i for i,r in enumerate(rows) if r['group']=='normal_threshold']==list(range(50,100))
  sets=[set(spec[x]) for x in ('normal_fit','normal_threshold','test')];assert all(not sets[i]&sets[j] for i in range(3) for j in range(i))
  for seed in SEEDS:
   refs=spec['references'][str(seed)];assert len(refs)==len(set(refs))==4 and not set(refs)&set.union(*sets)
  cache,combined,bankmeta=banks(model,spec);save(ROOT/f'{cls}_banks.json',{'reference_order':spec['references'],'banks':bankmeta});files.append(f'{cls}_banks.json')
  fitmaps=np.lib.format.open_memmap(ROOT/f'{cls}_fit_maps.npy',mode='w+',dtype=np.float32,shape=(3,50,4,448,448))
  params={};scalars={str(s):{a:[] for a in ARMS} for s in SEEDS};base={str(s):[] for s in SEEDS};scores={str(s):{a:[] for a in ARMS} for s in SEEDS};routes={str(s):[] for s in SEEDS}
  old={s:read(ROOT/'inputs'/cls/f'baseline_{s}_scores.json') for s in SEEDS};oldp={s:read(ROOT/'inputs'/cls/f'baseline_{s}_parameters.json') for s in SEEDS};oldnative={s:np.load(ROOT/'inputs'/cls/f'baseline_{s}_native_top.npy') for s in SEEDS}
  for j,r in enumerate(rows):
   budget();w,hi,halo,wh=views(r['image'],r['condition']);raw,wf=whole(model,w);hf=encode(model,hi);cf=encode(model,halo)
   keep=geometry.foreground_mask(raw,SOURCE/'assets/third_party/AnomalyDINO/src/backbones.py')
   queryp={'context':np.stack([descriptor(x) for x in cf]),'detail':np.stack([descriptor(x) for x in hf])}
   for si,seed in enumerate(SEEDS):
    ss=str(seed);refs=spec['references'][ss];wg=np.where(keep,core.match(wf,combined[seed]['whole'])[0],0).astype(np.float32);W=core.render_whole(wg);allgrid=core.match(hf,combined[seed]['detail']);Hs=[core.stitch(allgrid,wh,keep)];rr={}
    for key in ('context','detail'):
     protos=np.stack([cache[x]['cp' if key=='context' else 'dp'] for x in refs]);sim=queryp[key]@protos.T;chosen=sim.argmax(1);sorted_sim=np.sort(sim,axis=1);grids=[]
     for corner,refidx in enumerate(chosen):
      grid=core.match(hf[corner],cache[refs[int(refidx)]]['detail'])[0];violation=float(np.max(allgrid[corner]-grid));subset_max_violation=max(subset_max_violation,violation);assert violation<=2e-6,('SUBSET_DISTANCE',violation);grids.append(grid)
     Hs.append(core.stitch(np.stack(grids),wh,keep));rr[key]={'chosen_source_indices':chosen.tolist(),'cosine_margin':(sorted_sim[:,-1]-sorted_sim[:,-2]).tolist(),'mean_raw_distance_lift':float(np.mean(np.stack(grids)-allgrid))}
    routes[ss].append(rr);native=core.top(wg);base[ss].append(native)
    prev=old[seed][source_ids[j]];assert all(prev[k]==r[k] for k in ('image','condition','group'))
    reference_score=prev['scores']['HiFusion'];got=scoring(fused(W,Hs[0],oldp[seed]['scales']),oldp[seed]['arms']['HiFusion']);err=abs(got-reference_score);nerr=abs(native-float(oldnative[seed][source_ids[j]]))
    assert err<=2e-4+1e-5*abs(reference_score) and nerr<=2e-5,('ORIGINAL_PARITY',cls,seed,j,err,nerr)
    parities.append({'class':cls,'seed':seed,'row':j,'HiFusion_score_abs_error':err,'native_abs_error':nerr})
    if j<50:fitmaps[si,j]=np.stack([W]+Hs)
    if j==49:
     params[ss]={}
     for ai,a in enumerate(ARMS):
      sc={'W':core.fit([core.top(fitmaps[si,k,0]) for k in range(50)]),'H':core.fit([core.top(fitmaps[si,k,ai+1]) for k in range(50)])}
      fs=[fused(fitmaps[si,k,0],fitmaps[si,k,ai+1],sc) for k in range(50)];sp={'scales':sc,'top':core.fit([core.top(x) for x in fs]),'max':core.fit([float(x.max()) for x in fs])};params[ss][a]=sp
      scalars[ss][a]=[[core.top(x),float(x.max())] for x in fs];scores[ss][a]=[scoring(x,sp) for x in fs]
    elif j>=50:
     for ai,a in enumerate(ARMS):
      sp=params[ss][a];fm=fused(W,Hs[ai],sp['scales']);scalars[ss][a].append([core.top(fm),float(fm.max())]);scores[ss][a].append(scoring(fm,sp))
   if j%20==0 or j==n-1:
    fitmaps.flush();save(ROOT/'progress.json',{'class':cls,'rows_complete':j+1,'rows_total':n,'forward_views':FORWARDS,'elapsed_seconds':time.monotonic()-START});print(cls,j+1,n,FORWARDS,flush=True)
  fitmaps.flush();assert sum(f.stat().st_size for f in ROOT.rglob('*') if f.is_file())<16*1024**3
  result={'rows':rows,'seeds':{}}
  for seed in SEEDS:
   ss=str(seed);out={}
   for a in ARMS:
    assert len(scores[ss][a])==n
    if a=='HiFusion':
     expected=np.array([old[seed][k]['scores']['HiFusion'] for k in source_ids]);assert np.all(abs(np.array(scores[ss][a])-expected)<=2e-4+1e-5*abs(expected)),'REFIT_HIFUSION_PARITY'
     tau=float(np.sort(scores[ss][a][50:100])[48]);assert np.array_equal(np.array(scores[ss][a])>tau,expected>oldp[seed]['arms']['HiFusion']['threshold']),'REFIT_HIFUSION_DECISIONS'
    out[a]={'scores':scores[ss][a],'threshold':float(np.sort(scores[ss][a][50:100])[48]),'parameters':params[ss][a],'fused_top_max':scalars[ss][a]}
   out['AnomalyDINO_controlled']={'scores':base[ss],'threshold':float(np.sort(base[ss][50:100])[48])};result['seeds'][ss]={'arms':out}
  save(ROOT/f'{cls}_scores.json',result);save(ROOT/f'{cls}_routes.json',routes);files += [f'{cls}_scores.json',f'{cls}_routes.json',f'{cls}_fit_maps.npy'];del fitmaps,cache,combined;torch.cuda.empty_cache()
 budget();assert FORWARDS==14472,FORWARDS
 save(ROOT/'parity.json',{'status':'PASS','rows':parities,'subset_max_violation':subset_max_violation});files.append('parity.json')
 save(ROOT/'score_seal.json',{'status':'SEALED','files':{f:sha(ROOT/f) for f in files},'protocol_sha256':sha(ROOT/'protocol.json'),'forward_views':FORWARDS,'training_updates':0,'gpu_uuid':os.environ['CUDA_VISIBLE_DEVICES'],'test_GT_used':False,'elapsed_seconds':time.monotonic()-START,'peak_gpu_bytes':torch.cuda.max_memory_allocated()});print('SCORES_SEALED',FORWARDS,flush=True)
if __name__=='__main__':
 try:run()
 except Exception as e:save(ROOT/'failure.json',{'error':repr(e),'forward_views':FORWARDS,'elapsed_seconds':time.monotonic()-START});raise
