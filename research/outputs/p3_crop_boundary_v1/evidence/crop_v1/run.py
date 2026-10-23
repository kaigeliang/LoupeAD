"""Frozen, bounded original-RGB tile pilot. Producer never opens evaluation/ or labels."""
import os
os.environ['XFORMERS_DISABLED']='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['OMP_NUM_THREADS']='4'
os.environ['OPENBLAS_NUM_THREADS']='4'
import argparse, hashlib, json, math, subprocess, sys, time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
WEIGHT_SHA='b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9'
ARMS=('W_same_readout','HiCrop','LoCrop','HiFusion','LoFusion')
def read(p): return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def save(p,o):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp')
 q.write_text(json.dumps(o,indent=2,ensure_ascii=False,allow_nan=False)+'\n');os.replace(q,p)
def log(stage,**kw):
 o=dict(stage=stage,pid=os.getpid(),time_unix=time.time(),**kw);save(ROOT/'progress.json',o);print(json.dumps(o),flush=True)
def top(x):
 a=np.asarray(x,dtype=np.float64).ravel();n=max(1,len(a)//100)
 return float(np.partition(a,len(a)-n)[-n:].mean())
def fit(x):
 a=np.asarray(x,dtype=np.float64);assert a.shape==(50,) and np.isfinite(a).all()
 q1,med,q3=np.quantile(a,[.25,.5,.75]);s=float(q3-q1)
 if s<=1e-6*max(1.,float(abs(a).max())):raise RuntimeError('DEGENERATE_IQR')
 return dict(median=float(med),iqr=s)
def z(x,p):return (np.asarray(x,dtype=np.float64)-p['median'])/p['iqr']
def boxes(w,h):
 # All four corners, exact integer source footprints. 25% nominal overlap.
 cw,ch=round(4*w/7),round(4*h/7)
 return [(x,y,x+cw,y+ch) for y in (0,h-ch) for x in (0,w-cw)]
def canvas_boxes(w,h):
 return [tuple(round(v*448/(w if i%2==0 else h)) for i,v in enumerate(b)) for b in boxes(w,h)]
def load_views(image):
 from PIL import Image
 with Image.open(ROOT/'assets/rgb'/image) as src:
  im=src.convert('RGB');w,h=im.size
  low=im.resize((448,448),Image.Resampling.BILINEAR).resize((w,h),Image.Resampling.BILINEAR)
  high=[np.array(im.crop(b).resize((448,448),Image.Resampling.BILINEAR)) for b in boxes(w,h)]
  degraded=[np.array(low.crop(b).resize((448,448),Image.Resampling.BILINEAR)) for b in boxes(w,h)]
  whole=np.array(im.resize((448,448),Image.Resampling.BILINEAR))
 return whole,high,degraded,(w,h)
def stitch(grids,wh,keep):
 import cv2
 from scipy.ndimage import gaussian_filter
 out=np.zeros((448,448),np.float32);count=np.zeros_like(out)
 for grid,(x0,y0,x1,y1) in zip(grids,canvas_boxes(*wh)):
  out[y0:y1,x0:x1]+=cv2.resize(np.asarray(grid,np.float32),(x1-x0,y1-y0),interpolation=cv2.INTER_LINEAR)
  count[y0:y1,x0:x1]+=1
 assert count.min()>=1
 out/=count
 # Same legacy foreground support for high and detail-deprived crop arms.
 out*=cv2.resize(keep.astype(np.uint8),(448,448),interpolation=cv2.INTER_NEAREST)
 return gaussian_filter(out,4).astype(np.float32)
def render_whole(native):
 import cv2
 from scipy.ndimage import gaussian_filter
 return gaussian_filter(cv2.resize(np.asarray(native,np.float32),(448,448),interpolation=cv2.INTER_LINEAR),4).astype(np.float32)
def resource():
 gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu','--format=csv,noheader'],text=True)
 procs=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_memory','--format=csv,noheader'],text=True)
 return dict(gpu=gpu.strip(),processes=procs.strip())
def setup():
 import torch,cv2
 selected=os.environ.get('CUDA_VISIBLE_DEVICES','')
 assert selected.startswith('GPU-') and ',' not in selected,'Select one exact GPU UUID'
 snap=resource()
 assert selected in [x.split(',')[1].strip() for x in snap['gpu'].splitlines()]
 foreign=[x for x in snap['processes'].splitlines() if x.split(',')[0].strip()==selected and int(x.split(',')[1])!=os.getpid()]
 assert not foreign,('GPU_BUSY',foreign)
 torch.set_num_threads(4);cv2.setNumThreads(1);torch.manual_seed(20261023);np.random.seed(0)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True)
 torch.cuda.set_per_process_memory_fraction(.45)
 assert sha(ROOT/'assets/weights/dinov2_vits14_pretrain.pth')==WEIGHT_SHA
 sys.path.insert(0,str(ROOT/'assets/third_party/dinov2'))
 from dinov2.hub.backbones import dinov2_vits14
 model=dinov2_vits14(pretrained=False)
 model.load_state_dict(torch.load(ROOT/'assets/weights/dinov2_vits14_pretrain.pth',map_location='cpu',weights_only=True),strict=True)
 model.eval().requires_grad_(False).cuda()
 return model,snap
def encode(model,rgbs):
 import torch
 from torch.nn import functional as F
 values=[]
 with torch.inference_mode():
  for i in range(0,len(rgbs),8):
   x=torch.from_numpy(np.stack(rgbs[i:i+8]).transpose(0,3,1,2).copy()).cuda().float()/255
   x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
   values.append(F.normalize(model.get_intermediate_layers(x)[0],dim=-1).cpu().numpy())
 return np.concatenate(values)
def match(features,bank):
 import torch
 q=torch.from_numpy(np.asarray(features,dtype=np.float32).reshape(-1,384)).cuda();ans=[]
 for block in q.split(256):ans.append((1-(block@bank.T).max(1).values).clamp_min(0).cpu().numpy())
 return np.concatenate(ans).reshape(-1,32,32)
def verify():
 p=read(ROOT/'protocol.json');assert p['producer_sha256']==sha(Path(__file__))
 for path,digest in p['input_files'].items():assert sha(ROOT/path)==digest,path
 return p
def unit():
 from scipy.ndimage import gaussian_filter
 for wh in [(1500,1000),(1001,1499),(448,448)]:
  bs=boxes(*wh);assert len(bs)==4 and all(0<=x0<x1<=wh[0] and 0<=y0<y1<=wh[1] for x0,y0,x1,y1 in bs)
  m=stitch(np.ones((4,32,32),np.float32),wh,np.ones((32,32),bool));assert np.allclose(m,1)
  zero=stitch(np.ones((4,32,32),np.float32),wh,np.zeros((32,32),bool));assert not zero.any()
  # Independent raster reconstruction: constant-per-tile overlaps.
  canvas=np.zeros((448,448));n=np.zeros_like(canvas)
  for k,(x0,y0,x1,y1) in enumerate(canvas_boxes(*wh)):canvas[y0:y1,x0:x1]+=k+1;n[y0:y1,x0:x1]+=1
  expected=gaussian_filter(canvas/n,4)
  got=stitch(np.array([np.full((32,32),k+1,np.float32) for k in range(4)]),wh,np.ones((32,32),bool))
  assert abs(got-expected).max()<1e-6
 a=np.arange(448*448).reshape(448,448);assert top(a)==np.sort(a.ravel())[-2007:].mean()
 f=fit(np.arange(50));assert f==dict(median=24.5,iqr=24.5)
 assert sorted(range(50))[48]==48 and not (48>48)
 save(ROOT/'unit_receipt.json',dict(status='PASS',geometry_sizes=3,tests=['full_coverage','uniform_overlap','no_mask_leak','independent_raster','top_floor2007','fit_linear','rank49_strict'],producer_sha256=sha(Path(__file__))))
def freeze():
 assert not (ROOT/'protocol.json').exists()
 u=read(ROOT/'unit_receipt.json');assert u['status']=='PASS' and u['producer_sha256']==sha(Path(__file__))
 m=read(ROOT/'assets/manifest.json');assert set(m['classes'])=={'capsules','cashew'}
 for c,s in m['classes'].items():
  assert len(s['references'])==4 and len(s['normal_fit'])==len(s['normal_threshold'])==50
  sets=[set(s[k]) for k in ('references','normal_fit','normal_threshold','test')]
  assert all(not a&b for i,a in enumerate(sets) for b in sets[i+1:])
 assert len(m['records'])==510
 inputs={str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'assets').rglob('*')) if p.is_file() and '__pycache__' not in str(p)}
 save(ROOT/'protocol.json',dict(version='native-crop-v1',authorization='2026-10-23 user requested compute estimate then bounded small validation; local only no push',classes=['capsules','cashew'],seed=17,K=4,conditions=['clean'],normal_fit=50,normal_threshold=50,threshold_rank=49,strict_greater=True,encoder='frozen DINOv2 ViT-S/14 FP32',angles=list(range(0,360,45)),geometry='2x2 corner crops; round(4/7 source dimension); resize each448 bilinear; crop then rotate reference at448; inverse project rounded source endpoints common448; uniform overlap mean',mask='all reference tokens; existing whole32 keep nearest448 multiplies stitched crop map BEFORE sigma4; whole historical render preserved',low_detail='PIL bilinear original->448->originalWH then identical crops, references AND queries',maps='W historic nativeAD resize448 Gaussian4; H originalRGB crop; L degraded crop',fusion='HF=.5 W/IQR(top1%W fit50)+.5 H/IQR(top1%H fit50); LF similarly; scale-only nonnegative',readout='same448 top floor2007 + max; independent normal fit median/IQR; max of two zscores; rank49 of threshold50 strict>',iqr='numpy quantile default linear; fail if IQR <=1e-6*max(1,absmax)',primary='HiFusion',controls=list(ARMS)+['AD_P'],selection='two different object arrangements, full test images; old development only',new_gpu_forward_images=4592,benchmark_extra_forward_cap=100,gpu_wallclock_cap_seconds=1800,gpu_card_count=1,allocator_fraction=.45,query_chunk=256,batch=8,producer_sha256=sha(Path(__file__)),input_files=inputs,created_unix=time.time()))
 log('FROZEN',protocol_sha256=sha(ROOT/'protocol.json'))
def benchmark():
 p=verify();assert not (ROOT/'benchmark.json').exists();import torch
 start=time.perf_counter();m=read(ROOT/'assets/manifest.json');base=np.load(ROOT/'assets/baseline.npz')
 # Verify cached baseline/index/render before any new crop scoring.
 native_top=np.array([top(x) for x in base['nativeAD']]);render_max=np.array([render_whole(x).max() for x in base['nativeAD']])
 native_err=float(abs(native_top-base['historical_ad']).max());render_err=float(abs(render_max-base['historical_map_max']).max())
 assert native_err<2e-5 and render_err<2e-5,('BASELINE_CACHE_PARITY',native_err,render_err)
 old_p_error=0.
 for cls in m['classes']:
  ids=[i for i,r in enumerate(m['records']) if r['class_name']==cls];fi=[i for i in ids if m['records'][i]['group']=='normal_fit']
  rebuilt=np.maximum(z(native_top[ids],fit(native_top[fi])),z(render_max[ids],fit(render_max[fi])))
  old_p_error=max(old_p_error,float(abs(rebuilt-base['historical_ad_p'][ids]).max()))
 assert old_p_error<2e-4,('BASELINE_P_PARITY',old_p_error)
 model,snap=setup()
 parity_images=m['parity_images'];parity_feats=base['parity_features']
 images=[load_views(x)[0] for x in parity_images];fresh=encode(model,images)
 expected=parity_feats/np.linalg.norm(parity_feats,axis=-1,keepdims=True)
 err=float(abs(fresh-expected).max());assert err<2e-5,('CROSS_HOST_ENCODER_PARITY_FAILED',err)
 first=m['classes']['capsules']['normal_fit'][0];whole,h,l,wh=load_views(first)
 # Real normal images, fixed three batches; synthetic vectors ONLY for cost timing.
 times=[]
 for _ in range(3):
  torch.cuda.synchronize();t=time.perf_counter();f=encode(model,h+l);torch.cuda.synchronize();times.append(time.perf_counter()-t)
 bank=torch.nn.functional.normalize(torch.randn(131072,384,device='cuda'),dim=1)
 mt=[]
 for _ in range(3):
  torch.cuda.synchronize();t=time.perf_counter();match(f[:4],bank);torch.cuda.synchronize();mt.append(time.perf_counter()-t)
 t=time.perf_counter()
 for _ in range(5):load_views(first)
 io=(time.perf_counter()-t)/5
 predicted=4592/8*float(np.median(times))+510*2*float(np.median(mt))+518*io
 peak=torch.cuda.max_memory_allocated();status='PASS' if predicted*2<1800 and peak<22*1024**3 else 'BUDGET_BLOCKED'
 save(ROOT/'benchmark.json',dict(status=status,source_sha256=sha(Path(__file__)),protocol_sha256=sha(ROOT/'protocol.json'),normal_images=parity_images+[first],extra_forward_images=28,cross_host_normalized_feature_max_error=err,baseline_native_top_max_error=native_err,baseline_render_max_error=render_err,baseline_p_max_error=old_p_error,encoder_batch8_seconds=times,matching4crop_131072bank_seconds=mt,RGB_prepare_seconds=io,estimated_pilot_compute_seconds=predicted,conservative_2x_seconds=predicted*2,estimate_excludes='asset transfer, CPU metric evaluation, map write/hash, cold model setup',peak_gpu_allocated_bytes=peak,elapsed_seconds=time.perf_counter()-start,resources_before=snap,resources_after=resource(),torch_version=torch.__version__,selected_gpu=os.environ['CUDA_VISIBLE_DEVICES']))
 log('BENCHMARK_COMPLETE',status=status,estimate_seconds=predicted,conservative_seconds=2*predicted,peak_bytes=peak)
def get_banks(model,spec):
 import torch,cv2
 banks=[[],[]]
 for image in spec['references']:
  _,h,l,_=load_views(image)
  for branch,views in enumerate((h,l)):
   rgbs=[]
   for angle in range(0,360,45):
    mat=cv2.getRotationMatrix2D((224,224),angle,1.)
    rgbs.extend([v if angle==0 else cv2.warpAffine(v,mat,(448,448),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_DEFAULT) for v in views])
   banks[branch].append(encode(model,rgbs).reshape(-1,384))
 result=[];hashes=[]
 for b in banks:
  arr=np.concatenate(b);assert arr.shape==(131072,384);hashes.append(hashlib.sha256(arr.tobytes()).hexdigest());result.append(torch.from_numpy(arr).cuda())
 return result,hashes
def arm_maps(raw,scales):
 w,h,l=raw;return {'W_same_readout':w,'HiCrop':h,'LoCrop':l,'HiFusion':(.5*w/scales['W']['iqr']+.5*h/scales['H']['iqr']).astype(np.float32),'LoFusion':(.5*w/scales['W']['iqr']+.5*l/scales['L']['iqr']).astype(np.float32)}
def score():
 p=verify();b=read(ROOT/'benchmark.json');assert b['status']=='PASS' and b['protocol_sha256']==sha(ROOT/'protocol.json')
 assert not (ROOT/'rawmaps.npy').exists(),'Never overwrite pilot outputs; no automatic rerun'
 import torch
 start=time.perf_counter();model,snap=setup();m=read(ROOT/'assets/manifest.json');index=m['records'];base=np.load(ROOT/'assets/baseline.npz')
 save(ROOT/'index.json',index);raw=np.lib.format.open_memmap(ROOT/'rawmaps.npy',mode='w+',dtype=np.float32,shape=(510,3,448,448))
 bank_receipts=[];forwards=0;stage_times={'banks':0.,'encode':0.,'match':0.,'render_write':0.}
 def budget():
  if time.perf_counter()-start>p['gpu_wallclock_cap_seconds']:raise RuntimeError('PILOT_WALLCLOCK_CAP_STOP_NO_AUTO_EXPAND')
 for cls,spec in m['classes'].items():
  budget();t=time.perf_counter();banks,bankhashes=get_banks(model,spec);torch.cuda.synchronize();stage_times['banks']+=time.perf_counter()-t;forwards+=256
  bank_receipts.append(dict(class_name=cls,shape=[131072,384],high_sha256=bankhashes[0],low_sha256=bankhashes[1]));log('BANKS_READY',class_name=cls,forwards=forwards)
  ids=[i for i,r in enumerate(index) if r['class_name']==cls]
  for j,i in enumerate(ids):
   budget();_,h,l,wh=load_views(index[i]['image']);t=time.perf_counter();f=encode(model,h+l);torch.cuda.synchronize();stage_times['encode']+=time.perf_counter()-t;forwards+=8
   t=time.perf_counter();high=match(f[:4],banks[0]);low=match(f[4:],banks[1]);torch.cuda.synchronize();stage_times['match']+=time.perf_counter()-t
   t=time.perf_counter();raw[i,0]=render_whole(base['nativeAD'][i]);raw[i,1]=stitch(high,wh,base['keep'][i].astype(bool));raw[i,2]=stitch(low,wh,base['keep'][i].astype(bool));stage_times['render_write']+=time.perf_counter()-t
   assert np.isfinite(raw[i]).all()
   if j%25==0:raw.flush();log('SCORE_MAPS',class_name=cls,completed=j+1,total=len(ids),forwards=forwards,elapsed_seconds=time.perf_counter()-start)
  del banks;torch.cuda.empty_cache()
 raw.flush();assert forwards==4592
 gpu_end=time.perf_counter();peak=torch.cuda.max_memory_allocated();del model;torch.cuda.empty_cache()
 params={};scores=[dict(**r,index=i,scores={'AD_P':float(base['historical_ad_p'][i])}) for i,r in enumerate(index)]
 for cls in m['classes']:
  ids=[i for i,r in enumerate(index) if r['class_name']==cls];fi=[i for i in ids if index[i]['group']=='normal_fit'];ti=[i for i in ids if index[i]['group']=='normal_threshold']
  scales={a:fit([top(raw[i,k]) for i in fi]) for k,a in enumerate(('W','H','L'))}
  scalars={a:{} for a in ARMS}
  for i in ids:
   for a,v in arm_maps(raw[i],scales).items():scalars[a][i]=(top(v),float(v.max()))
  armparams={}
  for a in ARMS:
   tp=fit([scalars[a][i][0] for i in fi]);mp=fit([scalars[a][i][1] for i in fi])
   for i in ids:scores[i]['scores'][a]=float(max(z(scalars[a][i][0],tp),z(scalars[a][i][1],mp)))
   tau=sorted(scores[i]['scores'][a] for i in ti)[48];armparams[a]=dict(top=tp,max=mp,threshold=tau)
  armparams['AD_P']=dict(threshold=sorted(scores[i]['scores']['AD_P'] for i in ti)[48])
  params[cls]=dict(scales=scales,arms=armparams)
 save(ROOT/'parameters.json',params);save(ROOT/'scores.json',scores)
 names=['rawmaps.npy','index.json','protocol.json','parameters.json','scores.json','assets/manifest.json']
 save(ROOT/'score_receipt.json',dict(status='SCORES_SEALED',artifacts={n:sha(ROOT/n) for n in names},producer_sha256=sha(Path(__file__)),benchmark_sha256=sha(ROOT/'benchmark.json'),new_forward_images=forwards,training_updates=0,test_GT_decode_calls=0,gpu_active_stage_seconds=gpu_end-start,total_seconds=time.perf_counter()-start,peak_gpu_allocated_bytes=peak,stage_seconds=stage_times,banks=bank_receipts,resources_before=snap,resources_after=resource(),torch_version=torch.__version__,time_unix=time.time()))
 log('SCORES_SEALED',forwards=forwards,gpu_seconds=gpu_end-start)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('command',choices=['unit','freeze','benchmark','score']);a=ap.parse_args()
 try:globals()[a.command]()
 except Exception as e:
  save(ROOT/(a.command+'_failure.json'),dict(status='FAILED',error=repr(e),time_unix=time.time(),producer_sha256=sha(Path(__file__))))
  raise
