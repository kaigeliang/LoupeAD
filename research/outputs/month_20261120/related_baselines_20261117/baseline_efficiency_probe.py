"""Normal-only batch-1 end-to-end efficiency probe for completed baselines.

Runs one method per process on the same server; 12 classes, seed 0, all K,
2 warmups then 20 fixed calibration images per class/K. Timings are shared-GPU
observations, not isolated benchmarks; no test images or labels are read.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault('XFORMERS_DISABLED','1')
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
import cv2
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter
from torchvision.transforms import Resize,InterpolationMode

home=Path.home();parent=home/'projects/related_baselines_setup_20261117';root=parent/'course_runtime'
base=home/'projects/aiaa3201';rgb=home/'runs/visa12_shot_comparison_20261116/source/assets/rgb'
mf=root/'course_manifest.json';expected='b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
assert sha(mf)==expected
m=json.loads(mf.read_text())
ap=argparse.ArgumentParser();ap.add_argument('method',choices=['template','ad','winclip']);ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
out=root/f'baseline_efficiency_{args.method}{"_smoke" if args.smoke else ""}.json'
if out.exists():raise RuntimeError(f'Refusing overwrite {out}')
torch.set_num_threads(4);cv2.setNumThreads(2)
if args.method!='template':
 assert torch.cuda.is_available();torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
def snapshot():
 r=subprocess.run(['nvidia-smi','--query-gpu=index,name,memory.used,memory.total,utilization.gpu','--format=csv,noheader'],capture_output=True,text=True)
 return r.stdout.strip()
before=snapshot();records=[]
resize=Resize(448,interpolation=InterpolationMode.BICUBIC,antialias=True)
def tpl_image(im):
 with Image.open(rgb/im) as x:a=np.asarray(resize(x.convert('RGB'))).copy()
 h,w=a.shape[:2];return a[:h-h%14,:w-w%14]
def top1(a):
 a=a.reshape(-1);n=max(1,a.size//100);return float(np.partition(a,a.size-n)[-n:].mean())
if args.method=='ad':
 import faiss
 faiss.omp_set_num_threads(4)
 sys.path[:0]=[str(base/'scripts/p1'),str(base/'third_party/AnomalyDINO'),str(base/'third_party/dinov2')]
 from run_diagnostic import load_frozen_model
 from src.utils import augment_image,dists2map
 from src.post_eval import mean_top1p
 assert sha(base/'weights/dinov2_vits14_pretrain.pth')=='b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9'
 model=load_frozen_model('cuda:0',{'smaller_edge':448})
elif args.method=='winclip':
 import open_clip.pretrained
 weights=parent/'weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt'
 assert sha(weights)=='8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba'
 open_clip.pretrained.download_pretrained_from_url=lambda url,cache_dir=None:str(weights)
 from anomalib.models.image.winclip.torch_model import WinClipModel,class_scores,visual_association_score
 model=WinClipModel().eval().cuda();transform=model._transform;original=model.encode_image
 def encode_clean(*a,**kw):
  hooks=model.clip.visual.patch_dropout._forward_hooks;old=set(hooks)
  try:return original(*a,**kw)
  finally:
   for key in set(hooks)-old:del hooks[key]
 model.encode_image=encode_clean
 def matrix(mask):
  n=model.grid_size[0]*model.grid_size[1]
  return (mask[:,:,None]==torch.arange(n,device=mask.device)[None,None,:]).any(dim=0).float()
 matrices=[matrix(x) for x in model.masks]
 def harmonic(s,a):
  zero=s==0;inv=torch.where(zero,torch.zeros_like(s),s.reciprocal());v=a.sum(0).unsqueeze(0)/(inv@a)
  v=torch.where((zero.to(a.dtype)@a)>0,torch.zeros_like(v),v)
  return v.reshape(s.shape[0],*model.grid_size).nan_to_num(posinf=0.)
 def win_read(im):
  with Image.open(rgb/im) as x:return transform(x.convert('RGB'))
 def win_score(im):
  q=win_read(im).unsqueeze(0).cuda();image,window,patch=model.encode_image(q)
  z=class_scores(image,model.text_embeddings,model.temperature,target_class=1)
  parts=[z.view(-1,1,1).repeat(1,*model.grid_size)]
  for e,a in zip(window,matrices,strict=True):parts.append(harmonic(class_scores(e,model.text_embeddings,model.temperature,target_class=1),a))
  zero=len(parts)/(1/torch.stack(parts)).sum(0)
  a=[visual_association_score(patch,model.patch_embeddings).reshape((-1,*model.grid_size))]
  for e,r,mat in zip(window,model.visual_embeddings,matrices,strict=True):a.append(harmonic(visual_association_score(e,r),mat))
  few=torch.stack(a).mean(0);score=(z+few.amax(dim=(-2,-1)))/2
  heat=torch.nn.functional.interpolate(((zero+few)/2).unsqueeze(1),size=(240,240),mode='bilinear').squeeze(1)
  return float(score.item()),heat[0].cpu().numpy()
start=time.monotonic()
with torch.inference_mode():
 for cls,v in m['classes'].items():
  if args.smoke and cls!='candle':continue
  if args.method=='template':
   refnames=v['seeds']['0']['8']['references'];refs={r:tpl_image(r) for r in refnames}
   desc={r:cv2.resize(a,(56,56),interpolation=cv2.INTER_AREA).astype(np.float32)/255 for r,a in refs.items()}
   saved=np.load(root/'template_course_common'/cls/'scores.npy',allow_pickle=False)
  elif args.method=='ad':
   refnames=v['seeds']['0']['8']['references'];ref_features={}
   for r in refnames:
    bgr=cv2.imread(str(rgb/r),cv2.IMREAD_COLOR);assert bgr is not None
    im=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);fs=[]
    for aug in augment_image(im):
     tensor,_=model.prepare_image(aug);x=model.extract_features(tensor).astype(np.float32);faiss.normalize_L2(x);fs.append(x)
    ref_features[r]=np.concatenate(fs)
   idxkey=hashlib.sha256(v['seeds']['0']['1']['calibration'][0].encode()).hexdigest()[:20]+'.npz'
   with np.load(root/'anomalydino_native'/cls/idxkey,allow_pickle=False) as z:saved=z['scores'][0].copy()
  for k in ([4] if args.smoke else m['shots']):
   ki=m['shots'].index(k);cell=v['seeds']['0'][str(k)];cal=cell['calibration'];assert len(cal)==20;ids=cal[:2] if args.smoke else cal
   if args.method=='template':
    def predict(im):
     q=tpl_image(im);qd=cv2.resize(q,(56,56),interpolation=cv2.INTER_AREA).astype(np.float32)/255
     ref=min(cell['references'],key=lambda r:float(np.mean((qd-desc[r])**2)))
     rr=refs[ref]
     if rr.shape!=q.shape:rr=cv2.resize(rr,(q.shape[1],q.shape[0]),interpolation=cv2.INTER_LINEAR)
     a=np.mean(np.abs(q.astype(np.float32)-rr.astype(np.float32)),axis=2)/255
     a=gaussian_filter(cv2.resize(a,(448,448),interpolation=cv2.INTER_LINEAR),4).astype(np.float32)
     return top1(a),a
    expected_score=float(saved[0,ki])
   elif args.method=='ad':
    index=faiss.IndexFlatL2(384);index.add(np.concatenate([ref_features[r] for r in cell['references']]))
    def predict(im):
     bgr=cv2.imread(str(rgb/im),cv2.IMREAD_COLOR);assert bgr is not None
     a=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);tensor,grid=model.prepare_image(a);f=model.extract_features(tensor).astype(np.float32)
     np.random.seed(0);keep=model.compute_background_mask(f,grid,threshold=10,masking_type=True);faiss.normalize_L2(f)
     d=index.search(f,1)[0].reshape(grid)/2.;d=np.where(keep.reshape(grid),d,0).astype(np.float32)
     score=float(mean_top1p(d.flatten()));amap=cv2.resize(dists2map(d,a.shape),(448,448),interpolation=cv2.INTER_LINEAR)
     return score,amap
    expected_score=float(saved[ki])
   else:
    model.setup(cls.replace('_',' '),torch.stack([win_read(r) for r in cell['references']]).cuda())
    predict=win_score
    with np.load(root/'winclip_openclip_fast_course'/f'{cls}_s0_k{k}.npz',allow_pickle=False) as z:
     assert z['ids'].tolist()[:20]==cal;expected_score=float(z['scores'][0])
   for im in ids[:2]:predict(im)
   score,_=predict(ids[0]);first_error=abs(score-expected_score);assert first_error<2e-5,('SCORE_PARITY',cls,k,score,expected_score)
   if args.method!='template':torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
   times=[]
   for im in ids:
    if args.method!='template':torch.cuda.synchronize()
    t=time.perf_counter();score,amap=predict(im)
    if args.method!='template':torch.cuda.synchronize()
    times.append(time.perf_counter()-t)
    assert np.isfinite(score) and np.isfinite(amap).all()
   records.append({'class':cls,'seed':0,'k':k,'n':len(times),'seconds':times,'mean_s':float(np.mean(times)),
     'peak_gpu_allocated_bytes':int(torch.cuda.max_memory_allocated()) if args.method!='template' else 0,
     'peak_gpu_reserved_bytes':int(torch.cuda.max_memory_reserved()) if args.method!='template' else 0,
     'score_parity_first_abs':first_error})
   print('EFFICIENCY_CELL',args.method,cls,k,round(float(np.mean(times)),4),flush=True)
summary={}
for k in ([4] if args.smoke else m['shots']):
 xs=[r for r in records if r['k']==k];assert len(xs)==(1 if args.smoke else 12)
 summary[str(k)]={'mean_s_per_image':float(np.mean([r['mean_s'] for r in xs])),
  'max_peak_gpu_allocated_bytes':max(r['peak_gpu_allocated_bytes'] for r in xs),
  'max_peak_gpu_reserved_bytes':max(r['peak_gpu_reserved_bytes'] for r in xs)}
result={'status':'COMPLETE_SHARED_GPU_DESCRIPTIVE','manifest_sha256':expected,'method':args.method,'scope':'candle K4 seed0, 2 normal calibration images, smoke' if args.smoke else 'VisA12, K1/2/4/8 seed0, fixed 20 normal calibration images per class/K, batch1, 2 warmups',
 'hardware':'kliang-server GPU0 NVIDIA RTX A6000','conditions':'shared machine; 4 torch/FAISS CPU threads, 2 OpenCV threads; model and reference bank built beforehand; fresh image decode and preprocessing plus all query encoding, matching and output map included; AD includes projection to 448, WinCLIP returns native 240 map; template is CPU-only; synchronization around GPU timing; no test images or labels',
 'gpu_peak':'per-process torch max allocated/reserved, reset after bank setup; includes resident model/bank, excludes other processes and CUDA driver context',
 'nvidia_smi_before':before,'nvidia_smi_after':snapshot(),'elapsed_s':time.monotonic()-start,'summary':summary,'cells':records}
out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print('EFFICIENCY_COMPLETE',args.method,flush=True)
