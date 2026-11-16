"""Normal-only structural context routing, fixed before test-label evaluation."""
import os
os.environ.update(XFORMERS_DISABLED='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
from pathlib import Path
import sys,json,time,hashlib
import numpy as np
import cv2,torch
from PIL import Image
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parent;SOURCE=ROOT/'source'
sys.path.insert(0,str(SOURCE));import pilot_core as core;import geometry
assert Path(core.__file__).resolve()==(SOURCE/'pilot_core.py').resolve()
assert Path(geometry.__file__).resolve()==(SOURCE/'geometry.py').resolve()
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
