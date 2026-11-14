#!/usr/bin/env python3
"""Recompute only normal calibration views; no test scores, labels, or masks."""
import os
os.environ.update(XFORMERS_DISABLED='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
import hashlib,json,sys,time,pathlib
import cv2,numpy as np,torch
from PIL import Image
from torch.nn import functional as F
import pilot_core as core
import geometry
ROOT=pathlib.Path(__file__).resolve().parent
core.ROOT=ROOT

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def write(p,obj):
 p=pathlib.Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');os.replace(tmp,p)
def load(p):return json.loads(pathlib.Path(p).read_text())
def views(path,mode):
 with Image.open(path) as im: a=np.asarray(im.convert('RGB'))
 h,w=a.shape[:2]
 if mode=='plus':a=geometry.stress_rgb(a,'shift_12_m8')
 elif mode=='minus':
  dx,dy=geometry.shift_offsets(w,h);mat=np.asarray([[1,0,-dx],[0,1,-dy]],np.float32);a=cv2.warpAffine(a,mat,(w,h),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_REFLECT_101)
 elif mode!='clean':raise ValueError(mode)
 im=Image.fromarray(a);whole=np.asarray(im.resize((448,448),Image.Resampling.BILINEAR));hi=[np.asarray(im.crop(b).resize((448,448),Image.Resampling.BILINEAR)) for b in geometry.boxes(w,h)]
 return whole,hi,(w,h)
def init():
 torch.set_num_threads(4);cv2.setNumThreads(1);torch.manual_seed(20261023);np.random.seed(0)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True)
 torch.cuda.set_per_process_memory_fraction(.18)
 sys.path.insert(0,str(ROOT/'assets/third_party/dinov2'))
 from dinov2.hub.backbones import dinov2_vits14
 m=dinov2_vits14(pretrained=False);m.load_state_dict(torch.load(ROOT/'assets/weights/dinov2_vits14_pretrain.pth',map_location='cpu',weights_only=True),strict=True);return m.eval().requires_grad_(False).cuda()
def banks(model,spec):
 refs=sorted(set(i for group in spec['references'].values() for i in group)); cache={}
 for image in refs:
  whole,hi,_=views(ROOT/'assets/rgb'/image,'clean');ww=[];hh=[]
  for a in range(0,360,45):
   mat=cv2.getRotationMatrix2D((224,224),a,1.)
   def rot(v):return v if a==0 else cv2.warpAffine(v,mat,(448,448),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_DEFAULT)
   ww.append(rot(whole));hh.extend(rot(v) for v in hi)
  cache[image]=[core.encode(model,ww).reshape(-1,384),core.encode(model,hh).reshape(-1,384)]
 result={}
 for seed,ids in spec['references'].items():
  arrays=[np.concatenate([cache[i][j] for i in ids]) for j in (0,1)];assert [len(a) for a in arrays]==[32768,131072]
  result[seed]=[torch.from_numpy(a).cuda() for a in arrays]
 return result,len(refs)
def score(model,image,mode,bs,spec):
 whole,high,wh=views(ROOT/'assets/rgb'/image,mode)
 with torch.inference_mode():
  x=torch.from_numpy(whole.transpose(2,0,1).copy()).unsqueeze(0).cuda().float()/255;x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
  raw=model.get_intermediate_layers(x)[0];w=F.normalize(raw,dim=-1).cpu().numpy()[0];features=raw.cpu().numpy()[0]
 high=core.encode(model,high);keep=geometry.foreground_mask(features,ROOT/'assets/third_party/AnomalyDINO/src/backbones.py')
 out={}
 for seed,(wb,hb) in bs.items():
  native=np.where(keep,core.match(w,wb)[0],0).astype(np.float32);W=core.render_whole(native);H=core.stitch(core.match(high,hb),wh,keep)
  p=spec['groups'][seed]['parameters'];scales=p['scales'];m=(.5*W/scales['W']['iqr']+.5*H/scales['H']['iqr']).astype(np.float32);pr=p['arms']['HiFusion']
  val=float(max(core.z(core.top(m),pr['top']),core.z(float(m.max()),pr['max'])))
  if not np.isfinite(val):raise ValueError('nonfinite score')
  out[seed]=val
 return out

def main():
 start=time.monotonic();protocol=load(ROOT/'protocol.json');data=load(ROOT/'normal_input.json')
 if (ROOT/'calibration_seal.json').exists():raise RuntimeError('output sealed')
 assert sha(ROOT/'normal_input.json')==protocol['normal_input_sha256'] and sha(ROOT/'produce.py')==protocol['producer_sha256']
 for name,h in protocol['pinned_source_hashes'].items():
  if sha(ROOT/name)!=h:raise RuntimeError('source mismatch '+name)
 for cls,spec in data.items():
  for image,h in spec['image_sha256'].items():
   if sha(ROOT/'assets/rgb'/image)!=h:raise RuntimeError('image mismatch '+image)
 print('INPUTS_VERIFIED',flush=True);model=init();all_thresholds={};parities=[];forward_count=0
 for cls in protocol['classes']:
  if time.monotonic()-start>7200:raise RuntimeError('WALL_CAP')
  spec=data[cls];bs,nrefs=banks(model,spec);forward_count+=nrefs*40
  image=spec['normal_threshold'][0];observed=score(model,image,'clean',bs,spec);forward_count+=5
  for seed,v in observed.items():
   expected=spec['groups'][seed]['clean_scores'][image];err=abs(v-expected);parities.append({'class':cls,'seed':seed,'image':image,'error':err})
   if err>0.0002:raise RuntimeError(f'CLEAN_PARITY {cls} {seed} {err}')
  values={str(seed):[] for seed in protocol['seeds']}
  for n,image in enumerate(spec['normal_threshold']):
   if time.monotonic()-start>7200:raise RuntimeError('WALL_CAP')
   if torch.cuda.max_memory_allocated()>6*1024**3:raise RuntimeError('GPU_MEMORY_CAP')
   plus=score(model,image,'plus',bs,spec);minus=score(model,image,'minus',bs,spec);forward_count+=10
   for seed in values:values[seed].append({'image':image,'clean':spec['groups'][seed]['clean_scores'][image],'plus':plus[seed],'minus':minus[seed]})
   if n%10==0:print(f'{cls} {n+1}/50 elapsed={time.monotonic()-start:.1f}',flush=True)
  results={}
  for seed,rows in values.items():
   old=float(spec['groups'][seed]['parameters']['arms']['HiFusion']['threshold']);new=float(np.sort([max(r['clean'],r['plus'],r['minus']) for r in rows])[48]);assert new>=old-1e-12
   results[seed]={'old_threshold':old,'new_threshold':new,'rows':rows}
  write(ROOT/f'{cls}_calibration.json',results);all_thresholds[cls]={k:{'old':v['old_threshold'],'new':v['new_threshold']} for k,v in results.items()}
  del bs;torch.cuda.empty_cache();print('CLASS_DONE',cls,flush=True)
 files={f'{cls}_calibration.json':sha(ROOT/f'{cls}_calibration.json') for cls in protocol['classes']}
 write(ROOT/'calibration_seal.json',{'status':'SEALED','thresholds':all_thresholds,'calibration_file_hashes':files,'parities':parities,'normal_input_sha256':sha(ROOT/'normal_input.json'),'protocol_sha256':sha(ROOT/'protocol.json'),'producer_sha256':sha(ROOT/'produce.py'),'elapsed_seconds':time.monotonic()-start,'forward_images':forward_count,'gpu_peak_bytes':torch.cuda.max_memory_allocated(),'training_updates':0,'test_scores_read':False,'gt_read':False})
 print('SEALED',flush=True)
if __name__=='__main__':main()
