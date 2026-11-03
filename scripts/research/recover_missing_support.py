"""Bounded exact-hash restoration into a NEW isolated cache. No old-file writes.

Usage: python recover_missing_support.py SOURCE OLD_PROJECT MODEL_PROJECT OUT
SOURCE contains the three missing_support*protocol/preflight JSON files.
"""
import os
os.environ['XFORMERS_DISABLED']='1';os.environ['OMP_NUM_THREADS']='4'
import hashlib,json,sys,time,traceback,shutil
from pathlib import Path

source,old,modelroot,out=map(Path,sys.argv[1:]);start=time.monotonic();count=0
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_text())
def save(f,x):f.write_text(json.dumps(x,indent=2)+'\n')
def key(s):return hashlib.sha256(s.encode()).hexdigest()[:20]
def main():
 global count
 p=read(source/'missing_support_recovery_protocol.json');pre=read(source/'missing_support_recovery_preflight.json')
 assert sha(source/'missing_support_recovery_preflight.json')==p['preflight_sha256']
 assert sha(source/'missing_support_protocol.json')==p['diagnostic_protocol_sha256']
 assert not out.exists();out.mkdir(parents=True)
 for repo in ['dinov2','AnomalyDINO']:
  for path,h in p['source_pins'][repo]['files'].items():
   if path.endswith('.py'):assert sha(modelroot/'third_party'/repo/path)==h,(repo,path)
 assert sha(modelroot/'weights/dinov2_vits14_pretrain.pth')==p['weight_sha256']
 for x in pre['raw']:assert sha(old/'data/visa12/raw'/x['image'])==x['sha256']
 run=out/'runs/course_p1p2_visa12_v1';run.mkdir(parents=True);oldrun=old/'runs/course_p1p2_visa12_v1'
 (out/'data').symlink_to(old/'data',target_is_directory=True)
 (out/'third_party').symlink_to(modelroot/'third_party',target_is_directory=True)
 (run/'metrics').symlink_to(oldrun/'metrics',target_is_directory=True)
 import numpy as np,torch
 from PIL import Image
 from torchvision.transforms import functional as TF
 torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
 assert torch.cuda.is_available();torch.cuda.set_per_process_memory_fraction(p['budget']['gpu_peak_bytes']/torch.cuda.get_device_properties(0).total_memory)
 sys.path[:0]=[str(modelroot/'third_party/dinov2'),str(modelroot/'third_party/AnomalyDINO')]
 from dinov2.hub.backbones import dinov2_vits14
 from src.backbones import DINOv2Wrapper
 from src.utils import rotate_image,dists2map
 class Local(DINOv2Wrapper):
  def load_model(self):
   model=dinov2_vits14(pretrained=False);model.load_state_dict(torch.load(modelroot/'weights/dinov2_vits14_pretrain.pth',map_location='cpu',weights_only=True),strict=True)
   return model.eval().requires_grad_(False).to(self.device)
 wrapper=Local('dinov2_vits14','cuda:0',smaller_edge_size=448)
 def check():
  assert time.monotonic()-start<p['budget']['wall_seconds']
  assert torch.cuda.max_memory_allocated()<p['budget']['gpu_peak_bytes']
 folder=run/'features/common448';folder.mkdir(parents=True)
 feature_hashes={}
 for x in pre['feature_views']:
  check();assert count<p['budget']['encoder_forwards']
  name=key(x['image']+'|'+str(x['angle']));meta=oldrun/'features/common448'/(name+'.json')
  assert sha(meta)==x['metadata_sha256']
  im=np.asarray(Image.open(old/'data/visa12/raw'/x['image']).convert('RGB').resize((448,448),Image.Resampling.BILINEAR)).copy()
  if x['angle']:im=rotate_image(im,x['angle'])
  tensor=TF.normalize(TF.to_tensor(im),(.485,.456,.406),(.229,.224,.225))
  f=wrapper.extract_features(tensor).astype(np.float32);count+=1
  path=folder/(name+'.npz');np.savez(path,features=f,grid=np.asarray((32,32)))
  h=sha(path)
  assert h==x['expected_array_sha256'],('feature hash parity',x['image'],x['angle'],h,x['expected_array_sha256'])
  shutil.copyfile(meta,folder/(name+'.json'));feature_hashes[name]=h
  if count%40==0:print('features exact',count,flush=True)
 del wrapper.model;torch.cuda.empty_cache()
 def feature(image,angle=0):
  with np.load(folder/(key(image+'|'+str(angle))+'.npz')) as z:return z['features'].copy()
 def norm(f):return torch.nn.functional.normalize(torch.from_numpy(f).cuda(),dim=1)
 banks={};category=None;maps=[]
 for item in pre['exports']:
  check();meta=Path(item['path']);assert sha(meta)==item['sha256'];info=read(meta);image=info['image'];c=info['class_name']
  if c!=category:banks={};category=c
  f=feature(image);q=norm(f);np.random.seed(0)
  keep=wrapper.compute_background_mask(f,(32,32),threshold=10,masking_type=True).reshape(32,32)
  distances=[]
  for ref in info['extra']['reference_ids']:
   if ref not in banks:banks[ref]=norm(np.concatenate([feature(ref,a) for a in [0,45,90,135,180,225,270,315]]))
   with torch.inference_mode():d=torch.cat([(1-(chunk@banks[ref].T).max(1).values).clamp_min(0) for chunk in q.split(512)]).cpu().numpy()
   distances.append(d)
  d=np.where(keep,np.stack(distances).min(0).reshape(32,32),0).astype(np.float64)
  score=float(np.partition(d.ravel(),1014)[-10:].mean());assert abs(score-info['score'])<2e-5
  target=run/meta.relative_to(oldrun);target.parent.mkdir(parents=True,exist_ok=True)
  np.savez(target.with_suffix('.npz'),map=dists2map(d,(448,448,3)).astype(np.float32),native=d.astype(np.float32))
  h=sha(target.with_suffix('.npz'));assert h==info['map_sha256'],('map hash parity',image,info['configuration'],h,info['map_sha256'])
  shutil.copyfile(meta,target);maps.append(dict(image=image,configuration=info['configuration'],sha256=h))
  print('map exact',len(maps),flush=True)
 total=sum(f.stat().st_size for f in (run/'features').rglob('*') if f.is_file())+sum(f.stat().st_size for f in (run/'predictions').rglob('*') if f.is_file())
 assert count==593 and len(maps)==51 and total<p['budget']['output_bytes'];check()
 save(out/'receipt.json',dict(status='EXACT_HISTORICAL_ARRAYS_RESTORED',encoder_forwards=count,features=feature_hashes,maps=maps,seconds=time.monotonic()-start,gpu_peak_allocated=torch.cuda.max_memory_allocated(),output_bytes=total,condition='shared',protocol_sha256=sha(source/'missing_support_recovery_protocol.json'),script_sha256=sha(Path(__file__))))
 print('EXACT_HISTORICAL_ARRAYS_RESTORED',count,len(maps),flush=True)
try:main()
except Exception as e:
 if out.exists():save(out/'failure.json',dict(error=repr(e),encoder_forwards=count,seconds=time.monotonic()-start,traceback=traceback.format_exc()))
 raise
