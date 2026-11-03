"""Frozen normal-only synthetic phase diagnostic; no evaluation labels/masks."""
import argparse, hashlib, json, os, time
from pathlib import Path
from common import ROOT, OUT, CONFIG, sha256, save_json
from run_rotref_minimal import load_frozen_model, nearest_gpu, verify_transferred_pins

D=ROOT/'research/outputs/phase_equal_window_v1'
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--execute-gpu',action='store_true');a=p.parse_args()
 protocol=json.loads((D/'protocol.json').read_text()); selection=json.loads((OUT/'selection_manifest.json').read_text()); fit=json.loads((ROOT/'research/outputs/scan_readout_screen_v1/normal_fit_manifest.json').read_text()); files=json.loads((OUT/'prepared_files.json').read_text());config=json.loads(CONFIG.read_text())
 for key,path in [('runner_sha256',Path(__file__)),('selection_sha256',OUT/'selection_manifest.json'),('normal_fit_sha256',ROOT/'research/outputs/scan_readout_screen_v1/normal_fit_manifest.json'),('prepared_files_sha256',OUT/'prepared_files.json')]:
  if sha256(path)!=protocol[key]:raise ValueError('PIN_MISMATCH:'+key)
 verify_transferred_pins();checks={x['source_path']:x['sha256'] for x in files['files']}
 chosen={c:sorted(fit['classes'][c],key=lambda x:hashlib.sha256(('phase-v1|'+x['image']).encode()).digest())[:8] for c in protocol['classes']}
 refs={c:sorted({r for s in protocol['seeds'] for r in selection['classes'][c]['references'][str(s)]['4']}) for c in protocol['classes']}
 for c in protocol['classes']:
  for item in chosen[c]:
   if sha256(ROOT/'data/visa_p1/raw'/item['image'])!=item['sha256']:raise ValueError('NORMAL_HASH_MISMATCH')
  for im in refs[c]:
   if sha256(ROOT/'data/visa_p1/raw'/im)!=checks[im]:raise ValueError('REF_HASH_MISMATCH')
 if sum(map(len,refs.values()))!=47:raise ValueError('REFERENCE_COUNT')
 if not a.execute_gpu:print('PREFLIGHT_OK normal=32 refs=47');return
 out=a.output.resolve()
 if ROOT/'runs' not in out.parents or out.exists():raise ValueError('NEW_OUTPUT_REQUIRED')
 out.mkdir(parents=True)
 import cv2, numpy as np, torch
 from trace_core import normalize_features, nearest
 if not torch.cuda.is_available():raise ValueError('CUDA_UNAVAILABLE')
 os.environ['XFORMERS_DISABLED']='1';torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_num_threads(2)
 start=time.monotonic();model=load_frozen_model('cuda:0',config)
 from src.utils import rotate_image
 import torch.nn.functional as F
 count=0;rows=[];parity=[];locations=[];perturbation_checks=[]
 def features(t):
  nonlocal count
  if count>=568 or time.monotonic()-start>900:raise RuntimeError('FROZEN_BUDGET')
  v=model.extract_features(t);count+=1;return v
 def read(im):
  v=cv2.imread(str(ROOT/'data/visa_p1/raw'/im))
  if v is None:raise ValueError('IMAGE_DECODE')
  return cv2.cvtColor(v,cv2.COLOR_BGR2RGB)
 mean=torch.tensor([.485,.456,.406])[:,None,None];std=torch.tensor([.229,.224,.225])[:,None,None]
 for cls in protocol['classes']:
  spec=selection['classes'][cls];cache={}
  for im in refs[cls]:
   rgb=read(im)
   for angle in range(0,360,45):
    t,grid=model.prepare_image(rotate_image(rgb,angle) if angle else rgb);cache[im,angle]=features(t)
  banks={}
  for seed in protocol['seeds']:
   bank=normalize_features(np.concatenate([cache[im,ang] for im in spec['references'][str(seed)]['4'] for ang in range(0,360,45)]));gpu=torch.from_numpy(bank).to('cuda:0');banks[seed]=(bank,gpu,torch.sum(gpu*gpu,dim=1))
  for item in chosen[cls]:
   im=item['image']; t,grid=model.prepare_image(read(im));h,w=t.shape[-2:];gh,gw=grid
   if (h,w)!=(gh*14,gw*14):raise ValueError('GRID_GEOMETRY')
   clean0=features(t);np.random.seed(config['pca_random_state']);keep=model.compute_background_mask(clean0,grid,threshold=10,masking_type=True).reshape(gh,gw).astype(bool)
   candidates=[(y,x) for y in range(28,h-28,14) for x in range(28,w-28,14) if keep[y//14-1:y//14+1,x//14-1:x//14+1].all()]
   if not candidates:raise ValueError('NO_ELIGIBLE_INTERSECTION:'+im)
   y,x=min(candidates,key=lambda z:hashlib.sha256(f'phase-location-v1|{im}|{z[0]}|{z[1]}'.encode()).digest());locations.append({'image':im,'intersection_yx':[y,x],'grid_hw':[gh,gw]})
   rgb=(t.cpu()*std+mean).clamp(0,1);region=rgb[:,y-3:y+3,x-3:x+3];sign=1 if float(region.mean())<=.5 else -1; altered=rgb.clone();altered[:,y-3:y+3,x-3:x+3]=(region+sign*.25).clamp(0,1);syn=(altered-mean)/std
   delta=(syn-t.cpu()).abs(); outside=delta.clone();outside[:,y-3:y+3,x-3:x+3]=0;outside_max=float(outside.max());inside_max=float(delta[:,y-3:y+3,x-3:x+3].max());changed=int((delta[:,y-3:y+3,x-3:x+3]>1e-6).sum());
   if outside_max>1e-6 or changed==0:raise ValueError('PIXEL_INTERVENTION_CHECK')
   perturbation_checks.append({'image':im,'outside_max':outside_max,'inside_max':inside_max,'changed_channel_pixels':changed,'sign':sign})
   for shift in (0,7,14):
    for kind in ('clean','synthetic'):
     base=t.cpu() if kind=='clean' else syn
     q=base if shift==0 else F.pad(base.unsqueeze(0),(shift,0,shift,0),mode='reflect')[0,:,:h,:w]
     f=clean0 if shift==0 and kind=='clean' else features(q);qnorm=normalize_features(f);qt=torch.from_numpy(qnorm).to('cuda:0');q2=torch.sum(qt*qt,dim=1,keepdim=True)
     yy,xx=y+shift,x+shift;indices=[r*gw+c for r in range((yy-3)//14,(yy+2)//14+1) for c in range((xx-3)//14,(xx+2)//14+1)]
     window=[r*gw+c for r in range(yy//14-1,yy//14+1) for c in range(xx//14-1,xx//14+1)]
     if len(window)!=4 or not set(indices).issubset(window):raise ValueError('WINDOW_GEOMETRY')
     for seed,(bank,gpu,b2) in banks.items():
      dist,_=nearest_gpu(gpu,b2,qt,q2,torch)
      if item is chosen[cls][0] and shift==0 and kind=='clean':
       cpu,_=nearest(bank,qnorm);err=float(np.max(np.abs(cpu-dist)));parity.append({'class':cls,'seed':seed,'max_abs':err})
       if err>2e-5:raise ValueError('FAISS_PARITY')
      ds=dist[indices];rows.append({'class':cls,'image':im,'seed':seed,'shift':shift,'kind':kind,'support_patch_count':len(indices),'support_mean':float(ds.mean()),'support_max':float(ds.max()),'support_sum':float(ds.sum()),'window_indices':window,'window_distances':[float(v) for v in dist[window]]})
  print('completed',cls,'forwards',count,flush=True)
 if count!=568:raise ValueError('FORWARD_COUNT:'+str(count))
 save_json(out/'raw.json',{'rows':rows,'locations':locations,'parity':parity,'perturbation_checks':perturbation_checks,'forward_images':count,'gpu':torch.cuda.get_device_name(0),'elapsed_seconds':time.monotonic()-start,'protocol_sha256':sha256(D/'protocol.json')})
if __name__=='__main__':main()
