"""Normal-only paired-image response collection; no anomaly data or labels."""
import argparse,hashlib,json,os,time
from pathlib import Path
from common import ROOT,OUT,CONFIG,sha256,save_json
from run_rotref_minimal import load_frozen_model,nearest_gpu,verify_transferred_pins
P=ROOT/'research/outputs/normal_response_inverse_v1/protocol.json';S=ROOT/'research/outputs/normal_response_inverse_v1/selection.json';ANGLES=(0,45,90,135,180,225,270,315)
def main():
 ap=argparse.ArgumentParser();mode=ap.add_mutually_exclusive_group(required=True);mode.add_argument('--preflight',action='store_true');mode.add_argument('--execute-gpu',action='store_true');ap.add_argument('--output',type=Path);a=ap.parse_args();p=json.loads(P.read_text());sel=json.loads(S.read_text());config=json.loads(CONFIG.read_text())
 if sha256(__file__)!=p['runner_sha256']:raise ValueError('RUNNER_PIN')
 for f,h in p['input_sha256'].items():
  if sha256(ROOT/f)!=h:raise ValueError('INPUT_PIN:'+f)
 verify_transferred_pins()
 from PIL import Image
 import numpy as np
 prepared=json.loads((OUT/'prepared_files.json').read_text());expected={r['source_path']:r['sha256'] for r in prepared['files']};seen_paths=set();seen_bytes=set();seen_pixels=set()
 for cl,spec in sel['classes'].items():
  allitems=[{'image':x,'sha256':expected[x]} for x in spec['references']]+spec['fit']+spec['validation']
  if len(spec['references'])!=4 or len(spec['fit'])!=8 or len(spec['validation'])!=8:raise ValueError('SELECTION_COUNT')
  for item in allitems:
   name=item['image'];path=ROOT/'data/visa_p1/raw'/name
   if name in seen_paths or sha256(path)!=item['sha256'] or item['sha256'] in seen_bytes:raise ValueError('BYTE_OR_SPLIT_COLLISION')
   with Image.open(path) as im:arr=np.asarray(im.convert('RGB'))
   pixel=hashlib.sha256('x'.join(map(str,arr.shape)).encode()+b'|'+arr.tobytes()).hexdigest()
   if item.get('decoded_sha256',pixel)!=pixel or pixel in seen_pixels:raise ValueError('DECODE_OR_SPLIT_COLLISION')
   seen_paths.add(name);seen_bytes.add(item['sha256']);seen_pixels.add(pixel)
 if a.preflight:print(json.dumps({'status':'PASS','normal_images':len(seen_paths),'normal_fit':32,'normal_validation':32,'references':16,'protocol_sha256':sha256(P),'anomaly_images_read':0,'gt_masks_read':0}));return
 if not a.output or ROOT/'runs' not in a.output.resolve().parents or a.output.exists():raise ValueError('NEW_OUTPUT_REQUIRED')
 out=a.output.resolve();out.mkdir(parents=True);os.environ['XFORMERS_DISABLED']='1'
 import cv2,faiss,torch
 from trace_core import normalize_features,nearest
 from normal_response_inverse_v1 import edit,locs
 if not torch.cuda.is_available():raise ValueError('CUDA_REQUIRED')
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_num_threads(2);faiss.omp_set_num_threads(4);start=time.monotonic();count=0;records=[];parity=[];model=load_frozen_model('cuda:0',config)
 from src.utils import rotate_image
 save_json(out/'run_config.json',{'protocol_sha256':sha256(P),'selection_sha256':sha256(S),'gpu':torch.cuda.get_device_name(0),'config':config})
 def read(path):
  a=cv2.imread(str(ROOT/'data/visa_p1/raw'/path))
  if a is None:raise ValueError('IMAGE_READ')
  return cv2.cvtColor(a,cv2.COLOR_BGR2RGB)
 def encode(t):
  nonlocal count
  if count>=p['max_forwards'] or time.monotonic()-start>p['wall_seconds_cap']:raise RuntimeError('BUDGET')
  f=model.extract_features(t);count+=1
  if torch.cuda.max_memory_allocated()>p['gpu_allocated_bytes_cap']:raise RuntimeError('MEMORY_CAP')
  return f
 try:
  for cl in config['classes']:
   spec=sel['classes'][cl];refs=[]
   for ref in spec['references']:
    rgb=read(ref)
    for a in ANGLES:
     t,_=model.prepare_image(rotate_image(rgb,a) if a else rgb);refs.append(normalize_features(encode(t)))
   bank=np.ascontiguousarray(np.concatenate(refs));gpu=torch.from_numpy(bank).to('cuda:0');bn=torch.sum(gpu*gpu,dim=1)
   for role in ('fit','validation'):
    for i,item in enumerate(spec[role]):
     path=item['image'];t,grid=model.prepare_image(read(path));f=normalize_features(encode(t));qt=torch.from_numpy(f).to('cuda:0');qn=torch.sum(qt*qt,dim=1,keepdim=True);d,idx=nearest_gpu(gpu,bn,qt,qn,torch);anchors=bank[idx];family='fit_bright' if role=='fit' else 'validation_checker';arrays={};edits=[]
     if role=='fit' and i==0:
      fd,fi=nearest(bank,f);err=float(np.max(np.abs(fd-d)));parity.append({'class':cl,'max_abs':err,'index_disagreements':int(np.sum(fi!=idx))})
      if err>2e-5:raise ValueError('FAISS_PARITY')
     for j,pos in enumerate(locs(grid)):
      modified,changed=edit(t,grid,pos,family,torch)
      if changed==0:raise ValueError('NO_PIXEL_CHANGE')
      g=normalize_features(encode(modified));gq=torch.from_numpy(g).to('cuda:0');gqn=torch.sum(gq*gq,dim=1,keepdim=True);new,newidx=nearest_gpu(gpu,bn,gq,gqn,torch);fixed=(np.sum((g-anchors)**2,axis=1)/2.).astype(np.float32);feature=(np.sum((g-f)**2,axis=1)/2.).astype(np.float32)
      arrays[f'feature_{j}']=feature.reshape(grid);arrays[f'fixed_{j}']=np.abs(fixed-d).reshape(grid);arrays[f'rematch_{j}']=np.abs(new-d).reshape(grid);edits.append({'position_yx':list(pos),'family':family,'changed_channel_values':changed,'neighbor_switch_fraction':float(np.mean(newidx!=idx))})
     token=hashlib.sha256(path.encode()).hexdigest()[:16];dest=out/cl/f'{token}.npz';dest.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest,**arrays);records.append({'class':cl,'image':path,'role':role,'grid_hw':list(grid),'response_path':str(dest.relative_to(out)),'response_sha256':sha256(dest),'edits':edits})
   print('PROGRESS',cl,'forwards',count,'normal_images',len(records),'seconds',round(time.monotonic()-start,1),flush=True)
  if count!=448 or len(records)!=64 or len(parity)!=4:raise ValueError('COUNT')
  save_json(out/'responses_manifest.json',records);save_json(out/'parity.json',{'distance_checks':parity});save_json(out/'response_seal.json',{'protocol_sha256':sha256(P),'selection_sha256':sha256(S),'manifest_sha256':sha256(out/'responses_manifest.json'),'forwards':count,'training_updates':0,'anomaly_images_read':0,'gt_masks_read':0});save_json(out/'completion.json',{'status':'NORMAL_RESPONSES_SEALED','forwards':count,'normal_images':len(records),'edited_images':256,'elapsed_seconds':time.monotonic()-start})
 except Exception as e:
  save_json(out/'failure.json',{'status':'FAILED','error':str(e),'forwards':count,'elapsed_seconds':time.monotonic()-start});raise
if __name__=='__main__':main()
