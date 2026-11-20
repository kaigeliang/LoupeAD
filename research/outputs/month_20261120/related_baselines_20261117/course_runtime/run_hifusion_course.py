"""Original frozen HiFusion branches on fixed course references, score-free map grids.

Per-reference exact nearest-distance minima are combined for nested K.
Stores compact W/H/Lo grids to allow later fixed scale fitting and reconstruction.
No test labels, GT, threshold fitting, or training are used in this producer.
"""
import os,sys,json,hashlib,time,shutil
from pathlib import Path
os.environ.setdefault('XFORMERS_DISABLED','1');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8');os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import numpy as np,cv2,torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parent.parent;mf=ROOT/'course_runtime/course_manifest.json';expected='b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def save(p,v):
 p=Path(p);q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');os.replace(q,p)
def main():
 assert sha(mf)==expected;m=json.loads(mf.read_text());old=Path(os.path.expanduser('~/runs/visa12_shot_comparison_20261116'));src=old/'source';sys.path.insert(0,str(src));import pilot_core as core,geometry
 assert Path(core.__file__).resolve()==(src/'pilot_core.py').resolve();core.ROOT=src;rgb=(src/'assets/rgb').resolve();full=old/'inputs/full_manifest.json';assert sha(full)=='044eccf099784b82fe9cdf29f4a8ca13dd59896eddffbdf0c81f9bfa58e2228c';audit={r['image']:r['image_audit']['sha256'] for r in json.loads(full.read_text())['samples']};imgs=set()
 for c,v in m['classes'].items():
  imgs.update(v['test'])
  for s in m['seeds']:
   for k in m['shots']:
    x=v['seeds'][str(s)][str(k)];imgs.update(x['references']);imgs.update(x['calibration']);imgs.update(x['hifusion_scale_fit'])
 for im in sorted(imgs):assert sha(rgb/im)==audit[im],('INPUT_HASH',im)
 weight=src/'assets/weights/dinov2_vits14_pretrain.pth';assert sha(weight)=='b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9';sys.path.insert(0,str(src/'assets/third_party/dinov2'));from dinov2.hub.backbones import dinov2_vits14
 assert torch.cuda.is_available();torch.set_num_threads(2);cv2.setNumThreads(1);torch.manual_seed(20261023);np.random.seed(0);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True);torch.cuda.set_per_process_memory_fraction(.16)
 net=dinov2_vits14(pretrained=False);net.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True),strict=True);net=net.eval().requires_grad_(False).cuda()
 out=ROOT/'course_runtime/hifusion_native_grids';assert not out.exists();out.mkdir();start=time.monotonic();save(out/'run.json',{'status':'RUNNING','manifest_sha256':expected,'input_verified':len(imgs),'weight_sha256':sha(weight),'source_sha256':{str(p):sha(p) for p in [Path(__file__),src/'pilot_core.py',src/'geometry.py',src/'assets/third_party/AnomalyDINO/src/backbones.py']},'method':'square448 frozen ViT-S/14, whole and four 4/7 corners plus downsampled crop control, 8 ref rotations, original foreground and nearest-cosine stitch','output':'compact native W/H/Lo grids with 32x32 foreground, per sample; no labels/GT','training_updates':0})
 def rotate(vs):
  ret=[]
  for angle in range(0,360,45):
   mat=cv2.getRotationMatrix2D((224,224),angle,1.);ret.extend(v if angle==0 else cv2.warpAffine(v,mat,(448,448),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_DEFAULT) for v in vs)
  return ret
 def whole(im):
  with torch.inference_mode():
   x=torch.from_numpy(im.transpose(2,0,1).copy()).unsqueeze(0).cuda().float()/255;x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None];raw=net.get_intermediate_layers(x)[0];return raw[0].cpu().numpy(),F.normalize(raw,dim=-1)[0].cpu().numpy()
 for c,v in m['classes'].items():
  assert time.monotonic()-start<72*3600,'TIME_CAP';assert shutil.disk_usage(out).free>20*1024**3,'DISK_GUARD';assert torch.cuda.mem_get_info()[0]>5*1024**3,'GPU_FREE_GUARD';folder=out/c;folder.mkdir();refs=sorted({r for s in m['seeds'] for r in v['seeds'][str(s)]['8']['references']});banks={}
  for ref in refs:
   w,h,l,_=core.load_views(ref);arrays=[core.encode(net,rotate(a)).reshape(-1,384) for a in ([w],h,l)];banks[ref]=[torch.from_numpy(x).cuda() for x in arrays]
  ids=set(v['test'])
  for s in m['seeds']:
   for k in m['shots']:
    x=v['seeds'][str(s)][str(k)];ids.update(x['hifusion_scale_fit']);ids.update(x['calibration'])
  cal=v['seeds']['0']['1']['calibration'];assert all(v['seeds'][str(s)][str(k)]['calibration']==cal for s in m['seeds'] for k in m['shots']);ids=cal+sorted(ids-set(cal)-set(v['test']))+v['test'];assert len(ids)==len(set(ids));save(folder/'index.json',{'class':c,'query_images':ids,'refs':refs,'manifest_sha256':expected})
  for i,im in enumerate(ids):
   w,h,l,wh=core.load_views(im);raw,wf=whole(w);hf=core.encode(net,h);lf=core.encode(net,l);keep=geometry.foreground_mask(raw,src/'assets/third_party/AnomalyDINO/src/backbones.py');features=[wf,hf,lf];dist={r:[core.match(f,b) for f,b in zip(features,banks[r])] for r in refs}
   if i==0:
    chosen=v['seeds']['0']['4']['references'];errs=[]
    for b in range(3):
     cat=torch.cat([banks[x][b] for x in chosen]);direct=core.match(features[b],cat);decomp=np.minimum.reduce([dist[x][b] for x in chosen]);errs.append(float(np.max(np.abs(direct-decomp))));del cat
    assert max(errs)<2e-6,('HIFUSION_BANK_PARITY',c,errs);print('HF_BANK_PARITY',c,errs,flush=True)
   W=np.empty((3,4,32,32),np.float32);H=np.empty((3,4,4,32,32),np.float32);L=np.empty_like(H)
   for si,s in enumerate(m['seeds']):
    for ki,k in enumerate(m['shots']):
     chosen=v['seeds'][str(s)][str(k)]['references'];W[si,ki]=np.minimum.reduce([dist[x][0] for x in chosen])[0]*keep;H[si,ki]=np.minimum.reduce([dist[x][1] for x in chosen]);L[si,ki]=np.minimum.reduce([dist[x][2] for x in chosen])
   assert np.isfinite(W).all() and np.isfinite(H).all() and np.isfinite(L).all();key=hashlib.sha256(im.encode()).hexdigest()[:20];tmp=folder/(key+'.tmp.npz');np.savez_compressed(tmp,W=W,H=H,L=L,keep=keep,wh=np.array(wh),image=np.array(im));os.replace(tmp,folder/(key+'.npz'))
   if i%20==0:print('HF_PROGRESS',c,i+1,len(ids),'elapsed',round(time.monotonic()-start,1),flush=True)
  save(folder/'complete.json',{'status':'COMPLETE','queries':len(ids),'manifest_sha256':expected});del banks,dist;torch.cuda.empty_cache();print('HF_CLASS_COMPLETE',c,flush=True)
 save(out/'complete.json',{'status':'SCORES_COMPLETE','manifest_sha256':expected,'elapsed_seconds':time.monotonic()-start,'classes':len(m['classes']),'peak_gpu_allocated':torch.cuda.max_memory_allocated(),'training_updates':0});print('HF_COMPLETE_ALL',flush=True)
if __name__=='__main__':main()
