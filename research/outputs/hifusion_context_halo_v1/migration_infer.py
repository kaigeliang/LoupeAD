#!/usr/bin/env python3
from migration_common import *
import time,torch
from torch.nn import functional as F
START=time.monotonic();FORWARDS=0

def budget():
 assert time.monotonic()-START<5400,'WALL_CAP'
 assert FORWARDS<=12000,'FORWARD_CAP'
 if torch.cuda.is_initialized():assert torch.cuda.max_memory_allocated()<8*1024**3,'GPU_MEMORY_CAP'
def encode(model,vs):
 global FORWARDS
 budget();a=core.encode(model,vs);FORWARDS+=len(vs);return a
def whole(model,im):
 global FORWARDS
 with torch.inference_mode():
  x=torch.from_numpy(im.transpose(2,0,1).copy()).unsqueeze(0).cuda().float()/255
  x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
  raw=model.get_intermediate_layers(x)[0];FORWARDS+=1
  return raw.cpu().numpy()[0],F.normalize(raw,dim=-1).cpu().numpy()[0]
def init():
 torch.set_num_threads(4);cv2.setNumThreads(1);torch.manual_seed(20261023);np.random.seed(0)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True);torch.cuda.set_per_process_memory_fraction(.16)
 sys.path.insert(0,str(SOURCE/'assets/third_party/dinov2'))
 from dinov2.hub.backbones import dinov2_vits14
 m=dinov2_vits14(pretrained=False);m.load_state_dict(torch.load(SOURCE/'assets/weights/dinov2_vits14_pretrain.pth',map_location='cpu'),strict=True)
 return m.eval().requires_grad_(False).cuda()
def rotated(vs):
 out=[]
 for a in range(0,360,45):
  mat=cv2.getRotationMatrix2D((224,224),a,1.)
  out.extend(v if a==0 else cv2.warpAffine(v,mat,(448,448),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_DEFAULT) for v in vs)
 return out
def banks(model,spec,old=False):
 cache={};refs=sorted(set(x for ss in spec['references'].values() for x in ss))
 for image in refs:
  budget()
  if old:
   w,h,_,_=geometry.load_views(SOURCE,image,'clean');cache[image]=[encode(model,rotated([w])).reshape(-1,384),encode(model,rotated(h)).reshape(-1,384)]
  else:
   _,h,_=views(image,'clean');cache[image]=[encode(model,rotated(h)).reshape(-1,384)]
 result={};hashes={}
 for seed in SEEDS:
  arrays=[np.concatenate([cache[x][j] for x in spec['references'][str(seed)]]) for j in range(2 if old else 1)]
  hashes[str(seed)]=[hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]
  result[seed]=[torch.from_numpy(a).cuda() for a in arrays]
 return result,hashes

def preflight():
 p=check_binding();assert not (ROOT/'preflight.json').exists()
 save(ROOT/'preflight.json',{'status':'PASS','unit':unit(),'protocol_sha256':sha(ROOT/'migration_protocol.json')})
 print('MIGRATION_PREFLIGHT_PASS',flush=True)
def cross_machine_parity(model,manifest):
 spec=manifest['classes']['capsules'];bs,_=banks(model,spec)
 meta=read(ROOT/'migration_parity.json');assert sha(ROOT/'migration_parity.npz')==meta['npz_sha256']
 expected=np.load(ROOT/'migration_parity.npz');checks=[]
 for j,row in enumerate(meta['rows']):
  w,h,wh=views(row['image'],row['condition']);features=encode(model,h)
  if row['condition']=='shift_12_m8':
   raw,_=whole(model,w);keep=geometry.foreground_mask(raw,SOURCE/'assets/third_party/AnomalyDINO/src/backbones.py');assert np.array_equal(keep,expected['keep'][j]),'SHIFT_KEEP_PARITY'
  for si,seed in enumerate(SEEDS):
   fresh=core.match(features,bs[seed][0]);err=float(np.max(abs(fresh-expected['grids'][si,j])));assert err<=2e-4,('HALO_GRID_PARITY',seed,j,err)
   checks.append({'seed':seed,'image':row['image'],'condition':row['condition'],'grid_max_error':err})
 del bs;torch.cuda.empty_cache();save(ROOT/'cross_machine_parity.json',{'status':'PASS','checks':checks,'shift_keep_exact':True,'forward_images':FORWARDS,'scope':meta['scope']})
 print('CROSS_MACHINE_PARITY_PASS',FORWARDS,flush=True)
def run():
 p=check_binding();pf=read(ROOT/'preflight.json');assert pf['status']=='PASS' and pf['protocol_sha256']==sha(ROOT/'migration_protocol.json');assert not (ROOT/'score_seal.json').exists();assert not any((ROOT/c).exists() for c in CLASSES)
 snap=core.resource();save(ROOT/'resources_before.json',snap);model=init();manifest=read(SOURCE/'assets/manifest.json');parities=[];files=[];cross_machine_parity(model,manifest)
 for cls in ('chewinggum','candle'):
  budget();spec=manifest['classes'][cls];oldbanks,_=banks(model,spec,True)
  cached=np.load(SOURCE/'assets/clean_baseline'/f'{cls}.npz');cleanids=spec['normal_fit']+spec['normal_threshold']+spec['test'];clook={x:i for i,x in enumerate(cleanids)}
  # Two fit-normal images, all three seeds, original whole/crop inference vs sealed map+score.
  for image in spec['normal_fit'][:2]:
   w,hi,_,wh=geometry.load_views(SOURCE,image,'clean');raw,wf=whole(model,w);hf=encode(model,hi)
   keep=geometry.foreground_mask(raw,SOURCE/'assets/third_party/AnomalyDINO/src/backbones.py')
   assert np.array_equal(keep,cached['keep'][clook[image]].reshape(32,32).astype(bool))
   for seed in SEEDS:
    d=SOURCE/'groups'/f'{cls}_s{seed}';idx=read(d/'index.json');j=next(i for i,r in enumerate(idx) if r['image']==image and r['condition']=='clean')
    pr=read(d/'parameters.json');oldraw=np.load(d/'rawmaps.npy',mmap_mode='r');wb,hb=oldbanks[seed]
    W=core.render_whole(np.where(keep,core.match(wf,wb)[0],0).astype(np.float32));H=core.stitch(core.match(hf,hb),wh,keep)
    err=float(np.max(abs(np.stack([W,H])-oldraw[j,:2])));got=score(fused(W,H,pr['scales']),pr['arms']['HiFusion']);expected=read(d/'scores.json')[j]['scores']['HiFusion']
    assert err<=2e-4 and abs(got-expected)<=2e-4 and (got>pr['arms']['HiFusion']['threshold'])==(expected>pr['arms']['HiFusion']['threshold']),('PARITY',cls,seed,err,got,expected)
    parities.append({'class':cls,'seed':seed,'image':image,'map_max_error':err,'score_error':abs(got-expected)})
  del oldbanks;torch.cuda.empty_cache();bs,bh=banks(model,spec)
  srcidx=read(SOURCE/'groups'/f'{cls}_s17'/'index.json');selected=[i for i,r in enumerate(srcidx) if r['condition'] in CONDS];idx=[srcidx[i] for i in selected]
  n=len(idx);dst=ROOT/cls;dst.mkdir(exist_ok=False)
  save(dst/'index.json',{'rows':idx,'source_indices':selected});files.append(str((dst/'index.json').relative_to(ROOT)))
  grids=np.lib.format.open_memmap(dst/'grids.npy',mode='w+',dtype=np.float32,shape=(3,n,4,32,32));keeps=np.zeros((n,32,32),bool);sizes=[]
  for j,r in enumerate(idx):
   budget();w,hi,wh=views(r['image'],r['condition']);sizes.append(wh)
   if r['condition']=='clean':keep=cached['keep'][clook[r['image']]].reshape(32,32).astype(bool)
   else:
    raw,_=whole(model,w);keep=geometry.foreground_mask(raw,SOURCE/'assets/third_party/AnomalyDINO/src/backbones.py')
   keeps[j]=keep;hf=encode(model,hi)
   for si,seed in enumerate(SEEDS):grids[si,j]=core.match(hf,bs[seed][0])
   if j%25==0:
    grids.flush();assert sum(f.stat().st_size for f in ROOT.rglob('*') if f.is_file())<8*1024**3,'DISK_CAP';save(ROOT/'progress.json',{'class':cls,'completed':j+1,'total':n,'forwards':FORWARDS,'elapsed':time.monotonic()-START});print(cls,j+1,n,FORWARDS,flush=True)
  grids.flush();np.save(dst/'keep.npy',keeps);np.save(dst/'sizes.npy',np.asarray(sizes));save(dst/'banks.json',bh)
  for name in ('grids.npy','keep.npy','sizes.npy','banks.json'):files.append(str((dst/name).relative_to(ROOT)))
  del bs;torch.cuda.empty_cache()
 budget();assert FORWARDS==6095,('FORWARD_COUNT',FORWARDS)
 save(ROOT/'gpu_seal.json',{'status':'GPU_GRIDS_SEALED','migration_protocol_sha256':sha(ROOT/'migration_protocol.json'),'files':{f:sha(ROOT/f) for f in files},'original_clean_parities':parities,'forward_images':FORWARDS,'candidate_remaining_forward_images':5698,'cross_machine_parity_forward_images':397,'training_updates':0,'test_GT_read':False,'elapsed_seconds':time.monotonic()-START,'peak_gpu_bytes':torch.cuda.max_memory_allocated(),'cross_machine_parity_sha256':sha(ROOT/'cross_machine_parity.json')})
 print('GPU_GRIDS_SEALED',FORWARDS,flush=True)
if __name__=='__main__':
 try:globals()[sys.argv[1]]()
 except Exception as e:
  save(ROOT/'failure.json',{'error':repr(e),'stage':sys.argv[1],'elapsed':time.monotonic()-START,'forwards':FORWARDS});raise
