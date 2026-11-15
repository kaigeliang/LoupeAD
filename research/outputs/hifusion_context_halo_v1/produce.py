#!/usr/bin/env python3
from common import *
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
 unitresult=unit();manifest=read(SOURCE/'assets/manifest.json');oldprotocol=read(SOURCE/'protocol.json');nfiles=0;groups={}
 for cls in CLASSES:
  s=manifest['classes'][cls];f,t,te=[set(s[k]) for k in ('normal_fit','normal_threshold','test')]
  assert len(f)==len(t)==50 and not(f&t or f&te or t&te)
  refs=set(x for rr in s['references'].values() for x in rr);assert not refs&(f|t|te)
  for image in sorted(f|t|te|refs):
   name='assets/rgb/'+image;assert sha(SOURCE/name)==oldprotocol['input_files'][name],name;nfiles+=1
  for seed in SEEDS:
   d=SOURCE/'groups'/f'{cls}_s{seed}';assert sha(d/'score_receipt.json')==p['group_receipts'][f'{cls}_s{seed}'];receipt=read(d/'score_receipt.json')
   for name in ('rawmaps.npy','index.json','parameters.json','scores.json'):assert sha(d/name)==receipt['artifacts'][name],str(d/name)
   groups[f'{cls}_s{seed}']=sha(d/'score_receipt.json')
 save(ROOT/'preflight.json',{'status':'PASS','unit':unitresult,'rgb_files_checked':nfiles,'group_receipts':groups,'protocol_sha256':sha(ROOT/'protocol.json')})
 print('PREFLIGHT_PASS',nfiles,flush=True)
def run():
 p=check_binding();pf=read(ROOT/'preflight.json');assert pf['status']=='PASS' and pf['protocol_sha256']==sha(ROOT/'protocol.json');assert not (ROOT/'score_seal.json').exists();assert not any((ROOT/c).exists() for c in CLASSES)
 snap=core.resource();save(ROOT/'resources_before.json',snap);model=init();manifest=read(SOURCE/'assets/manifest.json');parities=[];files=[]
 for cls in CLASSES:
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
  # Fit/calibrate both arms using normal-only groups. No evaluation package is read here.
  results={}
  for si,seed in enumerate(SEEDS):
   budget();d=SOURCE/'groups'/f'{cls}_s{seed}';base=np.load(d/'rawmaps.npy',mmap_mode='r');op=read(d/'parameters.json');fi=[j for j,r in enumerate(idx) if r['group']=='normal_fit'];ti=[j for j,r in enumerate(idx) if r['group']=='normal_threshold'];assert len(fi)==len(ti)==50
   results[str(seed)]={}
   for arm in ARMS:
    budget();weighted=arm==ARMS[1];hs=core.fit([core.top(stitch(grids[si,j],sizes[j],keeps[j],weighted)) for j in fi]);sc={'W':op['scales']['W'],'H':hs};scalars=[]
    for j,k in enumerate(selected):
     budget();m=fused(base[k,0],stitch(grids[si,j],sizes[j],keeps[j],weighted),sc);scalars.append((core.top(m),float(m.max())))
    tp=core.fit([scalars[j][0] for j in fi]);mp=core.fit([scalars[j][1] for j in fi]);vals=[float(max(core.z(a,tp),core.z(b,mp))) for a,b in scalars];tau=sorted(vals[j] for j in ti)[48]
    # Common normal-only per-map peak threshold for edge/small-region diagnostics.
    pixel_tau=sorted(scalars[j][1] for j in ti)[48]
    results[str(seed)][arm]={'scales':sc,'top':tp,'max':mp,'threshold':tau,'pixel_threshold':pixel_tau,'scores':vals}
  save(dst/'scores.json',results);files.append(str((dst/'scores.json').relative_to(ROOT)))
 budget();assert FORWARDS==8412,('FORWARD_COUNT',FORWARDS)
 save(ROOT/'score_seal.json',{'status':'SEALED','protocol_sha256':sha(ROOT/'protocol.json'),'files':{f:sha(ROOT/f) for f in files},'parities':parities,'forward_images':FORWARDS,'training_updates':0,'test_GT_read':False,'elapsed_seconds':time.monotonic()-START,'peak_gpu_bytes':torch.cuda.max_memory_allocated()})
 print('SCORES_SEALED',FORWARDS,flush=True)
if __name__=='__main__':
 try:globals()[sys.argv[1]]()
 except Exception as e:
  save(ROOT/'failure.json',{'error':repr(e),'stage':sys.argv[1],'elapsed':time.monotonic()-START,'forwards':FORWARDS});raise
