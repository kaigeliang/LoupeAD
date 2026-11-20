"""Frozen 4-vs-9 pilot; scores/maps sealed before labels are opened."""
import os,sys,time,json,hashlib,subprocess
os.environ.update(XFORMERS_DISABLED='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
from pathlib import Path
import numpy as np
import torch,cv2
from PIL import Image
from scipy.ndimage import gaussian_filter
BASE=Path.home()/'runs/visa12_shot_comparison_20261116'
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE));import route_core as rc
rc.SOURCE=BASE/'source';rc.core.ROOT=rc.SOURCE
core=rc.core
SEEDS=(17,29,43); CLS=('candle','pipe_fryum'); START=time.monotonic();COUNT=0

def budget():
 assert time.monotonic()-START < 14400,'WALL_CAP'
 assert COUNT <= 15000,'FORWARD_CAP'
 if torch.cuda.is_initialized(): assert torch.cuda.max_memory_allocated()<8*1024**3,'MEMORY_CAP'

def encode(model,arr):
 global COUNT
 budget();v=core.encode(model,arr);COUNT+=len(arr);budget();return v

def boxes(w,h,n):
 cw,ch=round(4*w/7),round(4*h/7)
 xx=(0,w-cw) if n==4 else (0,round((w-cw)/2),w-cw)
 yy=(0,h-ch) if n==4 else (0,round((h-ch)/2),h-ch)
 return [(x,y,x+cw,y+ch) for y in yy for x in xx]

def views(impath):
 with Image.open(rc.SOURCE/'assets/rgb'/impath) as f: im=f.convert('RGB');w,h=im.size;im=im.copy()
 whole=np.array(im.resize((448,448),Image.Resampling.BILINEAR)); patches=[np.array(im.crop(b).resize((448,448),Image.Resampling.BILINEAR)) for b in boxes(w,h,9)]
 assert [boxes(w,h,9)[i] for i in (0,2,6,8)]==core.boxes(w,h)
 return whole,patches,(w,h)

def stitch(grids,wh,keep,n):
 w,h=wh;out=np.zeros((448,448),np.float32);cnt=np.zeros_like(out)
 for grid,b in zip(grids,boxes(w,h,n)):
  x0,y0,x1,y1=[round(v*448/(w if i%2==0 else h)) for i,v in enumerate(b)]
  out[y0:y1,x0:x1]+=cv2.resize(np.asarray(grid,np.float32),(x1-x0,y1-y0),interpolation=cv2.INTER_LINEAR);cnt[y0:y1,x0:x1]+=1
 assert cnt.min()>=1
 out/=cnt;out*=cv2.resize(keep.astype(np.uint8),(448,448),interpolation=cv2.INTER_NEAREST)
 return gaussian_filter(out,4).astype(np.float32)

def save(o,p):core.save(OUT/p,o)

def main():
 global COUNT
 assert all(not (OUT/name).exists() for name in ('seal.json','input_seal.json','progress.json','candle_fit.npy','candle_test_maps.npy','candle_scores.json','pipe_fryum_fit.npy','pipe_fryum_test_maps.npy','pipe_fryum_scores.json')),'OUTPUT_EXISTS'
 from prepare import verify_preflight
 pre=verify_preflight(); priorseal=core.read(BASE/'small_seal.json'); assert priorseal['status']=='SEALED'
 for c in CLS: assert core.sha(BASE/f'{c}_scores.json')==priorseal['files'][f'{c}_scores.json'],'HISTORICAL_SCORE_HASH'
 model=rc.init();manifest=core.read(BASE/'inputs/manifest.json');hashes={str(p):core.sha(p) for p in (BASE/'inputs/manifest.json',BASE/'inputs/full_manifest.json',BASE/'source/pilot_core.py',BASE/'source/geometry.py',BASE/'route_core.py',OUT/'produce.py',OUT/'PROTOCOL.md',BASE/'source/assets/weights/dinov2_vits14_pretrain.pth')}
 assert hashes[str(BASE/'source/assets/weights/dinov2_vits14_pretrain.pth')]=='b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9'
 save(dict(inputs=hashes,gpu=core.resource(),preflight_verified=True,preflight_sha256=core.sha(BASE/'preflight.json'),historical_score_hashes={c:core.sha(BASE/f'{c}_scores.json') for c in CLS}),'input_seal.json')
 for c in CLS:
  spec=manifest['classes'][c];hist=core.read(BASE/f'{c}_scores.json'); rows=[dict(image=i,group=g) for g in ('normal_fit','normal_threshold','test') for i in spec[g]]; refs=sorted(set(x for s in SEEDS for x in spec['references'][str(s)][:4]));assert len(rows)==len(set(r['image'] for r in rows))
  cache={};banks={}
  for image in refs:
   w,hi,wh=views(image); wf=encode(model,rc.rotations([w])).reshape(-1,384);hf=encode(model,rc.rotations(hi)).reshape(8,9,1024,384)
   cache[image]={'whole':torch.from_numpy(wf).cuda(),'4':torch.from_numpy(hf[:,[0,2,6,8]].reshape(-1,384).copy()).cuda(),'9':torch.from_numpy(hf.reshape(-1,384).copy()).cuda()}
  for s in SEEDS:
   rr=spec['references'][str(s)][:4];banks[s]={k:torch.cat([cache[x][k] for x in rr]) for k in ('whole','4','9')}
  del cache
  fmap=np.lib.format.open_memmap(OUT/f'{c}_fit.npy',mode='w+',dtype=np.float32,shape=(3,2,50,2,448,448))
  testmap=np.lib.format.open_memmap(OUT/f'{c}_test_maps.npy',mode='w+',dtype=np.float32,shape=(3,2,len(spec['test']),448,448))
  params={};scores={(s,n):[] for s in SEEDS for n in (4,9)}; oldlookup={(r['image'],r['condition']):i for i,r in enumerate(hist['rows'])};maxerr=0.; timings=[]
  for j,r in enumerate(rows):
   budget();t=time.monotonic();w,hi,wh=views(r['image']);raw,wf=rc.whole(model,w);COUNT+=1;budget(); hf=encode(model,hi);keep=rc.geometry.foreground_mask(raw,rc.SOURCE/'assets/third_party/AnomalyDINO/src/backbones.py')
   for si,s in enumerate(SEEDS):
    wg=np.where(keep,core.match(wf,banks[s]['whole'])[0],0).astype(np.float32);W=core.render_whole(wg)
    for ni,n in enumerate((4,9)):
     ft=hf[[0,2,6,8]] if n==4 else hf
     H=stitch(core.match(ft,banks[s][str(n)]),wh,keep,n)
     if j<50:fmap[si,ni,j]=np.stack([W,H])
     if j==49:
      sc={'W':core.fit([core.top(fmap[si,ni,t,0]) for t in range(50)]),'H':core.fit([core.top(fmap[si,ni,t,1]) for t in range(50)])}
      fs=[rc.fused(fmap[si,ni,t,0],fmap[si,ni,t,1],sc) for t in range(50)]
      p={'scales':sc,'top':core.fit([core.top(x) for x in fs]),'max':core.fit([float(x.max()) for x in fs])};params[s,n]=p;scores[s,n]=[rc.scoring(x,p) for x in fs]
     elif j>=50:
      p=params[s,n];f=rc.fused(W,H,p['scales']);scores[s,n].append(rc.scoring(f,p))
      if j>=100:testmap[si,ni,j-100]=f
    if j>=49:
     old=hist['shots']['4'][str(s)]['arms']['HiFusion']['scores'];inds=range(50) if j==49 else [j]
     for k in inds:
      expected=old[oldlookup[rows[k]['image'],'clean']];actual=scores[s,4][k];err=abs(actual-expected);maxerr=max(err,maxerr);assert err<=2e-4+1e-5*abs(expected),('PARITY',c,s,k,actual,expected)
   torch.cuda.synchronize();timings.append(time.monotonic()-t)
   if j%10==0:save(dict(category=c,done=j+1,total=len(rows),forward=COUNT,elapsed=time.monotonic()-START,parity_max=maxerr),'progress.json');print(c,j+1,len(rows),COUNT,flush=True)
  for s in SEEDS:
   for n in (4,9): assert len(scores[s,n])==len(rows) and np.isfinite(scores[s,n]).all(),'NONFINITE_SCORES'
   old=hist['shots']['4'][str(s)]['arms']['HiFusion'];assert abs(float(np.sort(scores[s,4][50:100])[48])-old['threshold'])<=2e-4+1e-5*abs(old['threshold'])
  fmap.flush();testmap.flush()
  o={'rows':rows,'arms':{str(s):{str(n):{'scores':scores[s,n],'threshold':float(np.sort(scores[s,n][50:100])[48]),'parameters':params[s,n]} for n in (4,9)} for s in SEEDS},'parity_max':maxerr,'forward':COUNT,'total_seconds':time.monotonic()-START,'shared_joint_timing_seconds':timings}
  save(o,f'{c}_scores.json');del fmap,testmap,banks;torch.cuda.empty_cache()
  save(dict(category_completed=c,forward=COUNT,elapsed=time.monotonic()-START,parity_max=maxerr),'progress.json')
 files=[OUT/'input_seal.json']+[OUT/f'{c}_{x}' for c in CLS for x in ('scores.json','test_maps.npy','fit.npy')]
 save(dict(status='SEALED',hashes={p.name:core.sha(p) for p in files},forward_views=COUNT,elapsed_seconds=time.monotonic()-START,peak_gpu_bytes=torch.cuda.max_memory_allocated()),'seal.json')
if __name__=='__main__':main()
