"""Shared frozen embeddings across shot counts and seeds; label-free scores."""
from pathlib import Path
import json,time,hashlib,os
import route_core as rc
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent
read,save,sha=rc.read,rc.save,rc.sha
P=read(ROOT/'protocol.json');START=time.monotonic()
rc.SOURCE=ROOT/'source';rc.core.ROOT=rc.SOURCE

def budget():
 assert time.monotonic()-START<P['small_wall_seconds'],'WALL_CAP'
 assert rc.FORWARDS<=P['small_forward_views'],'FORWARD_CAP'
 if torch.cuda.is_initialized():assert torch.cuda.max_memory_allocated()<8*1024**3,'MEMORY_CAP'
rc.budget=budget

def run():
 for f,h in {**P['code_hashes'],**P['input_hashes']}.items():assert sha(ROOT/f)==h,f
 from prepare import verify_preflight
 pre=verify_preflight()
 for f,h in pre['source_hashes'].items():assert sha(Path(f))==h,f
 model=rc.init();manifest=read(ROOT/'inputs/manifest.json');old=read(ROOT/'inputs/old_hifusion.json');files=[];parities=[]
 for c,spec in manifest['classes'].items():
  rows=[dict(image=im,condition='clean',group=g) for g in ('normal_fit','normal_threshold') for im in spec[g]]+[dict(image=im,condition=co,group='test') for co in P['conditions'] for im in spec['test']]
  cache,combined,bankmeta=rc.banks(model,spec)
  save(ROOT/f'{c}_banks.json',bankmeta);files.append(f'{c}_banks.json')
  # Keep fit maps per class only; both shot counts share all encoder work.
  fm=np.lib.format.open_memmap(ROOT/f'{c}_fit_maps.npy',mode='w+',dtype=np.float32,shape=(2,3,50,3,448,448))
  params={};values={};bases={};out={'rows':rows,'shots':{}}
  for k in (1,4):
   for seed in rc.SEEDS:
    key=(k,seed);params[key]={};values[key]={a:[] for a in ('HiFusion','ContextRouteHi')};bases[key]=[]
  for j,r in enumerate(rows):
   budget();w,hi,halo,wh=rc.views(r['image'],r['condition']);raw,wf=rc.whole(model,w);hf=rc.encode(model,hi);cf=rc.encode(model,halo)
   keep=rc.geometry.foreground_mask(raw,rc.SOURCE/'assets/third_party/AnomalyDINO/src/backbones.py');desc=np.stack([rc.descriptor(x) for x in cf])
   for ki,k in enumerate((1,4)):
    for si,seed in enumerate(rc.SEEDS):
     key=(k,seed);refs=spec['references'][str(seed)][:k];bank=cache[refs[0]] if k==1 else combined[seed]
     wg=np.where(keep,rc.core.match(wf,bank['whole'])[0],0).astype(np.float32);W=rc.core.render_whole(wg);grid=rc.core.match(hf,bank['detail']);H=rc.core.stitch(grid,wh,keep)
     if k==1:C=H
     else:
      chosen=(desc@np.stack([cache[x]['cp'] for x in refs]).T).argmax(1);cg=np.stack([rc.core.match(hf[q],cache[refs[int(idx)]]['detail'])[0] for q,idx in enumerate(chosen)])
      assert float(np.max(grid-cg))<=2e-6,'SUBSET_DISTANCE';C=rc.core.stitch(cg,wh,keep)
     maps=[W,H,C];bases[key].append(rc.core.top(wg))
     if j<50:fm[ki,si,j]=np.stack(maps)
     if j==49:
      for ai,a in enumerate(('HiFusion','ContextRouteHi')):
       sc={'W':rc.core.fit([rc.core.top(fm[ki,si,t,0]) for t in range(50)]),'H':rc.core.fit([rc.core.top(fm[ki,si,t,ai+1]) for t in range(50)])}
       fs=[rc.fused(fm[ki,si,t,0],fm[ki,si,t,ai+1],sc) for t in range(50)]
       p={'scales':sc,'top':rc.core.fit([rc.core.top(x) for x in fs]),'max':rc.core.fit([float(x.max()) for x in fs])};params[key][a]=p;values[key][a]=[rc.scoring(x,p) for x in fs]
     elif j>=50:
      for ai,a in enumerate(('HiFusion','ContextRouteHi')):
       p=params[key][a];values[key][a].append(rc.scoring(rc.fused(W,maps[ai+1],p['scales']),p))
   if j%20==0 or j==len(rows)-1:
    fm.flush();save(ROOT/'progress.json',dict(class_name=c,rows_complete=j+1,rows_total=len(rows),forward_views=rc.FORWARDS,elapsed_seconds=time.monotonic()-START));print(c,j+1,len(rows),rc.FORWARDS,flush=True)
  for k in (1,4):
   out['shots'][str(k)]={}
   for seed in rc.SEEDS:
    key=(k,seed);arms={a:dict(scores=v,threshold=float(np.sort(v[50:100])[48]),parameters=params[key][a]) for a,v in values[key].items()}
    arms['AnomalyDINO_controlled']=dict(scores=bases[key],threshold=float(np.sort(bases[key][50:100])[48]))
    if k==1:assert arms['HiFusion']==arms['ContextRouteHi'],'K1_IDENTITY'
    if k==4:
     lookup={r['image']:i for i,r in enumerate(rows) if r['group']=='test' and r['condition']=='clean'}
     previous=old[c]['seeds'][str(seed)]['HiFusion'];actual=np.array([arms['HiFusion']['scores'][lookup[im]] for im in old[c]['images']]);expected=np.array(previous)
     assert actual.shape==expected.shape
     errors=np.abs(actual-expected);assert np.all(errors<=2e-4+1e-5*np.abs(expected)),('HIFUSION_PARITY',c,seed,float(errors.max()))
     parities.append(dict(class_name=c,seed=seed,max_abs_error=float(errors.max())))
    out['shots'][str(k)][str(seed)]={'arms':arms}
  fm.flush();del fm
  save(ROOT/f'{c}_scores.json',out);files.extend([f'{c}_scores.json',f'{c}_fit_maps.npy']);del cache,combined;torch.cuda.empty_cache()
 assert rc.FORWARDS==P['small_forward_views'],rc.FORWARDS
 save(ROOT/'small_seal.json',dict(status='SEALED',files={f:sha(ROOT/f) for f in files},parities=parities,forward_views=rc.FORWARDS,protocol_sha256=sha(ROOT/'protocol.json'),preflight_sha256=sha(ROOT/'preflight.json'),elapsed_seconds=time.monotonic()-START,peak_gpu_bytes=torch.cuda.max_memory_allocated(),training_updates=0))
if __name__=='__main__':run()
