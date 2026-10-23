"""User-authorized batching acceleration. Frozen mathematical producer is unchanged."""
import sys,time,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np,torch
from research.course.common import read,save,sha,MANIFEST
from research.course.p3_af import SEEDS,seed_for
from scripts.course.run_p3_rdr import OUT,WORK,check,gpu,arrays,make_bank,match,raw_path,log
from scripts.course import run_p3_af as af
BATCH=8
CHUNK=2048

def fast_match(q,b):
 vals=[];ids=[]
 for block in q.split(CHUNK):
  v,i=(block@b.T).max(1);vals.append((1-v).clamp_min(0));ids.append(i)
 return torch.cat(vals).cpu().numpy(),torch.cat(ids).cpu().numpy()

def preflight():
 check();initial=gpu();m=read(MANIFEST);protocol=check();rows=[]
 for cls,s in m['classes'].items():
  ids=protocol['normal_groups'][cls]['normal_fit'][:8];items=[arrays(x) for x in ids];qh=torch.tensor(np.concatenate([v[0] for v in items]),device='cuda');ql=torch.tensor(np.concatenate([v[1] for v in items]),device='cuda')
  for seed in SEEDS:
   bh,bl=make_bank(s,seed);th=torch.tensor(bh,device='cuda');tl=torch.tensor(bl,device='cuda')
   # Original per-image/chunk128, same eight normal inputs and banks, no labels.
   torch.cuda.synchronize();t=time.perf_counter();original=[]
   for i in range(8):original.append((match(qh[i*2304:(i+1)*2304],th),match(ql[i*2304:(i+1)*2304],tl)))
   torch.cuda.synchronize();oldtime=time.perf_counter()-t;t=time.perf_counter();hh=fast_match(qh,th);ll=fast_match(ql,tl);torch.cuda.synchronize();newtime=time.perf_counter()-t
   mismatch=0;error=0
   for j,new in enumerate([hh,ll]):
    values=np.concatenate([v[j][0] for v in original]);indices=np.concatenate([v[j][1] for v in original]);mismatch+=int((indices!=new[1]).sum());error=max(error,float(abs(values-new[0]).max()))
   assert mismatch==0 and error<2e-5,(cls,seed,mismatch,error)
   rows.append(dict(class_name=cls,seed=seed,normal_images=8,tokens_per_view=len(qh),index_mismatches=mismatch,max_distance_error=error,original_seconds=oldtime,batched_seconds=newtime));print(cls,seed,oldtime,newtime,flush=True)
   del th,tl,bh,bl;torch.cuda.empty_cache()
  del qh,ql
 save(OUT/'batch_preflight.json',dict(status='PASS',source_sha256=sha(Path(__file__)),batch=BATCH,NN_chunk=CHUNK,rows=rows,scope='144 normal image configurations, both H/L NN all tokens; no real GT; identical nearest indices required',initial_resources=initial,final_resources=af.gpu_snapshot(),peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),time_unix=time.time()))

def score():
 check();p=read(OUT/'batch_preflight.json');assert p['status']=='PASS' and p['source_sha256']==sha(Path(__file__));gpu();m=read(MANIFEST);skipped=0;written=0;t=time.time()
 for cls,s in m['classes'].items():
  for seed in SEEDS:
   allitems=af.raw_samples(s);pending=[]
   for x,role,c in allitems:
    path=raw_path(seed,cls,x,c)
    if path.exists() and path.with_suffix('.json').exists():assert sha(path)==read(path.with_suffix('.json'))['sha256'];skipped+=1
    else:pending.append((x,role,c))
   if not pending:continue
   bh,bl=make_bank(s,seed);vb=bh-bl;th=torch.tensor(bh,device='cuda');tl=torch.tensor(bl,device='cuda');n=len(bl)//4;rng=np.random.default_rng(seed_for('rdr-permutation',cls,seed));perm=np.concatenate([rng.permutation(n)+i*n for i in range(4)])
   save(WORK/'permutations'/cls/f'{seed}.json',dict(seed=seed_for('rdr-permutation',cls,seed),count=len(perm),sha256=hashlib.sha256(perm.tobytes()).hexdigest()))
   for start in range(0,len(pending),BATCH):
    batch=pending[start:start+BATCH];data=[arrays(x,c) for x,role,c in batch];qh=np.concatenate([v[0] for v in data]);ql=np.concatenate([v[1] for v in data]);dh,jh=fast_match(torch.tensor(qh,device='cuda'),th);dl,jl=fast_match(torch.tensor(ql,device='cuda'),tl)
    for i,(x,role,c) in enumerate(batch):
     h,l,keep=data[i];sl=slice(i*2304,(i+1)*2304);ih,il=jh[sl],jl[sl]
     with np.load(af.raw_path(seed,cls,x,c)) as z:err=float(abs(np.where(keep,dl[sl].reshape(48,48),0)-z['A672']).max())
     assert err<2e-5,err
     # Identical NumPy row operations to evidence(), only shared bank difference is cached.
     vq=h-l;ev=dict(R3=np.linalg.norm(vq,axis=1),R4=np.linalg.norm((h-bh[ih])-(l-bl[il]),axis=1),R5=np.linalg.norm(vq-vb[il],axis=1),R7=np.linalg.norm(vq-vb[perm[il]],axis=1))
     path=raw_path(seed,cls,x,c);path.parent.mkdir(parents=True,exist_ok=True)
     np.savez_compressed(path,H=np.where(keep,dh[sl].reshape(48,48),0),keep=keep.astype(np.uint8),source=(il//n).astype(np.uint8),jh=ih,jl=il,**{a:v.reshape(48,48) for a,v in ev.items()})
     save(path.with_suffix('.json'),dict(image=x,role=role,condition=c,sha256=sha(path),low_parity=err,execution_backend='batched8_chunk2048',backend_sha256=sha(Path(__file__))))
     written+=1
    if start%80==0:log('SCORE_BATCHED',class_name=cls,seed=seed,completed=start+len(batch),pending=len(pending),batch=BATCH,chunk=CHUNK)
   del th,tl,bh,bl,vb;torch.cuda.empty_cache()
 save(OUT/'prediction_receipt.json',dict(status='COMPLETE',records=13320,reused_original_records=skipped,batched_records=written,batched_seconds=time.time()-t,backend_sha256=sha(Path(__file__)),batch_preflight_sha256=sha(OUT/'batch_preflight.json')))
if __name__=='__main__':globals()[sys.argv[1]]()
