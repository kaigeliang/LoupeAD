"""Independent CPU spot oracle and full source/output integrity verification."""
import os
os.environ['OPENBLAS_NUM_THREADS']='4';os.environ['OMP_NUM_THREADS']='4'
import sys,gzip,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from research.course.common import read,save,sha,MANIFEST
from research.course.p3_af import SEEDS,CONDITIONS
from scripts.course.run_p3_rhpm import OUT,WORK,check,raw_path,query_path,load_ref,gzread

def norm(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
def main():
 check();m=read(MANIFEST);oracle=[];errors=[]
 for cls,spec in m['classes'].items():
  image=spec['test'][0]
  with np.load(query_path(image,'clean')) as z:q=norm(z['features'].astype(np.float64));keep=z['keep'].astype(bool).ravel()
  for seed in SEEDS:
   path=raw_path(seed,cls,image,'clean')
   with np.load(path) as z:d=z['distance'];grid=z['C3'].copy();proj={a:z[a].copy() for a in ['C7','C8']}
   maxerr=0
   for r,source in enumerate(spec['references'][str(seed)]['4']):
    for state in range(9):
     bank=np.array(load_ref(source,state)).astype(np.float64)
     for i in [47,777]:
      expected=max(0.,1-float((bank@q[i]).max()));maxerr=max(maxerr,abs(expected-float(d[i,r,state])))
   assert maxerr<2e-5,maxerr
   audit=gzread(path.with_suffix('.audit.json.gz'));yy,xx=np.indices((32,32));blocks=((yy>=16)*2+(xx>=16)).ravel();states=np.array([.5,.7,.8,.9,1,1.1,1.2,1.3,1.5]);expected=np.zeros(1024)
   for k in range(4):
    pool=np.where(keep&(blocks!=k))[0];chosen=[]
    for r in range(4):
     if len(pool)<64:best=4
     else:
      losses={a:np.mean(sorted(float(d[i,r,a]) for i in pool)[:int(.75*len(pool))]) for a in range(1,8)}
      best=min([a for a in losses if losses[a]<=min(losses.values())+1e-12],key=lambda a:(abs(states[a]-1),states[a]))
     chosen.append(best)
    assert chosen==audit['C3'][k]['states']
    for i in np.where(blocks==k)[0]:expected[i]=min(d[i,r,chosen[r]] for r in range(4)) if keep[i] else 0
   assert np.max(abs(expected-grid.ravel()))<1e-7
   base=np.concatenate([np.array(load_ref(x,4)) for x in spec['references'][str(seed)]['4']]).astype(np.float64)
   with np.load(WORK/'bases'/cls/f'{seed}.npz') as z:
    for a,bname in [('C7','paired'),('C8','random')]:
     b=z[bname].astype(np.float64);qb=norm(q-(q@b)@b.T);bb=norm(base-(base@b)@b.T)
     for i in [47,777]:
      value=max(0.,1-float((bb@qb[i]).max())) if keep[i] else 0
      assert abs(value-float(proj[a].ravel()[i]))<2e-5
   oracle.append(dict(class_name=cls,seed=seed,NN_points=72,NN_max_error=maxerr,heldout_recomputed=True,projection_points=4))
   print('ORACLE',cls,seed,flush=True)
 inv=gzread(OUT/'raw_inventory.json.gz')
 for i,(name,h) in enumerate(inv.items()):
  assert sha(ROOT/name)==h,name
  p=ROOT/name;meta=read(p.with_suffix('.json'))
  with np.load(p) as z:
   for a in ['C'+str(n) for n in range(9)]:assert np.isfinite(z[a]).all(),(name,a)
   assert np.max(z['C1']-z['C0'])<=2e-5,name

  assert sha(p.with_name(p.stem+'_retained.npz'))==meta['retained_sha256']
  assert sha(p.with_suffix('.audit.json.gz'))==meta['audit_sha256']
  if i%1000==0:print('HASH',i,flush=True)
 from scripts.course import run_p3_af as af
 old_inv=gzread(af.OUT/'raw_inventory.json.gz')
 for name,h in old_inv.items():assert sha(ROOT/name)==h,name
 old_receipt=read(af.OUT/'score_receipt.json')
 assert sha(af.OUT/'scores.json.gz')==old_receipt['scores_sha256']
 clean_maps=0
 for cls,spec in m['classes'].items():
  for seed in SEEDS:
   for image in spec['calibration']+spec['test']:
    path,meta=af.old_prediction(f'ad_common448_k4_s{seed}',cls,image)
    assert sha(path)==meta['map_sha256'],str(path)
    clean_maps+=1
 inputs=gzread(OUT/'input_inventory.json.gz')
 for name,h in inputs.items():assert sha(ROOT/name)==h,name
 save(OUT/'independent_verification.json',dict(old_raw_files_rechecked=len(old_inv),old_clean_maps_rechecked=clean_maps,input_files_rechecked=len(inputs),status='PASS',raw_records=len(inv),files_verified=3*len(inv),oracles=oracle,NN_points=sum(r['NN_points'] for r in oracle),scope='independent float64 NN/projection spots and full region-state selection on fixed 18 queries; all raw/retained/audit hashes'))
if __name__=='__main__':main()
