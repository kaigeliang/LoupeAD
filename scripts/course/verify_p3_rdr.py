"""Independent float64 NN / response oracle, source fit and full integrity checks."""
import os
os.environ['OPENBLAS_NUM_THREADS']='4';os.environ['OMP_NUM_THREADS']='4'
import sys,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from research.course.common import read,save,sha,MANIFEST
from research.course.p3_af import SEEDS,seed_for
from scripts.course.run_p3_rdr import OUT,WORK,check,raw_path,lowpath,highpath,gzread
from scripts.course import run_p3_af as af

def norm(path):
 with np.load(path) as z:x=z['features'].astype(np.float64)
 return x/np.linalg.norm(x,axis=1,keepdims=True)
def main():
 check();af.check();assert check()['normal_groups']==read(af.SPLIT)['classes'];m=read(MANIFEST);oracle=[];fits=read(OUT/'normal_fits.json');source_errors=[]
 for cls,s in m['classes'].items():
  image=s['test'][0];h=norm(highpath(image));l=norm(lowpath(image));points=[47,777,1200,2000]
  for seed in SEEDS:
   bh=np.concatenate([norm(highpath(x,angle=a)) for x in s['references'][str(seed)]['4'] for a in range(0,360,45)])
   bl=np.concatenate([norm(lowpath(x,angle=a)) for x in s['references'][str(seed)]['4'] for a in range(0,360,45)])
   n=len(bl)//4;rng=np.random.default_rng(seed_for('rdr-permutation',cls,seed));perm=np.concatenate([rng.permutation(n)+i*n for i in range(4)])
   assert hashlib.sha256(perm.tobytes()).hexdigest()==read(WORK/'permutations'/cls/f'{seed}.json')['sha256']
   with np.load(raw_path(seed,cls,image,'clean')) as z:
    err=0;tie_equivalent=0
    for i in points:
     sh=bh@h[i];sl=bl@l[i];jh=int(sh.argmax());jl=int(sl.argmax());savedh=int(z['jh'][i]);savedl=int(z['jl'][i])
     assert sh[jh]-sh[savedh]<2e-6 and sl[jl]-sl[savedl]<2e-6
     tie_equivalent+=int(jh!=savedh or jl!=savedl)
     # At float32 ties, use the stored equally optimal correspondence to test response independently.
     vals=dict(R3=np.linalg.norm(h[i]-l[i]),R4=np.linalg.norm((h[i]-bh[savedh])-(l[i]-bl[savedl])),R5=np.linalg.norm((h[i]-l[i])-(bh[savedl]-bl[savedl])),R7=np.linalg.norm((h[i]-l[i])-(bh[perm[savedl]]-bl[perm[savedl]])))
     for a,v in vals.items():err=max(err,abs(v-float(z[a].ravel()[i])))
     expected=max(0,1-sh[savedh]) if z['keep'].ravel()[i] else 0;err=max(err,abs(expected-float(z['H'].ravel()[i])))
    assert err<2e-5,err
   for a in ['R6','R7']:
    global_values=[];groups=[[] for _ in range(4)]
    for x in check()['normal_groups'][cls]['normal_fit']:
     with np.load(raw_path(seed,cls,x,'clean')) as z:
      v=z['R5' if a=='R6' else a].ravel();k=z['keep'].ravel().astype(bool);source=z['source']
      global_values.append(float(np.median(v[k])))
      for j in range(4):
       values=v[k&(source==j)]
       if len(values):groups[j].append(float(np.median(values)))
    centers=[np.median(g) if len(g)>=10 else np.median(global_values) for g in groups]
    e=float(np.max(abs(np.array(centers)-fits[cls][str(seed)]['source'][a]['centers'])));assert e<1e-12;source_errors.append(e)
   oracle.append(dict(class_name=cls,seed=seed,points=4,NN_float32_tie_equivalent=tie_equivalent,max_response_error=err));print('ORACLE',cls,seed,flush=True)
   del bh,bl
 batch=read(OUT/'batch_preflight.json');assert batch['status']=='PASS' and batch['source_sha256']==sha(ROOT/'scripts/course/run_p3_rdr_batched.py');batched_records=0
 checked={}
 for name in ['input_inventory.json.gz','feature_inventory.json.gz','raw_inventory.json.gz']:
  inv=gzread(OUT/name)
  for i,(p,h) in enumerate(inv.items()):
   assert sha(ROOT/p)==h,p
   if name=='raw_inventory.json.gz':
    meta=read((ROOT/p).with_suffix('.json'))
    if 'execution_backend' in meta:assert meta['backend_sha256']==batch['source_sha256'];batched_records+=1
    with np.load(ROOT/p) as z:
     for a in ['H','R3','R4','R5','R7']:assert np.isfinite(z[a]).all(),(p,a)
   if i%2000==0:print(name,i,flush=True)
  checked[name]=len(inv)
 oldinv=gzread(af.OUT/'raw_inventory.json.gz')
 for p,h in oldinv.items():assert sha(ROOT/p)==h,p
 oldreceipt=read(af.OUT/'score_receipt.json')
 for name,field in [('scores.json.gz','scores_sha256'),('normal_fits.json','fits_sha256'),('thresholds.json','thresholds_sha256'),('raw_inventory.json.gz','raw_inventory_sha256')]:assert sha(af.OUT/name)==oldreceipt[field]
 receipt=read(OUT/'score_receipt.json')
 for n,k in [('scores.json.gz','scores_sha256'),('normal_fits.json','fits_sha256'),('thresholds.json','thresholds_sha256')]:assert sha(OUT/n)==receipt[k]
 cleanmaps=0
 for cls,s in m['classes'].items():
  for seed in SEEDS:
   for x in s['calibration']+s['test']:
    p,meta=af.old_prediction(f'ad_common448_k4_s{seed}',cls,x);assert sha(p)==meta['map_sha256'];cleanmaps+=1
 assert batched_records==read(OUT/'prediction_receipt.json')['batched_records']
 save(OUT/'independent_verification.json',dict(status='PASS',batched_records=batched_records,batch_normal_NN_points=663552,batch_max_distance_error=max(r['max_distance_error'] for r in batch['rows']),source_sha256=sha(Path(__file__)),oracles=oracle,NN_points=72,source_center_max_error=max(source_errors),files_checked=checked,old_raw_files=len(oldinv),old_clean_maps=cleanmaps,scope='float64 oracle spots; all raw finite and all input/feature/raw hashes; normal centers recomputed; source and frozen score seals'))
if __name__=='__main__':main()
