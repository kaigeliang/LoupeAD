#!/usr/bin/env python3
"""Independent CPU audit of sealed M2AD logical pilot; never reads GT/masks.

Run only after qualification and producer seal exist. Requires numpy, scipy,
and opencv for normal-calibration map maxima; imports no producer/helper/model.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def require(b,msg):
 if not b:raise ValueError(msg)
def top(grid):
 v=np.asarray(grid).ravel();n=max(1,int(v.size*.01));return float(np.mean(np.partition(v,v.size-n)[-n:]))
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',required=True,type=Path);ap.add_argument('--out',required=True,type=Path);ap.add_argument('--expected-protocol-sha');ap.add_argument('--producer',type=Path);args=ap.parse_args();R=args.run
 require(not args.out.exists(),'Refuse receipt overwrite');start=time.monotonic();p=read(R/'protocol.json');require(p['status']=='FROZEN','Runtime protocol not frozen')
 if args.expected_protocol_sha:require(sha(R/'protocol.json')==args.expected_protocol_sha,'Expected protocol identity')
 if args.producer:
  require(sha(args.producer)==p['runner_sha256'],'Producer source hash')
  for name,key in [('pnq_visa_proxy.py','math_helper_sha256'),('evaluate_bnm.py','evaluation_helper_sha256')]:require(sha(args.producer.with_name(name))==p[key],'Producer helper hash '+name)
 seal=read(R/'prediction_seal.json');require(seal['gt_masks_decoded']==0,'GT was decoded before seal')
 for f,h in seal['files'].items():require(sha(R/f)==h,'Seal mismatch '+f)
 require(seal['runner_sha256']==p['runner_sha256'],'Seal producer identity')
 c=read(R/'cohort.json');require(sha(R/'cohort.json')==p['cohort_sha256'],'Cohort hash');roles=c['roles'];require({k:len(v) for k,v in roles.items()}==dict(reference=4,fit=10,cal=8,query=16),'Role counts');require(len(set(sum(roles.values(),[])))==38,'Role overlap')
 ledger=[json.loads(x) for x in (R/'forward_ledger.jsonl').read_text().splitlines()];require(len(ledger)==376 and [x['n'] for x in ledger]==list(range(1,377)),'376-forward contiguous ledger');require(sum(x['reason'].startswith('api_parity|') for x in ledger)==4,'4 parity forwards')
 execution=read(R/'execution.json');require(execution['forwards']==376 and execution['gt_masks_decoded']==0 and execution['training_updates']==0,'Execution counts')
 fm=read(R/'feature_manifest.json');require(len(fm)==372 and len(set(r['reason'] for r in fm))==372 and len(set(r['file'] for r in fm))==372,'372 unique feature records');features={r['reason']:r for r in fm};require({x['reason'] for x in ledger if not x['reason'].startswith('api_parity|')}==set(features),'Ledger-feature mapping')
 def feature(key):
  r=features[key];require(sha(R/'features'/r['file'])==r['sha256'],'Feature identity '+key);v=np.load(R/'features'/r['file'])['deep'];require(v.shape==(1024,384) and np.isfinite(v).all(),'Feature shape/finite');require(np.max(abs(np.einsum('ij,ij->i',v,v)-1))<1e-5,'Feature L2 normalization');return v
 clean=[];blocks=[]
 for ref in c['references']:
  for angle in range(8):
   value=feature('reference|'+ref['image']+'|'+str(angle));blocks.append(value)
   if angle==0:clean.append(value)
 bank=np.load(R/'bank.npz')['deep'];require(np.array_equal(bank,np.concatenate(blocks)),'Reference bank construction');B=np.load(R/'bases.npz');require(np.array_equal(B['reference'],np.stack(clean)),'Reference basis fit source')
 x=np.stack([np.stack([feature(g+'/A000_I'+light+'.png') for light in p['lights']]) for g in roles['fit']]);require(np.array_equal(x,B['fit']),'Fit tensor source mapping');require(x.shape==(10,10,1024,384),'Fit dimensions');X=x.astype(np.float64);G,L,P,D=X.shape;flat=X.reshape(-1,D);Q=flat.T@flat;mean=flat.mean(0);cov_unpaired=Q/len(flat)-np.outer(mean,mean)
 # Independent second-moment subtraction identity; producer instead centers
 # each group first. Reuse identical first-moment budget for shuffled groups.
 def within_cov(values):
  means=values.mean(1).reshape(-1,D);return 2*(Q-L*(means.T@means))/((L-1)*G*P)
 cov_paired=within_cov(X);offsets=p['shuffle_offsets'];require(sorted(offsets)==list(range(10)),'Shuffle offsets permutation');shuffled=np.empty_like(X)
 for group in range(G):
  ids=[]
  for light in range(L):
   origin=(group+offsets[light])%G;ids.append(origin);shuffled[group,light]=X[origin,light]
  require(len(set(ids))==10,'Shuffle must mix all ten objects')
 for light in range(L):require(sorted((g+offsets[light])%G for g in range(G))==list(range(G)),'Shuffle per-light image budget')
 cov_shuffled=within_cov(shuffled)
 # Explicit all45 pair construction on 32 fixed patch positions, not a
 # stochastic sample and not a claim of full explicit45 computation.
 ids=np.arange(0,P,32);direct=np.zeros((D,D));centered_direct=np.zeros((D,D))
 for group in X:
  for i in range(L):
   for j in range(i):
    delta=group[i,ids]-group[j,ids];direct+=delta.T@delta
  local=group[:,ids]-group[:,ids].mean(0);v=local.reshape(-1,D);centered_direct+=v.T@v*2/(L-1)
 direct/=G*(L*(L-1)//2)*len(ids);centered_direct/=G*len(ids);pair45_error=float(np.max(np.abs(direct-centered_direct)));require(pair45_error<1e-11,'Explicit45 subset identity')
 normal=np.concatenate(clean).astype(float);ref_cov=normal.T@normal/len(normal)-np.outer(normal.mean(0),normal.mean(0));covariances=dict(reference_pca=ref_cov,unpaired_cov=cov_unpaired,paired_cov=cov_paired,shuffled_cov=cov_shuffled);rank=p['rank'];basis_error=0.;cov_error=0.
 for arm,cov in covariances.items():
  u=B[arm];require(u.shape==(D,rank) and np.max(abs(u.T@u-np.eye(rank)))<1e-10,'Orthonormal '+arm);w=np.linalg.eigvalsh(cov);actual=np.linalg.eigvalsh(u.T@cov@u);e=float(np.max(abs(actual-w[-rank:])));basis_error=max(basis_error,e);require(e<1e-9,'Leading eigenspace '+arm);require(np.max(abs(cov@u-u@(u.T@cov@u)))<1e-9,'Invariant eigenspace '+arm);require(np.max(abs(B[arm+'_eigenvalues']-w[::-1]))<1e-9,'Eigenvalues '+arm)
  if arm in ('paired_cov','shuffled_cov'):
   e=float(np.max(abs(cov-B[arm+'_covariance'])));cov_error=max(cov_error,e);require(e<1e-9,'Saved covariance '+arm)
 del X,flat,shuffled,Q
 records=read(R/'predictions/manifest.json');cohort_rows={r['image']:r for r in c['samples'] if r['role'] in ('cal','query')};require(set(cohort_rows)=={r['image'] for r in records},'Prediction-cohort image mapping')
 for rec in records:
  original=cohort_rows[rec['image']]
  for field in ('id','image','group','light','view','label','mask','mask_sha256','image_sha256','role','official_split'):require(rec[field]==original[field],'Prediction-cohort metadata '+field)
 require(len(records)==240,'80cal+160query predictions');require(len(set(r['image'] for r in records))==240,'Prediction image uniqueness');require(sum(r['role']=='cal' for r in records)==80 and sum(r['role']=='query' for r in records)==160,'Prediction roles');arms=['baseline','reference_pca','unpaired_cov','paired_cov','shuffled_cov'];thresholds=read(R/'thresholds.json');cal_images={};cal_pixels={};score_error=0.;projection_error=0.;bank64=bank.astype(float);bnorm=np.einsum('ij,ij->i',bank64,bank64);fullbank_cases=[]
 # Four deterministic records: first/last cal plus first query each label.
 cal_sorted=sorted((r for r in records if r['role']=='cal'),key=lambda r:r['image']);chosen={cal_sorted[0]['image'],cal_sorted[-1]['image']}
 for lab in (0,1):chosen.add(min(r['image'] for r in records if r['role']=='query' and r['label']==lab))
 for rec in records:
  path=R/'predictions'/rec['file'];require(sha(path)==rec['sha256'],'Prediction hash');z=np.load(path);q=feature(rec['image']);keep=z['keep'];require(keep.shape==(1024,) and keep.dtype==bool and keep.any(),'Keep mask shape');indices=z['nn_indices'];require(indices.shape==(int(keep.sum()),) and (indices>=0).all() and (indices<len(bank)).all(),'NN indices');d=q[keep].astype(float)-bank64[indices];base=np.einsum('ij,ij->i',d,d)/2;grids=z['grid_scores'];e=float(np.max(abs(grids[0].ravel()[keep]-base)));projection_error=max(projection_error,e);require(e<2e-6,'Baseline FP64 residual score');require(np.all(grids[:,~keep.reshape(32,32)]==0),'Outside-mask scores')
  energy=2*base
  for a,arm in enumerate(arms[1:],1):
   u=B[arm];v=d@u;remaining=np.einsum('ij,ij->i',d,d)-np.einsum('ij,ij->i',v,v);score=remaining/2;e=float(np.max(abs(grids[a].ravel()[keep]-score)));projection_error=max(projection_error,e);require(e<1e-10,'Projection score '+arm);obs=z['observability'][a-1].ravel()[keep];valid=energy>1e-12;require(np.all(~np.isfinite(obs[~valid])),'Zero residual O validity');require(np.max(abs(obs[valid]-remaining[valid]/energy[valid]),initial=0)<1e-9,'Observability '+arm)
  computed=[top(g) for g in grids];e=float(np.max(abs(computed-z['image_scores'])));score_error=max(score_error,e);require(e<1e-12,'Image aggregation')
  if rec['image'] in chosen:
   kept=np.flatnonzero(keep);picked=kept[np.linspace(0,len(kept)-1,4,dtype=int)]
   for token in picked:
    v=q[token].astype(float);distance=bnorm+np.dot(v,v)-2*(bank64@v);best=int(np.argmin(distance));actual_i=int(indices[np.searchsorted(kept,token)]);gap=float(distance[actual_i]-distance[best]);require(gap<2e-6,'Fullbank NN score gap');fullbank_cases.append({'image':rec['image'],'token':int(token),'nn_score_gap':gap})
  if rec['role']=='cal':
   import cv2
   from scipy.ndimage import gaussian_filter
   require(tuple(z['native_hw'])==(1024,1024),'Cal native geometry');maxima=[float(gaussian_filter(cv2.resize(g.astype(float),(1024,1024),interpolation=cv2.INTER_LINEAR),sigma=4).max()) for g in grids];require(np.max(abs(np.array(maxima)-rec['native_max']))<1e-12,'Recorded native max');cal_images.setdefault(rec['group'],[]).append(computed);cal_pixels.setdefault(rec['group'],[]).append(maxima)
 require(set(cal_images)==set(roles['cal']),'Calibration group set');require(all(len(v)==10 for v in cal_images.values()),'Ten lighting states per cal group')
 im=np.stack([np.max(cal_images[g],axis=0) for g in roles['cal']]);px=np.stack([np.max(cal_pixels[g],axis=0) for g in roles['cal']]);imth=np.quantile(im,.95,axis=0,method='linear');pxth=np.quantile(px,.95,axis=0,method='linear');require(np.max(abs(imth-thresholds['image']))<1e-12 and np.max(abs(pxth-thresholds['pixel']))<1e-12,'Group-max q95 calibration')
 receipt={'schema_version':1,'status':'INDEPENDENT_SEALED_MECHANISM_ENGINEERING_PASS','checker_sha256':sha(__file__),'run':str(R),'protocol_sha256':sha(R/'protocol.json'),'cohort_sha256':sha(R/'cohort.json'),'prediction_seal_sha256':sha(R/'prediction_seal.json'),'forward_ledger_sha256':sha(R/'forward_ledger.jsonl'),'producer_sources_checked':args.producer is not None,'seal_files_checked':len(seal['files']),'ledger_forwards':len(ledger),'feature_records':len(fm),'prediction_records':len(records),'fit_tensor_shape':list(x.shape),'explicit45_subset_patch_positions':ids.tolist(),'explicit45_subset_max_error':pair45_error,'full_covariance_identity_max_error':cov_error,'basis_eigenvalue_max_error':basis_error,'full_projection_max_error':projection_error,'image_score_max_error':score_error,'fullbank_nn_token_checks':fullbank_cases,'normal_calibration_groups':len(cal_images),'mask_pixels_read':0,'test_rgb_pixels_read':0,'model_forwards':0,'seconds':time.monotonic()-start,'limitations':['Does not establish physical specimen independence or efficacy','No model/encoder rerun and no mask/GT access','Full covariance uses independent second-moment subtraction identity; explicit45 pairs computed only on32 fixed patch positions','NN globally checked on16 deterministic tokens; projection and score checked on every kept token','Uses same standard cv2/scipy primitive definitions for native normal calibration']}
 with args.out.open('x') as f:json.dump(receipt,f,indent=2);f.write('\n')
 print(json.dumps({'status':receipt['status'],'out':str(args.out),'checker_sha256':receipt['checker_sha256'],'receipt_sha256':sha(args.out),'seconds':receipt['seconds']}))
if __name__=='__main__':main()
