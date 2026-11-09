#!/usr/bin/env python3
"""CPU-only post-hoc NSC and GT/outside-GT energy audit of a sealed M2AD run.

Reuses fixed features, rank8 bases and NN indices. No fitting, model imports,
threshold selection or new predictions. Run only on an already GT-open run.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='2'
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
ARMS=('reference_pca','unpaired_cov','paired_cov','shuffled_cov')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(p,value):
 with Path(p).open('x') as f:json.dump(value,f,indent=2,allow_nan=False)
def energy_summary(raw,removed,eps=1e-12):
 raw=np.asarray(raw,np.float64);removed=np.asarray(removed,np.float64)
 assert raw.shape==removed.shape and np.isfinite(raw).all() and np.isfinite(removed).all()
 assert (raw>=0).all() and (removed>=0).all() and (removed<=raw+1e-10).all()
 removed=np.minimum(removed,raw);remaining=raw-removed;valid=raw>eps
 return {'tokens':int(raw.size),'nonzero_tokens':int(valid.sum()),'raw_energy_sum':float(raw.sum()),'removed_energy_sum':float(removed.sum()),'remaining_energy_sum':float(remaining.sum()),'raw_energy_mean':float(raw.mean()) if raw.size else None,'remaining_energy_mean':float(remaining.mean()) if raw.size else None,'DL_mean':float(np.mean(removed[valid]/(raw[valid]+eps))) if valid.any() else None,'DR_mean':float(np.mean(np.sqrt(remaining[valid])/(np.sqrt(raw[valid])+eps))) if valid.any() else None,'energy_weighted_explained':float(removed.sum()/(raw.sum()+eps)) if raw.sum()>eps else None}
def normal_pairs(x,bases,group,role):
 x=np.asarray(x,np.float64);assert x.shape[0]==10
 projected={arm:x@bases[arm] for arm in ARMS};rows=[]
 for a in range(10):
  for b in range(a):
   raw=np.sum((x[a]-x[b])**2,axis=1)
   for arm in ARMS:
    removed=np.sum((projected[arm][a]-projected[arm][b])**2,axis=1)
    rows.append(dict(group=group,role=role,arm=arm,light_a=f'{a+1:02d}',light_b=f'{b+1:02d}',**energy_summary(raw,removed)))
 return rows
def average(rows,key):
 values=[r[key] for r in rows if r[key] is not None]
 return float(np.mean(values)) if values else None
def group_summary(rows,keys,unit):
 grouped={}
 for row in rows:grouped.setdefault(tuple(row[k] for k in keys),[]).append(row)
 out=[]
 for values,rr in sorted(grouped.items()):
  item=dict(zip(keys,values));item.update(observations=len(rr),tokens=sum(r['tokens'] for r in rr),nonzero_tokens=sum(r['nonzero_tokens'] for r in rr),nonempty_observations=sum(r['nonzero_tokens']>0 for r in rr))
  for key in ('raw_energy_mean','remaining_energy_mean','DL_mean','DR_mean'):item[key]=average(rr,key)
  raw=sum(r['raw_energy_sum'] for r in rr);removed=sum(r['removed_energy_sum'] for r in rr)
  item.update(raw_energy_sum=raw,removed_energy_sum=removed,remaining_energy_sum=raw-removed,energy_weighted_explained=removed/(raw+1e-12) if raw>1e-12 else None,DR_energy_weighted=(raw-removed)/(raw+1e-12) if raw>1e-12 else None,DR_norm_weighted=float(np.sqrt((raw-removed)/(raw+1e-12))) if raw>1e-12 else None,unit=unit);out.append(item)
 return out
def contrast(groups,lookup,control,sample):
 valid=[g for g in groups if lookup[g,'paired_cov'] is not None and lookup[g,control] is not None]
 if len(valid)!=len(groups):return dict(status='UNDEFINED_ZERO_ENERGY_GROUP',logical_groups=len(groups),supported_logical_groups=len(valid),mean=None,logical_group_resampling_95=None)
 delta=np.array([lookup[g,'paired_cov']-lookup[g,control] for g in groups]);draws=delta[sample].mean(1)
 return dict(status='DEFINED',logical_groups=len(groups),supported_logical_groups=len(valid),mean=float(delta.mean()),logical_group_resampling_95=np.quantile(draws,[.025,.975]).tolist())
def main(protocol,run,out):
 start=time.monotonic();p=read(protocol);assert p['status']=='FROZEN_POSTHOC_CPU_ONLY' and sha(__file__)==p['runner_sha256']
 assert sha(run/'protocol.json')==p['parent_protocol_sha256'] and sha(run/'prediction_seal.json')==p['parent_prediction_seal_sha256']
 assert sha(run/'bases.npz')==p['parent_bases_sha256']
 assert sha(run/'evaluation/decision.json')==p['parent_decision_sha256'];assert read(run/'evaluation/decision.json')['status']=='NO_GO_FIXED_RECIPE'
 seal=read(run/'prediction_seal.json');assert seal['gt_masks_decoded']==0
 for name,digest in seal['files'].items():assert sha(run/name)==digest,name
 cohort=read(run/'cohort.json');manifest=read(run/'predictions/manifest.json');fm={r['reason']:r for r in read(run/'feature_manifest.json')};B=np.load(run/'bases.npz');bases={arm:B[arm] for arm in ARMS}
 for u in bases.values():assert u.shape==(384,8) and np.max(abs(u.T@u-np.eye(8)))<1e-10
 out.mkdir();save(out/'protocol.json',p)
 def feature(image):
  row=fm[image];assert sha(run/'features'/row['file'])==row['sha256'];z=np.load(run/'features'/row['file'])['deep'];assert z.shape==(1024,384);return z
 normal=[]
 for role in ('cal','query_normal'):
  groups=cohort['roles']['cal'] if role=='cal' else sorted({r['group'] for r in manifest if r['role']=='query' and r['label']==0})
  assert len(groups)==8 and not set(groups)&set(cohort['roles']['fit'])
  for group in groups:
   stack=np.stack([feature(group+'/A000_I'+light+'.png') for light in p['lights']]);normal.extend(normal_pairs(stack,bases,group,role))
 save(out/'normal_pairs.json',normal);normal_groups=group_summary(normal,('role','group','arm'),'45 correlated light pairs; all1024 tokens; macro pair means then logical group means')
 for row in normal_groups:row['NSC_mean']=row['DL_mean']
 save(out/'normal_groups.json',normal_groups)
 import cv2
 cv2.setNumThreads(2);cv2.ocl.setUseOpenCL(False)
 from PIL import Image
 root=Path(read(run/'protocol.json')['data_root']);bank=np.load(run/'bank.npz')['deep'];leak=[];masks={};mask_counts={};ng=[r for r in manifest if r['role']=='query' and r['label']==1];assert len(ng)==80
 for row in ng:
  assert sha(root/row['mask'])==row['mask_sha256']
  if row['mask'] not in masks:
   with Image.open(root/row['mask']) as im:mask=np.asarray(im)
   if mask.ndim==3:assert np.all(mask==mask[...,:1]);mask=mask[...,0]
   assert mask.shape==(1024,1024);masks[row['mask']]=mask>0
  mask=masks[row['mask']];gt=cv2.resize(mask.astype(np.uint8),(448,448),interpolation=cv2.INTER_NEAREST).reshape(32,14,32,14).max(axis=(1,3)).ravel()>0
  z=np.load(run/'predictions'/row['file']);keep=z['keep'];d=feature(row['image'])[keep].astype(float)-bank[z['nn_indices']].astype(float);raw=np.sum(d*d,axis=1);selected_gt=gt[keep]
  mask_counts[row['image']]={'gt_native_pixels':int(mask.sum()),'gt_grid_cells':int(gt.sum()),'gt_kept_cells':int(selected_gt.sum()),'kept_cells':int(keep.sum()),'gt_grid_excluded_by_keep':int(gt.sum()-selected_gt.sum()),'gt_grid_kept_fraction':float(selected_gt.sum()/gt.sum()) if gt.any() else None,'native_GT_but_coarse_empty':bool(mask.any() and not gt.any())}
  for arm,u in bases.items():
   removed=np.sum((d@u)**2,axis=1);remaining=np.sum((d-(d@u)@u.T)**2,axis=1);assert np.max(abs(raw-removed-remaining))<1e-10
   for region,selection in (('GT',selected_gt),('outside_GT',~selected_gt)):
    leak.append(dict(id=row['id'],group=row['group'],light=row['light'],arm=arm,region=region,**energy_summary(raw[selection],removed[selection])))
 save(out/'residual_regions.json',leak);save(out/'gt_support.json',mask_counts)
 leak_groups=group_summary(leak,('group','arm','region'),'ten-light image means then logical group means; only original foreground-kept baseline NN tokens');save(out/'residual_groups.json',leak_groups)
 summaries=[]
 for role in ('cal','query_normal'):
  for arm in ARMS:
   rr=[r for r in normal_groups if r['role']==role and r['arm']==arm];assert len(rr)==8
   summaries.append(dict(section='NSC',role=role,arm=arm,logical_groups=8,groups_with_energy=sum(r['energy_weighted_explained'] is not None for r in rr),NSC_token_ratio_macro=average(rr,'NSC_mean') if all(r['NSC_mean'] is not None for r in rr) else None,NSC_group_energy_ratio_macro=average(rr,'energy_weighted_explained') if all(r['energy_weighted_explained'] is not None for r in rr) else None,pooled_energy_ratio=sum(r['removed_energy_sum'] for r in rr)/(sum(r['raw_energy_sum'] for r in rr)+1e-12) if sum(r['raw_energy_sum'] for r in rr)>1e-12 else None))
 for arm in ARMS:
  for region in ('GT','outside_GT'):
   rr=[r for r in leak_groups if r['arm']==arm and r['region']==region];assert len(rr)==8
   summaries.append(dict(section='residual',region=region,arm=arm,logical_groups=8,groups_with_support=sum(r['nonzero_tokens']>0 for r in rr),**{key:average(rr,key) for key in ('DL_mean','DR_mean','raw_energy_mean','remaining_energy_mean','energy_weighted_explained','DR_energy_weighted','DR_norm_weighted')}))
 save(out/'summary.json',summaries)
 rng=np.random.default_rng(p['bootstrap_seed']);intervals=[]
 for role in ('cal','query_normal'):
  groups=sorted({r['group'] for r in normal_groups if r['role']==role});sample=rng.integers(0,8,(2000,8))
  for control in ('reference_pca','unpaired_cov','shuffled_cov'):
   lookup={(r['group'],r['arm']):r['energy_weighted_explained'] for r in normal_groups if r['role']==role}
   intervals.append(dict(role=role,contrast='paired_cov - '+control,**contrast(groups,lookup,control,sample),estimand='mean of per-logical-group ratios of summed energies',note='posthoc descriptive logical-directory resampling; no physical independence or efficacy claim'))
 save(out/'normal_contrasts.json',intervals)
 save(out/'receipt.json',dict(status='COMPLETED_POSTHOC_INFORMATION_AUDIT',scientific_decision_unchanged='NO_GO_FIXED_RECIPE',runner_sha256=sha(__file__),protocol_sha256=sha(protocol),normal_logical_groups_per_role=8,normal_pair_arm_records=len(normal),anomaly_frame_region_arm_records=len(leak),unique_mask_files_read=len(masks),native_GT_but_coarse_empty_frames=sum(r['native_GT_but_coarse_empty'] for r in mask_counts.values()),coarse_GT_fully_excluded_frames=sum(r['gt_grid_cells']>0 and r['gt_kept_cells']==0 for r in mask_counts.values()),new_features=0,model_forwards=0,gpu_calls=0,training_updates=0,basis_fits=0,threshold_changes=0,seconds=time.monotonic()-start,output_sha256={f.name:sha(f) for f in out.iterdir() if f.is_file()}))
 print(json.dumps({'status':'COMPLETED_POSTHOC_INFORMATION_AUDIT','seconds':time.monotonic()-start,'summary':summaries}),flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--protocol',required=True,type=Path);ap.add_argument('--run',required=True,type=Path);ap.add_argument('--out',required=True,type=Path);a=ap.parse_args();main(a.protocol,a.run,a.out)
