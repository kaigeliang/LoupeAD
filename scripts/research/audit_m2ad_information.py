#!/usr/bin/env python3
"""Independently recompute posthoc M2AD information summaries from sealed cache.

No producer imports, fitting, raw RGB reads, threshold changes, or forwards.
Requires an already GT-open, completed original run and completed posthoc audit.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
import argparse,hashlib,json,time
from pathlib import Path
from collections import defaultdict
import numpy as np
import cv2
from PIL import Image
ARMS=('reference_pca','unpaired_cov','paired_cov','shuffled_cov');EPS=1e-12

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def require(v,m):
 if not v:raise ValueError(m)
def statistics(raw,removed):
 raw=np.asarray(raw,float);removed=np.minimum(np.asarray(removed,float),raw);remaining=raw-removed;valid=raw>EPS
 require(np.isfinite(raw).all() and np.isfinite(removed).all() and (raw>=0).all() and (removed>=0).all(),'Invalid energy')
 return dict(tokens=raw.size,nonzero_tokens=int(valid.sum()),raw_energy_sum=float(raw.sum()),removed_energy_sum=float(removed.sum()),remaining_energy_sum=float(remaining.sum()),raw_energy_mean=float(np.mean(raw)) if raw.size else None,remaining_energy_mean=float(np.mean(remaining)) if raw.size else None,DL_mean=float(np.mean(removed[valid]/(raw[valid]+EPS))) if valid.any() else None,DR_mean=float(np.mean(np.sqrt(remaining[valid])/(np.sqrt(raw[valid])+EPS))) if valid.any() else None,energy_weighted_explained=float(removed.sum()/(raw.sum()+EPS)) if raw.sum()>EPS else None)
def mean(rows,key):
 vals=[r[key] for r in rows if r[key] is not None];return float(np.mean(vals)) if vals else None
def aggregate(rows):
 raw=sum(r['raw_energy_sum'] for r in rows);removed=sum(r['removed_energy_sum'] for r in rows);remaining=raw-removed;valid=raw>EPS
 return dict(observations=len(rows),tokens=sum(r['tokens'] for r in rows),nonzero_tokens=sum(r['nonzero_tokens'] for r in rows),nonempty_observations=sum(r['nonzero_tokens']>0 for r in rows),**{k:mean(rows,k) for k in ('raw_energy_mean','remaining_energy_mean','DL_mean','DR_mean')},raw_energy_sum=raw,removed_energy_sum=removed,remaining_energy_sum=remaining,energy_weighted_explained=removed/(raw+EPS) if valid else None,DR_energy_weighted=remaining/(raw+EPS) if valid else None,DR_norm_weighted=float(np.sqrt(remaining/(raw+EPS))) if valid else None)
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',required=True,type=Path);ap.add_argument('--analysis',required=True,type=Path);ap.add_argument('--protocol',required=True,type=Path);ap.add_argument('--producer',type=Path);ap.add_argument('--out',required=True,type=Path);args=ap.parse_args();start=time.monotonic();R=args.run;A=args.analysis;p=read(args.protocol);a=read(A/'receipt.json');require(not args.out.exists(),'Refuse overwrite');require(p['status']=='FROZEN_POSTHOC_CPU_ONLY','Posthoc protocol status');require(sha(args.protocol)==a['protocol_sha256'],'Posthoc protocol identity')
 if args.producer:require(sha(args.producer)==p['runner_sha256']==a['runner_sha256'],'Posthoc producer source')
 require(sha(R/'protocol.json')==p['parent_protocol_sha256'] and sha(R/'prediction_seal.json')==p['parent_prediction_seal_sha256'],'Parent protocol/seal identity');require(sha(R/'evaluation/decision.json')==p['parent_decision_sha256'] and read(R/'evaluation/decision.json')['status']=='NO_GO_FIXED_RECIPE','NO_GO remains frozen')
 require(sha(R/'bases.npz')==p['parent_bases_sha256'],'Explicit parent basis identity');require(p['epsilon']==EPS and p['bootstrap_draws']==2000,'Frozen epsilon/bootstrap definition')
 seal=read(R/'prediction_seal.json');require(seal['gt_masks_decoded']==0,'Original prediction seal')
 for name,h in seal['files'].items():require(sha(R/name)==h,'Original sealed input '+name)
 for name,h in a['output_sha256'].items():require(sha(A/name)==h,'Information output '+name)
 require(p['lights']==[f'{i:02d}' for i in range(1,11)],'Frozen light order');fm={r['reason']:r for r in read(R/'feature_manifest.json')};cohort=read(R/'cohort.json');manifest=read(R/'predictions/manifest.json');B=np.load(R/'bases.npz');U={k:B[k] for k in ARMS};require(all(u.shape==(384,8) and np.max(abs(u.T@u-np.eye(8)))<1e-10 for u in U.values()),'Frozen orthonormal rank8 bases');maxerr=0.;checks=0
 def compare(expected,actual,context):
  nonlocal maxerr,checks
  checks+=1
  if expected is None:require(actual is None,context+' expected NA');return
  require(actual is not None,context+' unexpected NA');e=abs(float(expected)-float(actual));maxerr=max(maxerr,e);require(e<=1e-9+1e-10*abs(float(expected)),context+' numeric mismatch')
 def compare_fields(expected,actual,context):
  for k,v in expected.items():compare(v,actual[k],context+'/'+k)
 def feature(name):
  f=fm[name];require(sha(R/'features'/f['file'])==f['sha256'],'Feature SHA');v=np.load(R/'features'/f['file'])['deep'].astype(float);require(v.shape==(1024,384),'Feature shape');return v
 saved_pairs={(r['role'],r['group'],r['arm'],r['light_a'],r['light_b']):r for r in read(A/'normal_pairs.json')};require(len(saved_pairs)==2880,'16group*45pairs*4arm');groups=defaultdict(list)
 # Direct delta@U rather than producer's (za@U)-(zb@U).
 for role in ('cal','query_normal'):
  names=cohort['roles']['cal'] if role=='cal' else sorted({r['group'] for r in manifest if r['role']=='query' and r['label']==0});require(len(names)==8 and not set(names)&set(cohort['roles']['fit']),'Held-out-from-basis normal groups')
  for g in names:
   x=np.stack([feature(g+'/A000_I'+l+'.png') for l in p['lights']])
   for first in range(10):
    for second in range(first):
     delta=x[first]-x[second];raw=np.einsum('ij,ij->i',delta,delta)
     for arm in ARMS:
      z=delta@U[arm];removed=np.einsum('ij,ij->i',z,z);require(np.max(removed-raw)<1e-10,'Normal energy contraction');v=statistics(raw,removed);key=(role,g,arm,f'{first+1:02d}',f'{second+1:02d}');compare_fields(v,saved_pairs[key],'normal pair');groups[role,g,arm].append(v)
 normal={};saved_normal={(r['role'],r['group'],r['arm']):r for r in read(A/'normal_groups.json')};require(len(saved_normal)==64,'Normal group record count')
 for key,rr in groups.items():
  v=aggregate(rr);v['NSC_mean']=v['DL_mean'];normal[key]=v;compare_fields(v,saved_normal[key],'normal group')
 saved_support=read(A/'gt_support.json');saved_residual={(r['id'],r['arm'],r['region']):r for r in read(A/'residual_regions.json')};require(len(saved_residual)==640,'80*4*2 residual records');bank=np.load(R/'bank.npz')['deep'].astype(float);root=Path(read(R/'protocol.json')['data_root']);masks={};leak=defaultdict(list);coarse_empty=excluded=0;ng=[r for r in manifest if r['role']=='query' and r['label']==1];require(len(ng)==80,'80 anomalous frames')
 for row in ng:
  path=root/row['mask'];require(sha(path)==row['mask_sha256'],'GT SHA')
  if row['mask'] not in masks:
   with Image.open(path) as im:mask=np.asarray(im)
   if mask.ndim==3:require(np.all(mask==mask[...,:1]),'Mask channels');mask=mask[...,0]
   masks[row['mask']]=mask>0
  mask=masks[row['mask']];reduced=cv2.resize(mask.astype(np.uint8),(448,448),interpolation=cv2.INTER_NEAREST);grid=np.array([[reduced[y*14:(y+1)*14,x*14:(x+1)*14].any() for x in range(32)] for y in range(32)]).ravel();z=np.load(R/'predictions'/row['file']);keep=z['keep'];gt=grid[keep];d=feature(row['image'])[keep]-bank[z['nn_indices']];raw=np.einsum('ij,ij->i',d,d);support=dict(gt_native_pixels=int(mask.sum()),gt_grid_cells=int(grid.sum()),gt_kept_cells=int(gt.sum()),kept_cells=int(keep.sum()),gt_grid_excluded_by_keep=int(grid.sum()-gt.sum()),gt_grid_kept_fraction=float(gt.sum()/grid.sum()) if grid.any() else None,native_GT_but_coarse_empty=bool(mask.any() and not grid.any()));compare_fields(support,saved_support[row['image']],'GT support');coarse_empty+=support['native_GT_but_coarse_empty'];excluded+=grid.any() and not gt.any()
  for arm in ARMS:
   projected=d@U[arm];removed=np.einsum('ij,ij->i',projected,projected);require(np.max(removed-raw)<1e-10,'Anomaly residual energy contraction')
   for region,indices in [('GT',gt),('outside_GT',~gt)]:
    v=statistics(raw[indices],removed[indices]);compare_fields(v,saved_residual[row['id'],arm,region],'residual region');leak[row['group'],arm,region].append(v)
 saved_leak={(r['group'],r['arm'],r['region']):r for r in read(A/'residual_groups.json')};require(len(saved_leak)==64,'8*4*2 residual groups');residual={}
 for key,rr in leak.items():residual[key]=aggregate(rr);compare_fields(residual[key],saved_leak[key],'residual group')
 summary=read(A/'summary.json');require(len(summary)==16,'Summary rows8NSC+8residual')
 for row in summary:
  arm=row['arm']
  if row['section']=='NSC':
   rr=[v for (role,g,a),v in normal.items() if role==row['role'] and a==arm];require(len(rr)==8,'NSC group set');v=dict(logical_groups=8,groups_with_energy=sum(r['energy_weighted_explained'] is not None for r in rr),NSC_token_ratio_macro=mean(rr,'NSC_mean') if all(r['NSC_mean'] is not None for r in rr) else None,NSC_group_energy_ratio_macro=mean(rr,'energy_weighted_explained') if all(r['energy_weighted_explained'] is not None for r in rr) else None,pooled_energy_ratio=sum(r['removed_energy_sum'] for r in rr)/(sum(r['raw_energy_sum'] for r in rr)+EPS) if sum(r['raw_energy_sum'] for r in rr)>EPS else None);compare_fields(v,row,'NSC summary')
   if 'groups_with_energy_support' in row:compare(sum(r['energy_weighted_explained'] is not None for r in rr),row['groups_with_energy_support'],'NSC support count')
  else:
   rr=[v for (g,a,reg),v in residual.items() if a==arm and reg==row['region']];v=dict(logical_groups=8,groups_with_support=sum(r['nonzero_tokens']>0 for r in rr),**{k:mean(rr,k) for k in ('DL_mean','DR_mean','raw_energy_mean','remaining_energy_mean','energy_weighted_explained','DR_energy_weighted','DR_norm_weighted')});compare_fields(v,row,'Residual summary')
 contrasts=read(A/'normal_contrasts.json');require(len(contrasts)==6,'Six paired normal contrasts');rng=np.random.default_rng(p['bootstrap_seed'])
 for role in ('cal','query_normal'):
  names=sorted({g for r,g,a in normal if r==role});draws=rng.integers(0,8,(2000,8))
  for control in ('reference_pca','unpaired_cov','shuffled_cov'):
   row=next(v for v in contrasts if v['role']==role and v['contrast']=='paired_cov - '+control);values=[(normal[role,g,'paired_cov']['energy_weighted_explained'],normal[role,g,control]['energy_weighted_explained']) for g in names]
   if any(a is None or b is None for a,b in values):require(row['logical_group_resampling_95'] is None,'Undefined contrast bootstrap')
   else:
    delta=np.array([a-b for a,b in values]);compare(delta.mean(),row['mean'],'Contrast mean');expected=np.quantile(delta[draws].mean(axis=1),[.025,.975]);require(np.max(abs(expected-row['logical_group_resampling_95']))<1e-9,'Group bootstrap CI')
 require(a['scientific_decision_unchanged']=='NO_GO_FIXED_RECIPE' and all(a[k]==0 for k in ('new_features','model_forwards','gpu_calls','training_updates','basis_fits','threshold_changes')),'No new fit/features/prediction or GO');require(coarse_empty==a['native_GT_but_coarse_empty_frames'] and excluded==a['coarse_GT_fully_excluded_frames'],'Receipt support counts')
 receipt=dict(status='INDEPENDENT_POSTHOC_INFORMATION_AUDIT_PASS',checker_sha256=sha(__file__),producer_receipt_sha256=sha(A/'receipt.json'),parent_seal_sha256=sha(R/'prediction_seal.json'),protocol_sha256=sha(args.protocol),normal_pair_arm_records=len(saved_pairs),normal_group_records=len(normal),anomaly_frame_region_arm_records=len(saved_residual),anomaly_group_region_arm_records=len(residual),scalar_checks=checks,max_absolute_numeric_error=maxerr,unique_mask_files_read=len(masks),new_raw_RGB_reads=0,new_features=0,model_forwards=0,basis_fits=0,threshold_changes=0,native_GT_but_coarse_empty_frames=coarse_empty,coarse_GT_fully_excluded_frames=int(excluded),bootstrap_contrasts=6,bootstrap_draws=2000,scientific_decision_unchanged='NO_GO_FIXED_RECIPE',seconds=time.monotonic()-start,limitations=['Posthoc on previously exposed logical directories; not physical independent confirmation','DL is residual energy removal in labelled/outside-labelled cells, not causal defect loss','Shared standard cv2 resize primitive; independent per-cell GT coarsening and energy computations','No bootstrap interval for anomaly DL/DR is claimed'])
 with args.out.open('x') as f:json.dump(receipt,f,indent=2);f.write('\n')
 print(json.dumps({'status':receipt['status'],'out':str(args.out),'checker_sha256':receipt['checker_sha256'],'receipt_sha256':sha(args.out),'scalar_checks':checks,'max_absolute_numeric_error':maxerr}))
if __name__=='__main__':main()
