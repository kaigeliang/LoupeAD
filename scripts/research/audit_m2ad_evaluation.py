#!/usr/bin/env python3
"""Independent sealed M2AD logical-group evaluation audit; requires --gt-open.

No model imports/forwards or threshold selection. Run only after the parent
confirms GT access and producer evaluation files exist. Uses shared cv2/scipy
render primitives, independently recomputes metric/count/bootstrap logic.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from scipy.ndimage import gaussian_filter,label
ARMS=['baseline','reference_pca','unpaired_cov','paired_cov','shuffled_cov']
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def require(b,m):
 if not b:raise ValueError(m)
def exact(y,s):
 y=np.asarray(y,dtype=bool);s=np.asarray(s,float);pos=s[y];neg=s[~y];require(len(pos)>0 and len(neg)>0,'Two labels needed');auc=np.mean((pos[:,None]>neg[None,:])+.5*(pos[:,None]==neg[None,:]));ap=0.
 for value in np.unique(pos):
  selected=s>=value;ap+=np.sum(pos==value)*np.mean(y[selected])/len(pos)
 return float(auc),float(ap)
def pixel_metrics(hp,hn):
 tp=np.cumsum(hp[::-1],dtype=float);fp=np.cumsum(hn[::-1],dtype=float);rec=tp/tp[-1];pr=np.divide(tp,tp+fp,out=np.zeros_like(tp),where=tp+fp>0);auc=np.trapz(np.r_[0,rec],np.r_[0,fp/fp[-1]]);ap=np.sum(np.diff(np.r_[0,rec])*pr);return float(auc),float(ap)
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',required=True,type=Path);ap.add_argument('--out',required=True,type=Path);ap.add_argument('--gt-open',action='store_true');ap.add_argument('--expected-protocol-sha');args=ap.parse_args();R=args.run;start=time.monotonic();require(args.gt_open,'GT opening must be explicitly enabled after seal');require(not args.out.exists(),'Refuse receipt overwrite');p=read(R/'protocol.json')
 if args.expected_protocol_sha:require(sha(R/'protocol.json')==args.expected_protocol_sha,'Protocol identity')
 seal=read(R/'prediction_seal.json');require(seal['gt_masks_decoded']==0,'Unsealed GT access')
 for f,h in seal['files'].items():require(sha(R/f)==h,'Seal '+f)
 rows=[r for r in read(R/'predictions/manifest.json') if r['role']=='query'];require(len(rows)==160,'Query160');th=read(R/'thresholds.json');metrics={r['arm']:r for r in read(R/'evaluation/metrics.json')};saved_per={(r['id'],r['arm']):r for r in read(R/'evaluation/per_image.json')};saved_components={(r['group'],r['light'],r['component'],r['arm']):r for r in read(R/'evaluation/components.json')};saved_groups={(r['group'],r['arm']):r for r in read(R/'evaluation/groups.json')};root=Path(p['data_root']);H=np.zeros((5,2,131072),np.int64);P=np.zeros((5,131072));total_regions=0;observed={};components={};masks={};maskhash={};checks=0;maxerr=0.;queried_masks=set()
 def compare(a,b,name,tol=1e-10):
  nonlocal checks,maxerr
  e=abs(float(a)-float(b));checks+=1;maxerr=max(maxerr,e);require(e<=tol,name)
 for row in rows:
  z=np.load(R/'predictions'/row['file']);hw=tuple(map(int,z['native_hw']));require(hw==(1024,1024),'Square native input')
  if row['label']:
   key=row['mask'];path=root/key;require(sha(path)==row['mask_sha256'],'GT byte identity');queried_masks.add(key)
   if key not in masks:
    with Image.open(path) as im:values=np.asarray(im)
    if values.ndim==3:require(np.all(values==values[...,:1]),'GT RGB channels differ');values=values[...,0]
    masks[key]=values>0
   mask=masks[key];require(mask.shape==hw and mask.any(),'GT shape/nonempty')
   if row['group'] in maskhash:require(maskhash[row['group']]==row['mask_sha256'],'Shared-view mask identity')
   maskhash[row['group']]=row['mask_sha256']
  else:mask=np.zeros(hw,bool)
  cc,n=label(mask,structure=np.ones((3,3)));total_regions+=n;small=cv2.resize(mask.astype(np.uint8),(448,448),interpolation=cv2.INTER_NEAREST);cells=np.array([[small[y*14:(y+1)*14,x*14:(x+1)*14].any() for x in range(32)] for y in range(32)]);keep=z['keep'].reshape(32,32)
  for a,arm in enumerate(ARMS):
   s=float(z['image_scores'][a]);alarm=s>th['image'][a];saved=saved_per[row['id'],arm];compare(saved['score'],s,'Image score',1e-12);require(saved['alarm']==alarm and saved['group']==row['group'] and saved['light']==row['light'] and saved['label']==row['label'],'Per-image metadata/alarm');observed[row['id'],arm]=dict(group=row['group'],light=row['light'],label=row['label'],score=s,alarm=alarm)
   if a:
    obs=z['observability'][a-1];valid=cells&keep&np.isfinite(obs);ret=float(np.sqrt(obs[valid]).mean()) if valid.any() else None;require((ret is None)==(saved['gt_energy_retention'] is None),'Retention nullability')
    if ret is not None:compare(saved['gt_energy_retention'],ret,'Retention',1e-12)
   native=gaussian_filter(cv2.resize(z['grid_scores'][a].astype(float),(1024,1024),interpolation=cv2.INTER_LINEAR),4);require(np.isfinite(native).all() and native.min()>=0 and native.max()<=2,'Pixel score domain');bins=np.minimum(np.floor(native*65536).astype(np.int64),131071);H[a,0]+=np.bincount(bins[mask],minlength=131072);H[a,1]+=np.bincount(bins[~mask],minlength=131072)
   for rid in range(1,n+1):
    selection=cc==rid;area=int(selection.sum());P[a]+=np.bincount(bins[selection],minlength=131072)/area;coverage=float((native[selection]>th['pixel'][a]).mean());hit=coverage>=.1;small_flag=area<=int(np.prod(hw)*.001);c=saved_components[row['group'],row['light'],rid,arm];compare(c['coverage'],coverage,'Region coverage',1e-12);require(c['pixels']==area and c['small']==small_flag and c['hit']==hit and c['joint_hit']==(hit and alarm),'Component stats');components.setdefault((row['group'],rid,arm),[]).append(dict(hit=hit,joint=hit and alarm,small=small_flag))
 groups={};newmetrics={}
 for a,arm in enumerate(ARMS):
  frames=[v for (key,m),v in observed.items() if m==arm];local=[]
  for group in sorted({v['group'] for v in frames}):
   f=[v for v in frames if v['group']==group];require(len(f)==10 and len({v['light'] for v in f})==10,'Ten unique group lights');v=dict(label=f[0]['label'],score=max(r['score'] for r in f),any_alarm=any(r['alarm'] for r in f),any_miss=any(not r['alarm'] for r in f),zero_alarm=not any(r['alarm'] for r in f),frame_fp=sum(r['alarm'] and not r['label'] for r in f),frame_fn=sum(not r['alarm'] and r['label'] for r in f));groups[group,arm]=v;old=saved_groups[group,arm]
   for field in v:
    if field=='score':compare(v[field],old[field],'Group max score',1e-12)
    else:require(v[field]==old[field],'Group outcome '+field)
   local.append(v)
  mm=dict(fp=sum(v['frame_fp'] for v in local),fn=sum(v['frame_fn'] for v in local),normal_any_alarm_groups=sum(v['any_alarm'] for v in local if v['label']==0),anomaly_any_miss_groups=sum(v['any_miss'] for v in local if v['label']==1),anomaly_zero_alarm_groups=sum(v['zero_alarm'] for v in local if v['label']==1));cs=[v for (g,r,m),v in components.items() if m==arm];require(all(len(v)==10 for v in cs),'Shared components have ten views of same lighting stack')
  mm.update(unique_logical_components=len(cs),component_any_light_hits=sum(any(r['hit'] for r in v) for v in cs),component_all_light_hits=sum(all(r['hit'] for r in v) for v in cs),component_joint_any_light_hits=sum(any(r['joint'] for r in v) for v in cs),small_unique_components=sum(v[0]['small'] for v in cs),small_any_light_hits=sum(v[0]['small'] and any(r['hit'] for r in v) for v in cs));newmetrics[arm]=mm
  for k,v in mm.items():require(v==metrics[arm][k],'Metric count '+arm+'/'+k)
  for name,y,s in [('image',[v['label'] for v in frames],[v['score'] for v in frames]),('group',[v['label'] for v in local],[v['score'] for v in local])]:
   auc,apv=exact(y,s);compare(metrics[arm][name]['auroc'],auc,'Exact AUC');compare(metrics[arm][name]['ap'],apv,'Exact AP')
  for key,hp,hn in [('pixel',H[a,0],H[a,1]),('pixel_coarse',H[a,0].reshape(-1,2).sum(1),H[a,1].reshape(-1,2).sum(1))]:
   auc,apv=pixel_metrics(hp,hn);compare(metrics[arm][key]['auroc'],auc,'Pixel AUC');compare(metrics[arm][key]['ap'],apv,'Pixel AP')
  fpr=np.r_[0,np.cumsum(H[a,1,::-1],dtype=float)/H[a,1].sum()];pro=np.r_[0,np.cumsum(P[a,::-1])/total_regions];j=np.searchsorted(fpr,.3);value=np.trapz(np.r_[pro[:j],np.interp(.3,fpr,pro)],np.r_[fpr[:j],.3])/.3;compare(metrics[arm]['aupro_030'],value,'AUPRO.30')
 # Independent paired resampling of complete logical-group outcome vectors.
 rng=np.random.default_rng(p['bootstrap_seed']);draws=np.zeros((2000,5,5))
 for lab in (0,1):
  ids=sorted(g for (g,m),v in groups.items() if m=='baseline' and v['label']==lab);selection=rng.integers(0,len(ids),size=(2000,len(ids)))
  for a,arm in enumerate(ARMS):
   vectors=np.asarray([[groups[g,arm]['frame_fp'],groups[g,arm]['frame_fn'],int(groups[g,arm]['any_alarm']) if lab==0 else 0,int(groups[g,arm]['any_miss']) if lab==1 else 0,int(groups[g,arm]['zero_alarm']) if lab==1 else 0] for g in ids]);draws[:,a]+=np.sum(vectors[selection],axis=1)
 boot=read(R/'evaluation/bootstrap.json');require(len(boot)==3,'Bootstrap comparison count')
 for old in boot:
  comparison=old['paired_minus'];delta=draws[:,ARMS.index('paired_cov')]-draws[:,ARMS.index(comparison)];expected=np.quantile(delta,[.025,.975],axis=0);e=float(np.max(abs(expected-old['conditional_logical_group_95'])));maxerr=max(maxerr,e);require(e<1e-12,'Bootstrap intervals')
 candidate=metrics['paired_cov'];base=metrics['baseline'];fail=[]
 for k in ('fp','fn','normal_any_alarm_groups','anomaly_any_miss_groups','anomaly_zero_alarm_groups'):
  if candidate[k]>base[k]:fail.append('increased '+k)
 for k in ('component_any_light_hits','component_all_light_hits','component_joint_any_light_hits'):
  if candidate[k]<base[k]:fail.append('reduced '+k)
 if candidate['pixel']['ap']<base['pixel']['ap']-.01:fail.append('Pixel AP loss >1pp')
 if candidate['aupro_030']<base['aupro_030']-.01:fail.append('AUPRO loss >1pp')
 for control in ('unpaired_cov','shuffled_cov'):
  if candidate['fp']+candidate['fn']>=metrics[control]['fp']+metrics[control]['fn']:fail.append('no fewer frame errors than '+control)
 if candidate['fp']>=base['fp']:fail.append('no baseline FP reduction')
 decision=read(R/'evaluation/decision.json');require(fail==decision['failed_gates'],'Decision gates');require(decision['status']==('NO_GO_FIXED_RECIPE' if fail else 'LOGICAL_DEVELOPMENT_SIGNAL_ONLY'),'Decision status')
 receipt=dict(schema_version=1,status='INDEPENDENT_LOGICAL_EVALUATION_AUDIT_PASS',checker_sha256=sha(__file__),run=str(R),protocol_sha256=sha(R/'protocol.json'),prediction_seal_sha256=sha(R/'prediction_seal.json'),evaluation_output_sha256={f.name:sha(f) for f in (R/'evaluation').iterdir() if f.is_file()},unique_gt_masks_read=len(queried_masks),query_frames=160,logical_query_groups=16,component_arm_light_records=len(saved_components),scalar_checks=checks,max_numeric_error=maxerr,bootstrap_draws=2000,bootstrap_comparisons=3,failed_gates=fail,scientific_status=decision['status'],model_forwards=0,seconds=time.monotonic()-start,limitations=['No encoder rerun or independent physical specimen confirmation','Shared view masks are labelled regions, not per-light physical visibility truth','Standard cv2/scipy map rendering primitives shared; metric/count/resampling code independently written','Pixel metrics audited at frozen131072bins and65536 sensitivity, not exact continuous sorting'])
 with args.out.open('x') as f:json.dump(receipt,f,indent=2);f.write('\n')
 print(json.dumps({'status':receipt['status'],'out':str(args.out),'checker_sha256':receipt['checker_sha256'],'receipt_sha256':sha(args.out),'max_numeric_error':maxerr,'scientific_status':decision['status']}))
if __name__=='__main__':main()
