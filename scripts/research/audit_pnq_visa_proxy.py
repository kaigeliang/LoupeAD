import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
import argparse,json,hashlib,time,sys
from pathlib import Path
import numpy as np
parser=argparse.ArgumentParser();parser.add_argument('--run',required=True,type=Path);parser.add_argument('--out',required=True,type=Path);parser.add_argument('--evaluation',action='store_true');args=parser.parse_args();R=args.run;O=args.out
if O.exists():raise ValueError('Refusing to overwrite receipt')
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check(v,msg):
 if not v:raise ValueError(msg)
p=read(R/'protocol.json');seal=read(R/'prediction_seal.json');count=0;err=0.;start=time.monotonic()
for f,h in seal['files'].items():check(sha(R/f)==h,'seal '+f);count+=1
S=Path(p['source_run']);rows=read(R/'predictions/manifest.json');oldrows={r['file']:r for r in read(S/'predictions/manifest.json') if r['seed']==0}
check(sha(R.parent/'protocol.json')==sha(R/'protocol.json'),'protocol byte copy')
for f,h in p['parent_hashes'].items():check(sha(S/f)==h,'parent '+f)
source=R.parent/'source/scripts/research/pnq_visa_proxy.py';check(sha(source)==p['runner_sha256'],'runner')
helpers=R.parent/'source/scripts/research/evaluate_bnm.py';check(sha(helpers)==p['evaluator_helper_sha256'],'helper')
thresholds=read(R/'thresholds.json');calc={};nearzero=0
for cls in p['classes']:
 z=np.load(R/'bases'/f'{cls}.npz')
 cohort=read(S/'cohort.json');fm={r['reason']:r for r in read(S/'feature_manifest.json')};clean_parts=[]
 for name in cohort['references'][cls]['0']:
  f=fm['reference|'+name+'|0'];check(sha(S/f['file'])==f['sha256'],'source clean feature');clean_parts.append(np.load(S/f['file'])['deep'])
 check(len(clean_parts)==4,'K4 source budget');check(np.array_equal(np.concatenate(clean_parts),z['clean']),'clean from K4 source');check(np.array_equal(z['augmented'][:len(z['clean'])],z['clean']),'augmented clean prefix')
 offset=0
 for part in clean_parts:
  for transform in p['synthetic_transforms']:
   size=len(part);aug=z['augmented'][len(z['clean'])+offset:len(z['clean'])+offset+size];check(np.array_equal(aug-part,z['delta'][offset:offset+size]),'paired difference construction');offset+=size
 check(offset==len(z['delta']) and len(z['augmented'])==len(z['clean'])+offset,'derived sample counts')
 X=z['delta'].astype(float);M=X.T@X/len(X);w,V=np.linalg.eigh(M);U=z['synthetic_pnq'];rank=p['rank'];
 check(np.max(np.abs(U.T@U-np.eye(rank)))<1e-10,'orthonormal');check(np.max(np.abs(M@U-U@(U.T@M@U)))<1e-10,'invariant');check(np.max(np.abs(np.linalg.eigvalsh(U.T@M@U)-w[-rank:]))<1e-10,'top eigenvalues');check(np.max(np.abs(z['synthetic_pnq_eigenvalues']-w[::-1]))<1e-10,'saved eigenvalues')
 for arm,key in [('clean_pca','clean'),('augmented_pca','augmented')]:
  x=z[key].astype(float);x-=x.mean(0);m=x.T@x/len(x);u=z[arm];expected=np.linalg.eigvalsh(m)[-rank:];check(np.max(np.abs(np.linalg.eigvalsh(u.T@m@u)-expected))<1e-10,'centered PCA '+arm)
 local=[r for r in rows if r['class_name']==cls];cal=[]
 for r in local:
  zz=np.load(R/'predictions'/r['file']);old=np.load(S/'predictions'/r['file']);check(np.array_equal(zz['grid_scores'][0],old['grid_scores'][0]),'baseline grid');grids=zz['grid_scores'];scores=[];check(abs(float(zz['image_scores'][0])-float(old['image_scores'][0]))<1e-12,'saved baseline image score')
  for grid in grids:
   a=np.sort(grid.ravel());k=max(1,int(a.size*.01));scores.append(float(np.mean(a[-k:])))
  e=np.max(np.abs(np.array(scores)-zz['image_scores']));err=max(err,float(e));check(e<1e-12,'top1 score')
  check(np.max(grids[1:]-grids[0])<1e-9,'contractivity');nearzero+=r['near_zero_residual']
  if r['role']=='cal':cal.append(scores)
 calc[cls]=np.quantile(cal,.95,axis=0,method='linear');check(np.max(np.abs(calc[cls]-thresholds[cls]['image']))<1e-12,'image cal')
 # Full-bank independent FP64 matching for 3 records x 4 deterministic kept tokens.
 bankrec=next(b for b in read(S/'bank_manifest.json') if b['class_name']==cls and b['seed']==0);bank=np.load(S/bankrec['file'])['deep'].astype(float);norm=np.sum(bank*bank,axis=1)
 chosen=[next(r for r in local if r['role']=='cal')]+[next(r for r in local if r['role']=='query' and r['label']==v) for v in (0,1)]
 for r in chosen:
  oldr=oldrows[r['file']];q=np.load(S/oldr['feature_file'])['deep'].astype(float);zz=np.load(R/'predictions'/r['file']);kept=np.flatnonzero(zz['keep']);ids=kept[np.linspace(0,len(kept)-1,4,dtype=int)]
  for i in ids:
   ds=norm+np.sum(q[i]*q[i])-2*(bank@q[i]);j=np.argmin(ds);d=q[i]-bank[j];raw=np.dot(d,d)/2;check(abs(raw-zz['grid_scores'][0].ravel()[i])<2e-6,'nearest baseline')
   for a,arm in enumerate(['clean_pca','augmented_pca','synthetic_pnq'],1):
    u=z[arm];score=(np.dot(d,d)-np.dot(d@u,d@u))/2;e=abs(score-zz['grid_scores'][a].ravel()[i]);err=max(err,e);check(e<2e-6,'projection '+arm)
if args.evaluation:
 metrics=read(R/'evaluation/metrics.json');lookup={(m['class_name'],m['arm']):m for m in metrics};pr=read(R/'evaluation/per_image.json')
 for cls in p['classes']:
  for a,arm in enumerate(['official','clean_pca','augmented_pca','synthetic_pnq']):
   group=[r for r in rows if r['class_name']==cls and r['role']=='query'];fp=fn=0
   for r in group:
    zz=np.load(R/'predictions'/r['file']);alarm=bool(zz['image_scores'][a]>thresholds[cls]['image'][a]);fp+=alarm and r['label']==0;fn+=(not alarm) and r['label']==1
   check(fp==lookup[cls,arm]['fp'] and fn==lookup[cls,arm]['fn'],'FP/FN '+cls+arm)
 fail=[]
 for cls in p['classes']:
  b,c=lookup[cls,'official'],lookup[cls,'synthetic_pnq']
  for k in ('fp','fn'):
   if c[k]>b[k]:fail.append(cls+': increased '+k)
  if c['pixel']['ap']<b['pixel']['ap']-.01:fail.append(cls+': Pixel AP loss >1pp')
  if c['aupro_030']<b['aupro_030']-.01:fail.append(cls+': AUPRO loss >1pp')
 total=lambda a,k:sum(lookup[c,a][k] for c in p['classes'])
 if total('synthetic_pnq','fp')>=total('official','fp'):fail.append('No reduction in FP')
 if sum(total('synthetic_pnq',k) for k in ('fp','fn'))>=sum(total('augmented_pca',k) for k in ('fp','fn')):fail.append('No fewer total errors than augmented PCA')
 check(fail==read(R/'evaluation/decision.json')['failed_gates'],'decision')
else:fail=None
report=dict(checker_sha256=sha(Path(__file__)),run=str(R),status='PASS',seal_files_checked=count,records=len(rows),basis_categories=2,independent_fullbank_tokens=24,max_numeric_error=err,near_zero_residual_tokens=nearzero,gt_pixels_read=0,evaluation_checked=args.evaluation,failed_gates=fail,seconds=time.monotonic()-start,limitations=['No encoder rerun','Pixel AP/AUPRO numbers not independently recomputed in this receipt','FP/FN uses frozen public labels, not mask pixels'])
O.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
