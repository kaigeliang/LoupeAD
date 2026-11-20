"""Independent CPU audit; never imports the detector or executes an encoder."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse, ast, csv, hashlib, json, math, sys, time, traceback
from pathlib import Path
sys.dont_write_bytecode=True
import numpy as np
ARMS=['official','rotation4','shared_trim','shared_mean','union_patch','bank_mean','wrong_state','shared_single','rotation_score_mean','union_view_patch']
CONDS=['clean','dim','bright','rotate_plus','rotate_minus','blur','combined']
ANGLES={'rotate_plus':12.,'rotate_minus':-12.,'combined':12.}
CLASSES=['capsules','cashew']

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(p,a):
 with Path(p).open('x') as f:json.dump(a,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
def rows(p):
 with Path(p).open() as f:return list(csv.DictReader(f))
class Audit:
 def __init__(self,seconds):self.start=time.monotonic();self.seconds=seconds;self.checks=0;self.max_error=0.;self.bound={}
 def ok(self,b,msg):
  self.checks+=1
  if not bool(b):raise AssertionError(msg)
  if time.monotonic()-self.start>self.seconds:raise TimeoutError('audit CPU wall cap')
 def eq(self,a,b,msg,tol=1e-12):
  if isinstance(b,dict):
   self.ok(isinstance(a,dict) and set(a)==set(b),msg+' keys')
   for k in b:self.eq(a[k],b[k],msg+'/'+str(k),tol)
  elif isinstance(b,(list,tuple)):
   self.ok(isinstance(a,(list,tuple)) and len(a)==len(b),msg+' length')
   for i,v in enumerate(b):self.eq(a[i],v,msg+'/'+str(i),tol)
  elif isinstance(b,(float,np.floating)):
   e=abs(float(a)-float(b));self.max_error=max(self.max_error,e);self.ok(math.isfinite(float(a)) and math.isfinite(float(b)) and e<=tol,msg+' numeric')
  else:self.ok(a==b,msg)
 def pin(self,p,h=None):
  p=Path(p).resolve();v=sha(p)
  if h is not None:self.ok(v==h,'hash '+str(p))
  if str(p) in self.bound:self.ok(v==self.bound[str(p)],'changed input '+str(p))
  self.bound[str(p)]=v;return v
 def finish(self):
  for p,h in list(self.bound.items()):self.ok(sha(p)==h,'end identity '+p)

def reconstruct(v,keep):
 v=np.asarray(v);k=np.asarray(keep,bool).reshape(v.shape[2:]);assert v.shape[:2]==(4,9) and k.any() and np.isfinite(v).all()
 d=np.add.reduce(v.astype(np.float64),axis=0)/4
 n=max(1,math.floor(.8*int(k.sum())))
 losses=np.array([math.fsum(sorted(float(x) for x in z[k])[:n])/n for z in d])
 j=int(np.argmin(losses));jm=int(np.argmin([math.fsum(z[k])/int(k.sum()) for z in d]))
 # This control intentionally uses the producer's declared FP32 single-view mean.
 js=int(np.argmin([np.mean(np.sort(z[k])[:n],dtype=np.float32) for z in v[0]]))
 u=np.add.reduce(np.min(v,axis=1),axis=0,dtype=np.float32)/np.float32(4)
 m=np.stack([v[0,0],d[0],d[j],d[jm],np.min(d,0),np.add.reduce(d,axis=0)/9,d[(j+4)%9],v[0,js],d[0],u]).astype(np.float64)
 m[:,~k]=0;n_top=max(1,k.size//100)
 def top(x):return math.fsum(float(z) for z in np.partition(x.ravel(),-n_top)[-n_top:])/n_top
 s=[top(z) for z in m]
 iv=v[:,0].astype(np.float64).copy();iv[:,~k]=0;s[8]=math.fsum(top(z) for z in iv)/4
 diag=dict(trim_state=j,mean_state=jm,single_state=js,trim_losses=losses.tolist(),keep_count=int(k.sum()))
 return m,s,diag

def qlinear(a,q):
 x=sorted(float(z) for z in a);p=(len(x)-1)*q;i=int(math.floor(p));j=int(math.ceil(p));return x[i]+(x[j]-x[i])*(p-i)
def ap(y,s):
 y=np.asarray(y,bool);s=np.asarray(s);n=int(y.sum())
 if n==0:return None
 order=np.argsort(-s,kind='stable');sy=s[order];ty=y[order];ends=np.r_[np.flatnonzero(sy[1:]!=sy[:-1]),len(y)-1];tp=np.cumsum(ty,dtype=np.int64)[ends]
 return float(np.sum(np.diff(np.r_[0,tp])/n*(tp/(ends+1))))

def common(a,A):
 p=read(a.protocol);seal=read(a.run/'prediction_seal.json')
 A.pin(a.protocol,seal['protocol_sha256']);A.pin(a.core,p['runner_sha256']);A.eq(seal['runner_sha256'],p['runner_sha256'],'runner seal')
 A.eq(p['status'],'FROZEN','frozen');A.eq(p['classes'],CLASSES,'classes');A.eq(p['arms'],ARMS,'arms');A.eq(p['seeds'],[0],'seed')
 A.eq(seal['status'],'SEALED_PRE_GT','seal');A.eq(seal['GT_decodes'],0,'preGT');A.eq(seal['training_updates'],0,'training')
 for f,k in [('predictions.json','predictions_sha256'),('thresholds.json','thresholds_sha256'),('audit_feature_manifest.json','audit_features_sha256'),('qualification.json','qualification_sha256'),('parity.json','parity_sha256'),('forwards.jsonl','forward_ledger_sha256')]:A.pin(a.run/f,seal[k])
 parent=Path(p['source_run'])
 for f,h in p['parent_sha256'].items():A.pin(parent/f,h)
 co=read(parent/'cohort.json');meta=[r for r in read(parent/'predictions/manifest.json') if r['seed']==0]
 rec=read(a.run/'predictions.json');tau=read(a.run/'thresholds.json');lookup={r['id']:r for r in co['samples']}
 expected={(r['id'],c) for r in meta for c in (['clean'] if r['role']=='cal' else CONDS)}
 A.ok(len(rec)==936 and len({(r['id'],r['condition']) for r in rec})==936,'936 unique observations');A.eq({(r['id'],r['condition']) for r in rec},expected,'exact observations')
 for r in rec:
  A.eq(r['class_name'],lookup[r['id']]['class_name'],'class identity');A.eq(r['role'],lookup[r['id']]['role'],'role identity');A.pin(a.run/r['file'],r['sha256'])
 return p,seal,co,meta,rec,tau,lookup

def prediction(a,A):
 from scipy.spatial.distance import cdist
 p,seal,co,meta,rec,tau,lookup=common(a,A);parent=Path(p['source_run'])
 for f,h in seal['bindings'].items():A.pin(f,h)
 banks0=[x for x in read(parent/'bank_manifest.json') if x['seed']==0]
 qual_ids=[r['id'] for cls in CLASSES for r in sorted((r for r in meta if r['class_name']==cls and r['role']=='cal'),key=lambda r:r['id'])[:2]]
 expected=['qualification|'+i for i in qual_ids]
 for cls in CLASSES:
  br=next(x for x in banks0 if x['class_name']==cls)
  for b in br['blocks']:
   expected += ['bank|'+b['image']+'|'+str(b['angle'])+'|'+str(s) for s in range(1,9)]
  for r in sorted((r for r in meta if r['class_name']==cls),key=lambda r:(r['role']!='cal',r['id'])):
   for c in (['clean'] if r['role']=='cal' else CONDS):
    expected += [r['id']+'|'+c+'|'+str(k) for k in range(4) if not(c=='clean' and k==0)]
 ledger=[json.loads(x) for x in (a.run/'forwards.jsonl').read_text().splitlines()]
 A.eq(len(expected),4092,'planned forwards');A.eq([x['n'] for x in ledger],list(range(1,4093)),'ledger indices');A.eq([x['reason'] for x in ledger],expected,'ledger identities');A.eq(seal['forwards'],4092,'sealed forwards')
 A.ok(seal['forwards']<=p['forward_cap'] and seal['seconds']<=p['wall_seconds'] and seal['peak_allocated_bytes']<p['gpu_bytes'],'budget')
 qual=read(a.run/'qualification.json');par=read(a.run/'parity.json');A.eq(qual['status'],'PASS','qualification');A.eq(qual['forward_count'],4,'qualification forwards');A.eq([r['id'] for r in qual['checks']],qual_ids,'qualification IDs')
 A.eq(len(par),172,'four feature plus168distance checks')
 for c in par:A.ok(c['error']<=2e-5,'runtime parity tolerance')
 A.eq({c['id'] for c in par if c['kind']=='clean_distance_parity'},{r['id'] for r in meta},'allclean distance checks')
 reconstructed=[];index={}
 for r in rec:
  with np.load(a.run/r['file']) as z:
   v=z['views'];keep=z['keep'];hw=tuple(map(int,z['grid_hw']));A.eq(list(hw),r['grid_hw'],'grid');A.ok(v.shape==(4,9,*hw) and keep.size==hw[0]*hw[1],'array shape');A.ok(v.dtype==np.float32 and keep.dtype==np.bool_ and np.all(v>=0),'dtype/domain');m,s,diag=reconstruct(v,keep)
  A.eq(r['scores'],s,'all10 scores');A.eq(r['peaks'],m.reshape(10,-1).argmax(1).tolist(),'peaks')
  for k in diag:A.eq(r[k],diag[k],'state diagnostic '+k)
  item=dict(id=r['id'],class_name=r['class_name'],role=r['role'],condition=r['condition'],scores=s,**diag);reconstructed.append(item);index[r['id'],r['condition']]=r
 for cls in CLASSES:
  cal=[r for r in reconstructed if r['class_name']==cls and r['role']=='cal'];A.eq(len(cal),20,'cal20');A.ok(all(lookup[r['id']]['label']==0 for r in cal),'normalcal')
  for j,arm in enumerate(ARMS):A.eq(tau[cls][arm],qlinear([r['scores'][j] for r in cal],.95),'clean q95')
 af=read(a.run/'audit_feature_manifest.json');A.eq(len(af['banks']),18,'18banks');A.eq(len(af['queries']),16,'16queryviews');A.eq({(r['class_name'],r['state']) for r in af['banks']},{(c,s) for c in CLASSES for s in range(9)},'bank identities');A.eq({(r['id'],r['view']) for r in af['queries']},{(i,v) for i in qual_ids for v in range(4)},'audit query identities')
 for r in af['banks']+af['queries']:A.pin(a.run/r['file'],r['sha256'])
 distance_rows=[];max_nn=0.
 for cls in CLASSES:
  qrows=sorted((x for x in af['queries'] if x['class_name']==cls),key=lambda x:(x['id'],x['view']));allq=[];qinfo=[]
  for qr in qrows:
   mr=index[qr['id'],'clean'];A.eq(qr['prediction_file'],mr['file'],'matching map');A.eq(qr['condition'],'clean','auditclean')
   with np.load(a.run/mr['file']) as z:keep=z['keep'];hw=tuple(map(int,z['grid_hw']));v=z['views'].copy()
   kept=np.flatnonzero(keep);A.ok(len(kept)>=3,'three kept samples');ci=kept[np.linspace(0,len(kept)-1,3,dtype=int)]
   mapping=np.rot90(np.arange(hw[0]*hw[1]).reshape(hw),qr['view']);vi=np.array([int(np.flatnonzero(mapping.ravel()==i)[0]) for i in ci])
   with np.load(a.run/qr['file']) as z:
    q=z['deep'].copy();raw=z['raw'];A.eq(list(z['grid_hw']),list(mapping.shape),'rotated geometry');A.eq(qr['grid_hw'],list(mapping.shape),'record geometry');A.ok(q.shape==(mapping.size,384) and q.dtype==np.float32 and np.isfinite(q).all(),'query feature');norm=raw.astype(np.float64);norm/=np.linalg.norm(norm,axis=1,keepdims=True);A.ok(float(np.max(np.abs(norm-q)))<2e-6,'raw normalization')
   allq.append(q[vi]);qinfo.append((qr,ci.tolist(),vi.tolist(),v[:, :, :, :]))
  qall=np.concatenate(allq).astype(np.float64)
  for br in sorted((x for x in af['banks'] if x['class_name']==cls),key=lambda x:x['state']):
   b=np.load(a.run/br['file'],mmap_mode='r');A.ok(b.ndim==2 and b.shape[1]==384 and b.dtype==np.float32 and np.isfinite(b).all(),'bankdomain')
   if br['state']==0:
    old=next(x for x in banks0 if x['class_name']==cls);A.pin(parent/old['file'],old['sha256'])
    with np.load(parent/old['file']) as z:A.ok(np.array_equal(b,z['deep']),'identity bank exact')
   nearest=cdist(qall,b.astype(np.float64),metric='sqeuclidean').min(axis=1)/2
   for j,(qr,ci,vi,v) in enumerate(qinfo):
    observed=v[qr['view'],br['state']].ravel()[ci].astype(np.float64);want=nearest[j*3:j*3+3];err=float(np.max(np.abs(observed-want)));max_nn=max(max_nn,err);A.ok(err<=2e-5,'FP64 fullbank NN')
    distance_rows.append(dict(id=qr['id'],view=qr['view'],state=br['state'],canonical_indices=ci,view_indices=vi,observed=observed.tolist(),fp64=want.tolist(),max_error=err))
 save(a.output/'reconstructed_scores.json',reconstructed);save(a.output/'distance_checks.json',distance_rows)
 return dict(status='PASS_PREDICTIONS',observations=936,score_checks=9360,normal_view_records=16,nn_tokens=48,nn_distances=432,max_NN_error=max_nn,forward_count=4092,GT_decodes=0,protocol_sha256=sha(a.protocol),prediction_seal_sha256=A.pin(a.run/'prediction_seal.json'),runner_sha256=p['runner_sha256'])

def parse_value(x,example):
 if example is None:return None if x=='' else float(x)
 if isinstance(example,bool):return x=='True'
 if isinstance(example,int):return int(x)
 if isinstance(example,float):return float(x)
 if isinstance(example,list):return ast.literal_eval(x)
 return x

def evaluation(a,A):
 p,seal,co,meta,rec,tau,lookup=common(a,A)
 pa=a.prediction_audit;prior=read(pa/'receipt.json');A.pin(pa/'receipt.json');A.eq(prior['status'],'PASS_PREDICTIONS','prediction audit status');A.eq(prior['prediction_seal_sha256'],sha(a.run/'prediction_seal.json'),'audit same predictions')
 for f,h in prior['output_sha256'].items():A.pin(pa/f,h)
 ev=a.run/'evaluation';er=read(ev/'receipt.json');A.pin(ev/'receipt.json');A.eq(er['prediction_seal_sha256'],sha(a.run/'prediction_seal.json'),'evaluation seal')
 for f,h in er['outputs'].items():A.pin(ev/f,h)
 actual=rows(ev/'per_image.csv');A.eq(len(actual),8960,'8960queryrows');am={(r['id'],r['condition'],r['arm']):r for r in actual};A.eq(len(am),8960,'uniquequeryrows')
 # Independent transformed-source geometry on fixedfirst2anomalousIDs/class only.
 geometry_ids={r['id'] for c in CLASSES for r in sorted((r for r in co['samples'] if r['role']=='query' and r['class_name']==c and r['label']==1),key=lambda x:x['id'])[:2]}
 from PIL import Image
 import cv2
 originals={};geometry_checks=[];expected=[];grids={}
 for r in rec:
  if r['role']!='query':continue
  with np.load(a.run/r['file']) as z:v=z['views'].copy();keep=z['keep'].copy();hw=tuple(map(int,z['grid_hw']));m,s,diag=reconstruct(v,keep)
  with np.load(ev/'masks'/Path(r['file']).name) as z:frac=z['gt_fraction'].copy();vf=z['valid_fraction'].copy();A.eq(list(z['grid_hw']),list(hw),'GT grid identity')
  A.ok(frac.size==hw[0]*hw[1] and vf.shape==frac.shape and np.isfinite(frac).all() and np.all((frac>=0)&(frac<=1)) and np.all((vf>=0)&(vf<=1)),'GT fractions');grids[r['id'],r['condition']]=(frac,vf)
  if r['id'] in geometry_ids:
   q=lookup[r['id']];h,w=hw[0]*14,hw[1]*14
   if r['id'] not in originals:
    file=Path(p['data_root'])/q['mask'];A.pin(file,q['mask_sha256']);native=q['native_hw'];scale=448/min(native);size=(int(native[1]*scale),int(native[0]*scale))
    # Match integer multiply-before-divide, avoiding independent floatrounding of scale.
    size=(int(448*native[1]/min(native)),int(448*native[0]/min(native)))
    with Image.open(file) as im:A.eq([im.height,im.width],native,'native mask geometry');b=np.asarray(im.convert('L').resize(size,Image.Resampling.NEAREST))>0
    originals[r['id']]=b[:h,:w].astype(np.uint8)
   gt=originals[r['id']].copy();valid=np.ones((h,w),np.float32)
   if r['condition'] in ANGLES:
    mat=cv2.getRotationMatrix2D(((w-1)/2,(h-1)/2),ANGLES[r['condition']],1)
    gt=cv2.warpAffine(gt,mat,(w,h),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    valid=cv2.warpAffine(valid,mat,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)>=1-1e-7
   gf=np.array([gt[y:y+14,x:x+14].mean() for y in range(0,h,14) for x in range(0,w,14)])
   vg=np.array([valid[y:y+14,x:x+14].mean() for y in range(0,h,14) for x in range(0,w,14)])
   A.ok(np.max(np.abs(gf-frac))<1e-12 and np.max(np.abs(vg-vf))<1e-6,'independent GT geometry');geometry_checks.append(dict(id=r['id'],condition=r['condition'],GT_pixels=int(gt.sum())))
  label=lookup[r['id']]['label'];top=max(1,len(frac)//100)
  for j,arm in enumerate(ARMS):
   peak=int(np.argmax(m[j]));threshold=tau[r['class_name']][arm]
   if arm=='rotation_score_mean':
    iv=v[:,0].copy().reshape(4,-1);iv[:,~keep]=0;contrib=[np.argsort(-x,kind='stable')[:top].tolist() for x in iv];indices=sorted({i for x in contrib for i in x})
   else:indices=np.argsort(-m[j].ravel(),kind='stable')[:top].tolist();contrib=[indices]
   want=dict(id=r['id'],class_name=r['class_name'],condition=r['condition'],label=label,arm=arm,score=s[j],threshold=threshold,alarm=bool(s[j]>threshold),peak=peak,gt_fraction=float(frac[peak]),peak_GT=bool(frac[peak]>0),visible_GT_pixels=int(round(math.fsum(frac)*196)),trim_state=diag['trim_state'],top_indices=indices,top_indices_by_view=contrib,top_gt_fraction=frac[indices].tolist(),top_valid_fraction=vf[indices].tolist(),top_any_GT=bool(np.any(frac[indices]>0)),peak_valid_fraction=float(vf[peak]),grid_AP=ap(frac[vf==1]>0,m[j].ravel()[vf==1]) if label and np.any(frac[vf==1]>0) else None)
   expected.append(want)
 keyed={(r['id'],r['condition'],r['arm']):r for r in expected}
 for r in expected:
  clean=keyed[r['id'],'clean',r['arm']];r['clean_GT_pixels']=int(round(math.fsum(grids[r['id'],'clean'][0])*196));r['new_FP_vs_clean']=bool(not r['label'] and r['alarm'] and not clean['alarm']);r['new_FN_vs_clean']=bool(r['label'] and not r['alarm'] and clean['alarm'])
  got=am[r['id'],r['condition'],r['arm']];A.eq(set(got),set(r),'perimage fields')
  for k,val in r.items():A.eq(parse_value(got[k],val),val,'perimage '+k,tol=1e-12)
 summary={};condition_rows=[]
 for cls in CLASSES+['pooled']:
  for cond in CONDS+['nonclean']:
   for arm in ARMS:
    rs=[r for r in expected if r['arm']==arm and (cls=='pooled' or r['class_name']==cls) and ((r['condition']!='clean') if cond=='nonclean' else r['condition']==cond)]
    x=dict(class_name=cls,condition=cond,arm=arm,FP=sum(not r['label'] and r['alarm'] for r in rs),FN=sum(r['label'] and not r['alarm'] for r in rs),TN_to_FP=sum(r['new_FP_vs_clean'] for r in rs),TP_to_FN=sum(r['new_FN_vs_clean'] for r in rs),GT_peak_alert=sum(r['label'] and r['alarm'] and r['peak_GT'] for r in rs),nonGT_peak_alert=sum(r['label'] and r['alarm'] and not r['peak_GT'] for r in rs));summary[cls,cond,arm]=x;condition_rows.append(x)
 got=rows(ev/'by_condition.csv');A.eq(len(got),len(condition_rows),'conditionrowcount')
 for x,y in zip(got,condition_rows):A.eq({k:parse_value(x[k],z) for k,z in y.items()},y,'condition counts')
 ids=sorted({r['id'] for r in expected});err=np.zeros((128,10,4),np.int64)
 for n,i in enumerate(ids):
  for j,arm in enumerate(ARMS):
   alarms=[keyed[i,c,arm]['alarm'] for c in CONDS];label=lookup[i]['label'];err[n,j]=[sum(alarms[1:]) if not label else 0,sum(not z for z in alarms[1:]) if label else 0,int(any(alarms)) if not label else 0,int(not all(alarms)) if label else 0]
 worst=[dict(arm=arm,FP_sources=int(err[:,j,2].sum()),FN_sources=int(err[:,j,3].sum())) for j,arm in enumerate(ARMS)];wm={r['arm']:r for r in worst};gates={}
 for cls in CLASSES+['pooled']:
  for cond in CONDS:
   for metric in ['FP','FN']:
    for control in ['rotation4','rotation_score_mean']:gates[cls+'_'+cond+'_'+metric+'_not_worse_'+control]=summary[cls,cond,'shared_trim'][metric]<=summary[cls,cond,control][metric]
 for metric in ['FP','FN']:
  gates['nonclean_'+metric+'_gain2']=summary['pooled','nonclean','shared_trim'][metric]<=summary['pooled','nonclean','rotation_score_mean'][metric]-2;gates['worst_'+metric+'_not_worse']=wm['shared_trim'][metric+'_sources']<=wm['rotation_score_mean'][metric+'_sources']
 for arm in ['union_patch','union_view_patch','bank_mean','shared_mean','wrong_state']:gates['beats_'+arm]=sum(summary['pooled','nonclean','shared_trim'][k] for k in ['FP','FN'])<sum(summary['pooled','nonclean',arm][k] for k in ['FP','FN'])
 final=read(ev/'summary.json');A.eq(final['gates'],gates,'all93 gates');A.eq(final['worst'],worst,'sourceworst')
 status='DEVELOPMENT_SIGNAL' if all(gates.values()) else ('NO_GO_FIXED_RECIPE' if any(not v for k,v in gates.items() if 'not_worse' in k) else 'NO_INCREMENT_ESTABLISHED');A.eq(final['status'],status,'decision')
 rng=np.random.default_rng(20261104);strata=[[n for n,i in enumerate(ids) if lookup[i]['class_name']==c and lookup[i]['label']==y] for c in CLASSES for y in [0,1]];boot=[]
 for _ in range(2000):
  ix=np.concatenate([rng.choice(s,len(s),replace=True) for s in strata]);weights=np.bincount(ix,minlength=128);counts=np.tensordot(weights,err,axes=(0,0));boot.append(counts[2]-counts)
 ci=np.quantile(np.array(boot),[.025,.975],axis=0)
 for j,arm in enumerate(ARMS):
  if arm!='shared_trim':A.eq(final['intervals'][arm]['candidate_minus_control_ci95'],ci[:,j].tolist(),'pairedbootstrap '+arm)
 from scipy.stats import beta
 for b in final['normal_bounds']:
  A.eq(b['n'],64,'normaldenominator');A.eq(b['FP'],summary['pooled',b['condition'],'shared_trim']['FP'],'normalFP')
  if b['FP']<64:A.ok(abs(beta.cdf(b['binomial_one_sided95_upper'],b['FP']+1,64-b['FP'])-.95)<1e-10,'CP inverseCDF check')
 changes=[r for r in expected if r['arm']=='shared_trim' and r['alarm']!=keyed[r['id'],r['condition'],'rotation_score_mean']['alarm']];A.eq(read(ev/'changes.json'),changes,'allchanges')
 save(a.output/'geometry_checks.json',geometry_checks)
 return dict(status='PASS_EVALUATION',decision=status,query_rows=8960,conditions=7,arms=10,gates=len(gates),bootstrap_draws=2000,source_strata=[len(x) for x in strata],GT_geometry_sources=len(geometry_ids),GT_geometry_conditions=len(geometry_checks),GT_decodes=len(originals),changed_rows=len(changes),evaluation_receipt_sha256=sha(ev/'receipt.json'),prediction_audit_receipt_sha256=sha(pa/'receipt.json'),prediction_seal_sha256=sha(a.run/'prediction_seal.json'),protocol_sha256=sha(a.protocol))

def selftest():
 v=np.ones((4,9,3,5),np.float32)*4;v[:,0]=1;v[:,0,1,1]=8;v[:,1,1,1]=0
 m,s,d=reconstruct(v,np.ones(15,bool));assert d['trim_state']==0 and m[2,1,1]==8 and m[4,1,1]==0
 v=np.ones((4,9,1,1),np.float32)*10
 for k in range(4):v[k,k,0,0]=0
 m,s,d=reconstruct(v,[True]);assert m[4,0,0]==7.5 and m[9,0,0]==0
 assert qlinear(range(20),.95)==18.05
 assert abs(ap([1,0,1],[.8,.8,.1])-7/12)<1e-15
 assert ap([0,1],[.1,.9])==1
 assert ap([0,0],[1,2]) is None
 for h,w in [(3,5),(32,34),(32,48)]:
  x=np.arange(h*w).reshape(h,w)
  for k in range(4):assert np.array_equal(np.rot90(np.rot90(x,k),-k),x)
 print(json.dumps(dict(status='PASS',checks=18,model_forwards=0)))

if __name__=='__main__':
 z=argparse.ArgumentParser();z.add_argument('--stage',choices=['predictions','evaluation','selftest'],required=True);z.add_argument('--protocol',type=Path);z.add_argument('--core',type=Path);z.add_argument('--run',type=Path);z.add_argument('--output',type=Path);z.add_argument('--prediction-audit',type=Path);z.add_argument('--seconds',type=int,default=900);a=z.parse_args()
 if a.stage=='selftest':selftest();sys.exit(0)
 if a.output.exists():raise SystemExit('Refuse existing audit output')
 a.output.mkdir(parents=True);A=Audit(a.seconds)
 try:
  result=prediction(a,A) if a.stage=='predictions' else evaluation(a,A);A.finish()
  result.update(auditor_sha256=sha(__file__),checks=A.checks,max_scalar_error=A.max_error,elapsed_seconds=time.monotonic()-A.start,model_forwards=0,GPU_calls=0,input_sha256=A.bound,output_sha256={str(p.relative_to(a.output)):sha(p) for p in a.output.rglob('*') if p.is_file()})
  save(a.output/'receipt.json',result);print(json.dumps({k:v for k,v in result.items() if k not in ['input_sha256','output_sha256']}))
 except Exception:
  save(a.output/'failure.json',dict(status='FAILED_AUDIT',stage=a.stage,checks=A.checks,traceback=traceback.format_exc(),auditor_sha256=sha(__file__),model_forwards=0));raise
