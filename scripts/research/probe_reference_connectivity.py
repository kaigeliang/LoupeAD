"""Fixed bright-component connectivity diagnostic. PROTOCOL MANIFEST PROJECT OUT.
Not semantic component extraction or a calibrated detector evaluation.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,json,hashlib,time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
pp,mp,root,out=map(Path,sys.argv[1:]);read=lambda f:json.loads(f.read_text());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
p=read(pp);assert sha(mp)==p['manifest_sha256'];manifest={r['image']:r for r in read(mp)['samples']}
cv2.setNumThreads(4);start=time.monotonic();cache={};rows=[]
def rgb(name):
 if name not in cache:
  f=root/'data/visa12/raw'/name;assert sha(f)==manifest[name]['image_audit']['sha256']
  cache[name]=np.asarray(Image.open(f).convert('RGB').resize((448,448),Image.Resampling.BILINEAR))
 return cache[name]
def parts(im):
 gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
 t,b=cv2.threshold(gray,0,1,cv2.THRESH_BINARY|cv2.THRESH_OTSU)
 b[:8]=0;b[-8:]=0;b[:,:8]=0;b[:,-8:]=0
 n,l,stats,_=cv2.connectedComponentsWithStats(b,8)
 return float(t),l,stats[:,cv2.CC_STAT_AREA]
for category,expected in p['detail_sha256'].items():
 f=root/'runs/course_p1p2_visa12_v1/metrics/template_common448'/(category+'.json');assert sha(f)==expected
 for r in read(f)['predictions']:
  if r['label'] and r['image'] not in p['anomalies']:continue
  assert time.monotonic()-start<120
  assert r['extra']['ecc_failure'] is None
  q=rgb(r['image']);ref=rgb(r['extra']['reference'])
  w=np.asarray(r['extra']['warp'],np.float32)
  aligned=cv2.warpAffine(ref,w,(448,448),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REFLECT_101)
  tq,ql,qa=parts(q);tr,rl,ra=parts(aligned)
  # Build overlap contingency table; reference regions need >=4 pixels and >=50% coverage by one query component.
  width=len(ra);counts=np.bincount((ql.astype(np.int64)*width+rl).ravel(),minlength=len(qa)*width).reshape(len(qa),width)
  valid=ra>=4;valid[0]=False
  covered=(counts>=.5*ra[None,:])&valid[None,:]
  seeds=covered.sum(1);seeds[0]=0;seeds[qa<4]=0
  value=np.maximum(seeds-1,0);score=int(value.max());area=int(qa[1:].max()) if len(qa)>1 else 0
  row=dict(image=r['image'],category=category,label=r['label'],reference=r['extra']['reference'],query_otsu=tq,reference_otsu=tr,reference_regions=int(valid.sum()),query_regions=int((qa[1:]>=4).sum()),scores=dict(connectivity=score,area=area,template=float(r['score'])),merged_regions=int((value>0).sum()))
  if r['label']:
   f=root/'data/visa12/raw'/r['mask'];assert sha(f)==manifest[r['image']]['mask_audit']['sha256']
   gt=np.asarray(Image.open(f).convert('L').resize((448,448),Image.Resampling.NEAREST))>0
   row['gt_merge_fraction']=float((value[ql][gt]>0).mean());row['gt_peak_connectivity']=int(value[ql][gt].max())
  rows.append(row)
summary={}
for arm in ['connectivity','area','template']:
 summary[arm]={}
 for cat in p['detail_sha256']:
  ns=[r for r in rows if r['category']==cat and not r['label']];aa=[r for r in rows if r['category']==cat and r['label']]
  for r in aa:r.setdefault('normal_cost',{})[arm]=sum(n['scores'][arm]>=r['scores'][arm] for n in ns)/len(ns)
  summary[arm][cat]=dict(anomalies=len(aa),normals=len(ns),cost_le10pct=sum(r['normal_cost'][arm]<=.1 for r in aa))
a=[r for r in rows if r['label']];changes={}
for baseline in ['area','template']:
 wins=[r for r in a if r['normal_cost']['connectivity']<=.1 and r['normal_cost'][baseline]>.1]
 losses=[r for r in a if r['normal_cost']['connectivity']>.1 and r['normal_cost'][baseline]<=.1]
 hits=sum(r['gt_peak_connectivity']>0 for r in wins)
 changes[baseline]=dict(wins=len(wins),losses=len(losses),wins_with_gt_merge=hits,gate_pass=len(wins)-len(losses)>=10 and hits>=.8*len(wins))
assert len(a)==134 and len(rows)==435
result=dict(status='FIXED_BRIGHT_COMPONENT_SCREEN_NOT_METHOD_GO',protocol_sha256=sha(pp),script_sha256=sha(Path(__file__)),rows=rows,summary=summary,changes=changes,gate_pass=all(v['gate_pass'] for v in changes.values()),elapsed_seconds=time.monotonic()-start,rgb_sources=len(cache),limits=p['limits'])
out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ['rows','limits']},indent=2))
