import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import json,hashlib,time
from pathlib import Path
import numpy as np,cv2
from PIL import Image
from sklearn.metrics import roc_auc_score,average_precision_score
start=time.monotonic();cv2.setNumThreads(4)
run=Path('/data/disk1/home/kgliang033/runs/reflectance_evidence_20261101');out=run/'signed_cancellation';project=Path('/data/disk1/home/kgliang033/projects/aiaa3201-member-b-baselines');root=project/'data/visa12/raw';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();protocol=json.loads((out/'protocol.json').read_text());dp=project/'runs/course_p1p2_visa12_v1/metrics/template_common448/pcb3.json';rp=run/'reflectance_maps.npz';assert sha(dp)==protocol['sources']['template_detail_sha256'];assert sha(rp)==protocol['sources']['reflectance_npz_sha256'];pred=json.loads(dp.read_text())['predictions'];sources=json.loads((run/'base_replay.json').read_text())['sources'];R=np.load(rp);cache={}
def rgb(name):
 if name not in cache:
  p=root/name;assert sha(p)==sources[name];cache[name]=np.asarray(Image.open(p).convert('RGB').resize((448,448),Image.Resampling.BILINEAR)).astype('float32')/255
 return cache[name]
selected=[r for r in pred if r['label']==0 or r['image'] in {'pcb3/Data/Images/Anomaly/%03d.JPG'%i for i in range(40,60)}];assert len(selected)==121 and sum(r['label'] for r in selected)==20
rows=[]
for r in selected:
 assert time.monotonic()-start<180
 name=r['image'];ref=r['extra']['reference'];assert r['extra']['ecc_failure'] is None;w=np.array(r['extra']['warp'],dtype='float32');gt=None
 if r['label']:
  p=root/r['mask'];assert sha(p)==sources[r['mask']];gt=np.asarray(Image.open(p).convert('L').resize((448,448),Image.Resampling.NEAREST))>0
 rec={'image':name,'label':r['label'],'arms':{}}
 for rep,q,rr in [('rgb',rgb(name),rgb(ref)),('reflectance',R[name],R[ref])]:
  aligned=cv2.warpAffine(rr,w,(448,448),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REFLECT_101);delta=q-aligned
  u=cv2.blur(np.abs(delta).mean(2),(113,113),borderType=cv2.BORDER_REFLECT_101);s=np.abs(cv2.blur(delta,(113,113),borderType=cv2.BORDER_REFLECT_101)).mean(2)
  assert np.isfinite(s).all() and np.max(s-u)<1e-6
  for namearm,m in [('unsigned',u),('signed',s)]:rec['arms'][rep+'_'+namearm]={'max':float(m.max()),'gt_max':float(m[gt].max()) if gt is not None else None,'pixel_ap':float(average_precision_score(gt.ravel(),m.ravel())) if gt is not None else None}
 rows.append(rec)
summary={}
for a in rows[0]['arms']:
 normal=[r['arms'][a]['max'] for r in rows if not r['label']];defects=[r for r in rows if r['label']]
 for r in defects:r['arms'][a]['normal_cost']=sum(x>=r['arms'][a]['gt_max'] for x in normal)/len(normal)
 summary[a]={'image_auc':roc_auc_score([r['label'] for r in rows],[r['arms'][a]['max'] for r in rows]),'mean_pixel_ap':float(np.mean([r['arms'][a]['pixel_ap'] for r in defects])),'low_cost_targets':sum(r['arms'][a]['normal_cost']<=.1 for r in defects)}
gates={rep:all(summary[rep+'_signed'][k]>summary[rep+'_unsigned'][k] for k in ['image_auc','mean_pixel_ap','low_cost_targets']) for rep in ['rgb','reflectance']}
d={'status':'FIXED_SIGNED_CANCELLATION_DIAGNOSTIC_COMPLETE','protocol_sha256':sha(out/'protocol.json'),'script_sha256':sha(Path(__file__)),'summary':summary,'gates':gates,'seconds':time.monotonic()-start,'rows':rows,'limits':'20 preselected missing defects,101 normals; development diagnostic only; window fixed113, no parameter search; no novel-method or all-defect claim.'};(out/'result.json').write_text(json.dumps(d,indent=2)+'\n');print(json.dumps({k:v for k,v in d.items() if k!='rows'}))
