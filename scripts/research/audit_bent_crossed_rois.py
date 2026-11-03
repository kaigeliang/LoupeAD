"""Cross-case GT ROI specificity diagnostic. PROTOCOL PROJECT OUTDIR.
Replays frozen base; no model fitting, no deployment ROI selector.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import json,hashlib,sys,runpy,time
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
pp,project,out=map(Path,sys.argv[1:]);sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();p=json.loads(pp.read_text());start=time.monotonic();base=Path(p['remote_base']);out.mkdir(exist_ok=True)
for name,h in p['base_sha256'].items():assert sha(base/name)==h
sys.argv=[str(base/'audit_spatial_failure_evidence.py'),str(base/'bent_spatial_protocol.json'),str(project/'research/course/visa12_v1/manifest.json'),str(project),str(out/'base_replay.json')]
ns=runpy.run_path(str(base/'audit_spatial_failure_evidence.py'));original=json.loads((base/'result.json').read_text());replay=json.loads((out/'base_replay.json').read_text());assert original['rows']==replay['rows'];maps,pred,warp=ns['maps'],ns['pred'],ns['warp'];rows=replay['rows'];gt={}
for r in rows:
 name=r['image'];f=project/'data/visa12/raw'/pred[name]['mask'];gt[name]=np.asarray(Image.open(f).convert('L').resize((448,448),Image.Resampling.NEAREST))>0
pairs=[]
for target in rows:
 for donor in rows:
  assert time.monotonic()-start<120
  if target['image']==donor['image'] or target['reference']!=donor['reference']:continue
  t,d=target['image'],donor['image'];trans=np.linalg.inv(warp(pred[t]))@warp(pred[d]);mask=cv2.warpAffine(gt[d].astype('uint8'),trans[:2],(448,448),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>0
  area_ratio=float(mask.sum()/gt[d].sum());size_ratio=float(mask.sum()/gt[t].sum());iou=float((mask&gt[t]).sum()/(mask|gt[t]).sum());eligible=donor['complete'] and target['complete'] and area_ratio>=.95
  v=dict(target=t,donor=d,area_retention=area_ratio,size_ratio=size_ratio,gt_iou=iou,eligible=eligible,controlled=eligible and .8<=size_ratio<=1.25 and iou<=.1)
  if eligible:
   peak=float(maps[t][mask].max());nn=[n['peak'] for n in donor['matched_normals']];v.update(peak=peak,normal_peaks=nn,cost=sum(x>=peak for x in nn)/len(nn),true_cost=target['costs']['local'])
  pairs.append(v)
case=[]
for row in rows:
 ps=[v for v in pairs if v['target']==row['image'] and v['controlled']];es=[v for v in pairs if v['target']==row['image'] and v['eligible']]
 item=dict(image=row['image'],eligible_donors=len(es),controlled_donors=len(ps),complete=len(ps)>=5)
 if es:item.update(true_cost=row['costs']['local'],all_crossed_median_cost=float(np.median([v['cost'] for v in es])))
 if ps:item['controlled_median_cost']=float(np.median([v['cost'] for v in ps]))
 case.append(item)
valid=[v for v in case if v['complete']];wins=sum(v['true_cost']<v['controlled_median_cost'] for v in valid);result=dict(status='CROSSED_ROI_DIAGNOSIS_NOT_METHOD_GO',protocol_sha256=sha(pp),script_sha256=sha(Path(__file__)),base_rows_exact_parity=True,pairs=pairs,cases=case,summary=dict(pairs=len(pairs),eligible_pairs=sum(v['eligible'] for v in pairs),controlled_pairs=sum(v['controlled'] for v in pairs),complete_cases=len(valid),true_better_cases=wins),gate_pass=len(valid)>=20 and wins>len(valid)/2,elapsed_seconds=time.monotonic()-start,limits=p['limits'])
(out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ['pairs','cases','limits']},indent=2))
