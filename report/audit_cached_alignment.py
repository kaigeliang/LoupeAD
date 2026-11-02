"""CPU saved-record audit; fixed full MVTec template noalign -> ECC comparison.
All 15 classes, all archived test images; existing thresholds only. Original
8-connected regions, any-hit and strict >50% coverage, always-output and gated.
No selection of classes, thresholds, maps, models or signs after evaluation.
This is a retrospective supplementary case, not independent confirmation.
"""
from pathlib import Path
import hashlib,json,subprocess
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'report/generated'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
metrics_path=ROOT/'research/outputs/course_p1p2_mvtec_ad_v1/metrics_by_class.json'
metrics=json.loads(metrics_path.read_text())
configs=['template_noalign_common448','template_common448']
classes=sorted(metrics[configs[0]])
assert len(classes)==15 and classes==sorted(metrics[configs[1]])
request={cfg:{cls:metrics[cfg][cls] for cls in classes} for cfg in configs}
remote=r'''
from pathlib import Path
import json,hashlib
root=Path('/data/disk1/home/kgliang033/projects/aiaa3201-mvtec-ad-baselines')
result={}
for cfg,classes in REQUEST.items():
 result[cfg]={}
 for cls,expected in classes.items():
  p=root/'research/outputs/course_p1p2_mvtec_ad_v1/metrics'/cfg/(cls+'.json')
  compact=json.loads(p.read_text());detail=root/compact['detail_path'];h=hashlib.sha256(detail.read_bytes()).hexdigest()
  assert h==compact['detail_sha256']
  full=json.loads(detail.read_text());assert full['metrics']==expected==compact['metrics']
  result[cfg][cls]=dict(detail_path=str(detail),detail_sha256=h,compact_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),predictions=full['predictions'],original_components=full['original_components'])
print(json.dumps(result))
'''
p=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','kliang-server','python3 -'],input='REQUEST='+repr(request)+'\n'+remote,text=True,capture_output=True,timeout=180)
if p.returncode:raise RuntimeError(p.stderr)
data=json.loads(p.stdout);out=[];provenance=[]
for cls in classes:
 a,b=[data[cfg][cls] for cfg in configs]
 aa,bb=[{x['image']:x for x in d['predictions']} for d in [a,b]];assert aa.keys()==bb.keys()
 ca,cb=[{(x['image'],x['original_component_id']):x for x in d['original_components']} for d in [a,b]];assert ca.keys()==cb.keys()
 for cfg,pp in zip(configs,[aa,bb]):
  for x in pp.values():assert x['prediction']==int(x['score']>x['threshold']) and x['threshold']==metrics[cfg][cls]['threshold']
  assert sum(x['label'] and x['prediction'] for x in pp.values())==metrics[cfg][cls]['true_positive_images']
  assert sum(not x['label'] and x['prediction'] for x in pp.values())==metrics[cfg][cls]['false_positive_images']
 for cc in [ca,cb]:
  for x in cc.values():assert 0<=x['coverage']<=1 and bool(x['detected_any'])==(x['coverage']>0)
 r={'class_name':cls,'images':len(aa),'normal_images':sum(not x['label'] for x in aa.values()),'anomaly_images':sum(x['label'] for x in aa.values()),'regions':len(ca)}
 for k in ['image_auroc','recall','fpr','pixel_ap','aupro_005']:
  r[k+'_old']=metrics[configs[0]][cls][k];r[k+'_new']=metrics[configs[1]][cls][k]
 for typ,y in [('normal',0),('anomaly',1)]:
  for old in [0,1]:
   for new in [0,1]:r[f'{typ}_{old}{new}']=sum(x['label']==y and x['prediction']==old and bb[i]['prediction']==new for i,x in aa.items())
 for crit,t in [('any',0),('half',.5)]:
  for policy in ['always','gated']:
   counts={f'{i}{j}':0 for i in [0,1] for j in [0,1]}
   for k,x in ca.items():
    z=cb[k];assert x['original_area']==z['original_area'] and x['equivalent_area_448']==z['equivalent_area_448']
    old=x['coverage']>t;new=z['coverage']>t
    if policy=='gated':old=old and bool(aa[k[0]]['prediction']);new=new and bool(bb[k[0]]['prediction'])
    counts[f'{int(old)}{int(new)}']+=1
   for state,n in counts.items():r[f'{crit}_{policy}_{state}']=n
 for cfg,d in zip(configs,[a,b]):provenance.append(dict(configuration=cfg,class_name=cls,**{k:d[k] for k in ['detail_path','detail_sha256','compact_sha256']}))
 out.append(r)
count_keys=[k for k in out[0] if not k.endswith(('_old','_new')) and k!='class_name']
total={k:sum(r[k] for r in out) for k in count_keys}
macro={k:sum(r[k] for r in out)/len(out) for k in out[0] if k.endswith(('_old','_new'))}
result=dict(status='SAVED_ALIGNMENT_PAIR_VERIFIED',date='2026-11-02',protocol=__doc__,source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),metrics_path]},inputs=provenance,by_class=out,total=total,macro=macro,limitations=['Retrospective comparison on previously evaluated MVTec data, not a new holdout.','Alignment changes maps and separately calibrated thresholds; not a fixed-map replication of JOINT.','Strict >50% coverage borrows a localization sufficiency criterion; this is not the IAP precision-recall metric.','Original-region coverage uses archived bilinear map resizing; gated output is an evaluation convention.','Aggregate rates are equal-class macros; counts are pooled, with no cross-class confidence claim.'])
(OUT/'cached_alignment_evidence.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(total=total,macro=macro),indent=2))
