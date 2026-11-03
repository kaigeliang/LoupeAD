"""Execute the frozen modern detector matrix on verified archived region records."""
from pathlib import Path
import json,hashlib,subprocess,time
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/outputs/modern_confirmation_v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
p=OUT/'protocol.json';protocol=json.loads(p.read_text())
for n,h in protocol['input_sha256'].items():assert sha(ROOT/n)==h,n
pairs=[('primary',*p) for p in protocol['primary_cached']['pairs']]+[('secondary',*p) for p in protocol['secondary_cached']['pairs']]
metrics=json.loads((ROOT/'research/outputs/course_p1p2_mvtec_ad_v1/metrics_by_class.json').read_text())
configs=sorted({c for _,a,b in pairs for c in [a,b]});request={c:metrics[c] for c in configs}
launch={'status':'RUNNING','protocol_sha256':sha(p),'source_sha256':sha(Path(__file__)),'started_unix':time.time(),'configs':configs,'pairs':pairs,'new_forwards':0,'training_steps':0}
(OUT/'launch.json').write_text(json.dumps(launch,indent=2)+'\n')
remote=r'''
import json,hashlib
from pathlib import Path
root=Path('/data/disk1/home/kgliang033/projects/aiaa3201-mvtec-ad-baselines');out={}
for cfg,classes in REQUEST.items():
 out[cfg]={}
 for cls,expected in classes.items():
  p=root/'research/outputs/course_p1p2_mvtec_ad_v1/metrics'/cfg/(cls+'.json');c=json.loads(p.read_text());d=root/c['detail_path'];h=hashlib.sha256(d.read_bytes()).hexdigest();assert h==c['detail_sha256']
  f=json.loads(d.read_text());assert f['metrics']==expected==c['metrics']
  out[cfg][cls]=dict(detail_path=str(d),detail_sha256=h,compact_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
   predictions=[{k:r[k] for k in ['image','label','score','threshold','prediction']} for r in f['predictions']],
   regions=[{k:r[k] for k in ['image','original_component_id','original_area','equivalent_area_448','coverage','detected_any']} for r in f['original_components']])
print(json.dumps(out))
'''
try:
 proc=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','kliang-server','python3 -'],input='REQUEST='+repr(request)+'\n'+remote,text=True,capture_output=True,timeout=300)
 if proc.returncode:raise RuntimeError(proc.stderr)
 data=json.loads(proc.stdout)
except Exception as e:
 (OUT/'failure.json').write_text(json.dumps(dict(error=str(e),launch=launch),indent=2)+'\n');raise
provenance=[]
for cfg,classes in data.items():
 assert len(classes)==15
 for cls,d in classes.items():
  pred=d['predictions'];mm=metrics[cfg][cls]
  assert len({r['image'] for r in pred})==len(pred)
  assert sum(r['label'] and r['prediction'] for r in pred)==mm['true_positive_images']
  assert sum(not r['label'] and r['prediction'] for r in pred)==mm['false_positive_images']
  for r in pred:assert r['prediction']==int(r['score']>r['threshold']) and r['threshold']==mm['threshold']
  for r in d['regions']:assert 0<=r['coverage']<=1 and bool(r['detected_any'])==(r['coverage']>0)
  provenance.append(dict(configuration=cfg,class_name=cls,**{k:d[k] for k in ['detail_path','detail_sha256','compact_sha256']}))
results=[]
for role,old,new in pairs:
 rows=[]
 for cls in sorted(data[old]):
  a,b=[data[cfg][cls] for cfg in [old,new]]
  aa,bb=[{r['image']:r for r in x['predictions']} for x in [a,b]];assert aa.keys()==bb.keys()
  ca,cb=[{(r['image'],r['original_component_id']):r for r in x['regions']} for x in [a,b]];assert ca.keys()==cb.keys()
  r=dict(class_name=cls,images=len(aa),normal_images=sum(not x['label'] for x in aa.values()),anomaly_images=sum(x['label'] for x in aa.values()),regions=len(ca))
  for i,x in aa.items():assert x['label']==bb[i]['label']
  for k,x in ca.items():assert x['original_area']==cb[k]['original_area'] and x['equivalent_area_448']==cb[k]['equivalent_area_448']
  for name in ['image_auroc','recall','fpr','pixel_ap','aupro_005']:
   r[name+'_old']=metrics[old][cls][name];r[name+'_new']=metrics[new][cls][name]
  for name,y in [('normal',0),('anomaly',1)]:
   for o in [0,1]:
    for n in [0,1]:r[f'{name}_{o}{n}']=sum(x['label']==y and x['prediction']==o and bb[i]['prediction']==n for i,x in aa.items())
  for name,t in [('any',0),('half',.5)]:
   for policy in ['always','gated']:
    counts={f'{o}{n}':0 for o in [0,1] for n in [0,1]};old_total=new_total=0
    for k,x in ca.items():
     o=x['coverage']>t;n=cb[k]['coverage']>t
     if policy=='gated':o=o and bool(aa[k[0]]['prediction']);n=n and bool(bb[k[0]]['prediction'])
     counts[f'{int(o)}{int(n)}']+=1;old_total+=o;new_total+=n
    assert sum(counts.values())==len(ca) and new_total-old_total==counts['01']-counts['10']
    for state,n in counts.items():r[f'{name}_{policy}_{state}']=n
  rows.append(r)
 countkeys=[k for k in rows[0] if k!='class_name' and not k.endswith(('_old','_new'))]
 total={k:sum(r[k] for r in rows) for k in countkeys};macro={k:sum(r[k] for r in rows)/15 for k in rows[0] if k.endswith(('_old','_new'))}
 net={f'{n}_{pol}':total[f'{n}_{pol}_01']-total[f'{n}_{pol}_10'] for n in ['any','half'] for pol in ['always','gated']}
 results.append(dict(role=role,old=old,new=new,by_class=rows,total=total,macro=macro,net=net,strict_sign_reversal={pol:net['any_'+pol]*net['half_'+pol]<0 for pol in ['always','gated']}))
result=dict(status='MODERN_MATRIX_COMPLETE_VERIFIED',protocol_sha256=sha(p),source_sha256=sha(Path(__file__)),configs_verified=len(configs),class_config_details_verified=len(provenance),inputs=provenance,pairs=results,new_forwards=0,training_steps=0,completed_unix=time.time(),interpretation='Previously evaluated MVTec data; a frozen retrospective paired audit, not independent confirmation or fixed-map JOINT replication.')
(OUT/'result.json').write_text(json.dumps(result,indent=2)+'\n')
for x in results:print(x['role'],x['old'],'->',x['new'],x['net'],'AUROC_delta',x['macro']['image_auroc_new']-x['macro']['image_auroc_old'])
