"""Read-only CPU audit of existing remote assets; never import a model or fit a rule.
Run from the repository root. Requires the configured kliang-server SSH host.
The fixed cohort is all 600 anomalous test originals in the historical manifest.
"""
from pathlib import Path
import csv,gzip,hashlib,json,subprocess
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'report/generated'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
manifest=ROOT/'research/outputs/course_p1p2/manifest.json'
inventory=ROOT/'research/outputs/course_p3_af_v1/additional_asset_inventory.json.gz'
components=ROOT/'research/outputs/course_p3_af_v1/components.csv.gz'
predictions=ROOT/'research/outputs/course_p3_joint_calibration_v1/evaluation01/predictions.csv'
with gzip.open(inventory,'rt') as f:hashes=json.load(f)
samples=[s for s in json.loads(manifest.read_text())['samples'] if s['role']=='test' and s['label']]
assert len(samples)==600
request=[dict(image=s['image'],mask=s['mask'],sha256=hashes['data/visa_course/raw/'+s['mask']]) for s in samples]
remote=r'''
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import numpy as np,cv2,json,hashlib
from scipy.ndimage import label
cv2.setNumThreads(1)
base=Path('/data/disk1/home/kgliang033/projects')
data=base/'aiaa3201/data/visa_course/raw'
result={'gt':[],'cache_inventory':{},'map_samples':[]}
for s in REQUEST:
 p=data/s['mask'];digest=hashlib.sha256(p.read_bytes()).hexdigest();assert digest==s['sha256']
 m=cv2.imread(str(p),cv2.IMREAD_GRAYSCALE)>0;h,w=m.shape
 cc,n=label(m,np.ones((3,3)));areas=np.bincount(cc.ravel())[1:]
 _,n4=label(m);_,n448=label(cv2.resize(m.astype(np.uint8),(448,448),interpolation=cv2.INTER_NEAREST),np.ones((3,3)))
 moved=cv2.warpAffine(cc.astype(np.float32),np.float32([[1,0,12*w/448],[0,1,-8*h/448]]),(w,h),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT).astype(np.int32)
 retained=np.bincount(moved.ravel(),minlength=n+1)[1:]
 result['gt'].append(dict(image=s['image'],mask=s['mask'],sha256=digest,hw=[h,w],areas=areas.tolist(),equivalent448=(areas*448*448/(h*w)).tolist(),shift_retained=retained.tolist(),components4=n4,components8=n,components448=n448))
for name,p in [('af',base/'aiaa3201/runs/course_p3_af_v1'),('old_member_b',base/'aiaa3201-member-b-baselines/runs')]:
 result['cache_inventory'][name]=dict(path=str(p),exists=p.exists(),npz_count=sum(1 for _ in p.rglob('*.npz')),npy_count=sum(1 for _ in p.rglob('*.npy')))
p=base/'aiaa3201-mvtec-ad-baselines/runs/course_p1p2_mvtec_ad_v1'
from collections import Counter
result['cache_inventory']['mvtec']=dict(path=str(p),npz_by_directory=dict(Counter(str(x.relative_to(p)).split('/')[0] for x in p.rglob('*.npz'))))
for config in sorted((p/'predictions').iterdir()):
 # One lexicographic metadata entry per configuration: integrity probe, not a performance cohort.
 meta=next(iter(sorted(config.rglob('*.json'))));m=json.loads(meta.read_text());arr=meta.with_suffix('.npz')
 assert hashlib.sha256(arr.read_bytes()).hexdigest()==m['map_sha256']
 with np.load(arr,allow_pickle=False) as a:
  assert a['map'].shape==(448,448) and np.isfinite(a['map']).all()
  shapes={k:list(a[k].shape) for k in a.files}
 result['map_samples'].append(dict(configuration=config.name,image=m['image'],role=m['role'],path=str(arr),sha256=m['map_sha256'],protocol_sha256=m['protocol_sha256'],manifest_sha256=m['manifest_sha256'],keys=shapes))
print(json.dumps(result))
'''
code='REQUEST='+repr(request)+'\n'+remote
completed=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','kliang-server','/data/disk1/home/kgliang033/venvs/aiaa3201-p1p2/bin/python -'],input=code,text=True,capture_output=True,timeout=240)
if completed.returncode:raise RuntimeError(completed.stderr)
r=json.loads(completed.stdout);gt={x['image']:x for x in r['gt']}
with gzip.open(components,'rt') as f:cc=[x for x in csv.DictReader(f) if x['arm']=='Amulti']
assert len(cc)==7200
for c in cc:
 g=gt[c['image']];visible=[v>0 for v in g['shift_retained']] if c['condition']=='shift_12_m8' else [True]*len(g['areas'])
 assert sum(visible)==int(c['regions'])
 assert sum(v and a<=196 for v,a in zip(visible,g['equivalent448']))==int(c['small_regions'])
loss=[]
for x in csv.DictReader(predictions.open()):
 if int(x['label']) and int(x['small_hits']) and int(x['EA203']) and not int(x['JOINT203']):
  g=gt[x['image']];vis=[v>0 for v in g['shift_retained']] if x['condition']=='shift_12_m8' else [True]*len(g['areas'])
  candidates=[i for i,(v,a) in enumerate(zip(vis,g['equivalent448'])) if v and a<=196]
  hits=int(x['small_hits']);assert hits<=len(candidates)
  loss.append(dict(image=x['image'],condition=x['condition'],seed=int(x['seed']),small_hits=hits,small_candidates=len(candidates),identities_resolved=hits==len(candidates),candidate_original_areas=[g['areas'][i] for i in candidates],candidate_equivalent_areas=[g['equivalent448'][i] for i in candidates]))
resolved=[x for x in loss if x['identities_resolved']]
r.update(status='CPU_ASSET_AND_GT_AUDIT_PASS',date='2026-11-02',new_inference=False,source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),manifest,inventory,components,predictions]},component_rows_matched=len(cc),loss_rows=loss)
r['summary']=dict(gt_masks_verified=len(gt),loss_decisions=len(loss),unique_loss_images=len({x['image'] for x in loss}),loss_region_hits=sum(x['small_hits'] for x in loss),resolved_loss_decisions=len(resolved),resolved_loss_hits=sum(x['small_hits'] for x in resolved),unresolved_loss_hits=sum(x['small_hits'] for x in loss if not x['identities_resolved']),resolved_original_single_pixel_hits=sum(a==1 for x in resolved for a in x['candidate_original_areas']),resolved_equivalent_le_one_hits=sum(a<=1 for x in resolved for a in x['candidate_equivalent_areas']),all_images_connectivity_changes=sum(x['components4']!=x['components8'] for x in gt.values()),all_images_resize_component_count_changes=sum(x['components448']!=x['components8'] for x in gt.values()))
r['limitations']=['GT-only geometry audit does not establish annotation correctness or industrial severity.','Resolved identities require every visible small component to be hit; partial-hit cases remain ambiguous.','Counts refer to repeated conditions/seeds, not unique physical defects.','29 MVTec integrity samples are not full cache verification or cross-dataset mechanism replication.','No map threshold, coverage or IoU criterion was searched or evaluated.']
(OUT/'story_asset_audit.json').write_text(json.dumps(r,indent=2)+'\n')
print(json.dumps(r['summary'],indent=2));print(json.dumps(r['cache_inventory'],indent=2));print('MVTec map samples',len(r['map_samples']))
