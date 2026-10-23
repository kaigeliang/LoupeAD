"""Resume numerical-parity stops without changing frozen scoring functions or data.
Original sources/protocol remain byte-identical. This signed wrapper changes only
parity verification, skips completed GPU work, and restores full cost accounting.
"""
import argparse,json,time,shutil,os
from pathlib import Path
import numpy as np
import run as original
import numerical_parity_audit as audit
R=Path(__file__).resolve().parent
read,save,sha=original.read,original.save,original.sha
WRAPPER_FILES=('resume_after_parity.py','numerical_parity_audit.py')
def bindings():return {n:sha(R/n) for n in WRAPPER_FILES}
def prepare(worker):
 original.verify();assert not (R/'score_receipt.json').exists()
 planpath=R/f'resume_{worker}_plan.json';assert not planpath.exists()
 fail=read(R/f'score_{worker}_failure.json')
 assert 'CLEAN_ADP_PARITY' in fail['error'] and fail['source_sha256']==original.sources()
 progress=read(R/f'progress_{worker}.json')
 classes=original.WORKERS[worker];last=classes.index(progress['class_name']);reuse=classes[:last+1]
 assert progress['stage']=='SCORE_MAPS'
 priorseconds=fail['time_unix']-(progress['time_unix']-progress['elapsed_seconds'])
 assert 0<priorseconds<3600
 manifest=read(R/'assets/manifest.json');inputs={};groups=[];backup_json_artifacts={}
 backup=R/'resume_history'/f'worker_{worker}';backup.mkdir(parents=True,exist_ok=False)
 for cls in reuse:
  for seed in original.SEEDS:
   name=f'{cls}_s{seed}';d=R/'groups'/name;dest=backup/name;dest.mkdir()
   idx=read(d/'index.json');expect=[dict(**r,seed=seed) for r in manifest['records'] if r['class_name']==cls];assert idx==expect
   maps=np.load(d/'rawmaps.npy',mmap_mode='r');tops=np.load(d/'native_top.npy',mmap_mode='r')
   assert maps.shape==(len(idx),3,448,448) and tops.shape==(len(idx),)
   for i in range(len(idx)):assert np.isfinite(maps[i]).all() and np.isfinite(tops[i])
   for f in d.iterdir():
    if f.is_file():
     inputs[str(f.relative_to(R))]=sha(f)
     if f.suffix=='.json':
      shutil.copy2(f,dest/f.name);backup_json_artifacts[str(f.relative_to(R))]=dict(path=str((dest/f.name).relative_to(R)),sha256=sha(dest/f.name))
   groups.append(name)
 for n in (f'score_{worker}_failure.json',f'progress_{worker}.json',f'worker_{worker}.log'):
  shutil.copy2(R/n,backup/n);inputs[str((backup/n).relative_to(R))]=sha(backup/n)
 forwards=sum(9*(100+4*len(manifest['classes'][c]['test']))+72*len(set(x for seed in original.SEEDS for x in manifest['classes'][c]['references'][str(seed)])) for c in reuse)
 save(planpath,dict(status='FROZEN_BEFORE_RESUME_AND_GT_EVALUATION',worker=worker,reason='Fixed P-score tolerance ignored amplification by small normal IQR; replace only audit with raw-bounded propagation and exact decision equality',scientific_method_changed=False,thresholds_changed=False,GT_decodes=0,protocol_sha256=sha(R/'protocol.json'),original_sources=original.sources(),wrapper_sources=bindings(),reused_classes=reuse,reused_groups=groups,remaining_classes=classes[last+1:],prior_worker_elapsed_seconds=priorseconds,prior_forward_images=forwards,inputs=inputs,backup_json_artifacts=backup_json_artifacts,created_unix=time.time()))
 print(json.dumps({'status':'RESUME_PLAN_FROZEN','worker':worker,'reuse':reuse,'remaining':classes[last+1:],'prior_seconds':priorseconds}),flush=True)
def clean_parity(seed,index,directory,base,loc):
 return audit.clean_adp_parity(seed,index,directory,base,loc)
def pilot_parity(cls,seed,index,raw,directory):
 return audit.pilot_parity(cls,seed,index,raw,directory)
def run(worker):
 original.verify();plan=read(R/f'resume_{worker}_plan.json')
 assert plan['status']=='FROZEN_BEFORE_RESUME_AND_GT_EVALUATION' and plan['wrapper_sources']==bindings() and plan['original_sources']==original.sources()
 assert plan['protocol_sha256']==sha(R/'protocol.json')
 for n,h in plan['inputs'].items():assert sha(R/n)==h,n
 for a in plan['backup_json_artifacts'].values():assert sha(R/a['path'])==a['sha256']
 start=time.perf_counter();manifest=read(R/'assets/manifest.json');parities=[];clean=[];costs=[]
 for cls in plan['reused_classes']:
  spec=manifest['classes'][cls];base=np.load(R/'assets/clean_baseline'/f'{cls}.npz');loc=original.clean_lookup(spec)
  for seed in original.SEEDS:
   d=R/'groups'/f'{cls}_s{seed}';idx=read(d/'index.json');maps=np.load(d/'rawmaps.npy',mmap_mode='r');tops=np.load(d/'native_top.npy',mmap_mode='r')
   original.score_group(d,idx,maps,tops,read(R/'protocol.json'))
   clean.append(dict(class_name=cls,**clean_parity(seed,idx,d,base,loc)))
   p=pilot_parity(cls,seed,idx,maps,d)
   if p:parities.append(p)
  costs.append(dict(class_name=cls,reused_complete_maps=True,unique_queries=100+4*len(spec['test']),bank_receipt='Original process bank hashes were not written before audit stop; exact source/reference inputs remain frozen',numerical_audit='Raw scalar/render parity and bounded P error verified'))
 original.clean_adp_parity=clean_parity;original.pilot_parity=pilot_parity
 remaining=list(plan['remaining_classes']);original.WORKERS[worker]=remaining
 verify_original=original.verify
 def remaining_budget():
  p=verify_original();p['worker_gpu_wallclock_cap_seconds']-=plan['prior_worker_elapsed_seconds']+(time.perf_counter()-start)
  assert p['worker_gpu_wallclock_cap_seconds']>0
  return p
 original.verify=remaining_budget
 if remaining:original.score(worker);receipt=read(R/f'worker_{worker}_receipt.json')
 else:receipt=dict(status='COMPLETE',worker=worker,groups=[],new_forward_images=0,pilot_parity=[],clean_adp_parity=[],costs=[],wall_seconds=0,peak_gpu_allocated_bytes=None,protocol_sha256=sha(R/'protocol.json'),source_sha256=original.sources())
 receipt['groups']=plan['reused_groups']+receipt['groups'];receipt['new_forward_images']+=plan['prior_forward_images']
 receipt['pilot_parity']=parities+receipt['pilot_parity'];receipt['clean_adp_parity']=clean+receipt['clean_adp_parity'];receipt['costs']=costs+receipt['costs']
 receipt['resume_wall_seconds']=time.perf_counter()-start;receipt['prior_attempt_wall_seconds']=plan['prior_worker_elapsed_seconds'];receipt['wall_seconds']=receipt['resume_wall_seconds']+receipt['prior_attempt_wall_seconds']
 receipt['resume_plan_sha256']=sha(R/f'resume_{worker}_plan.json');receipt['execution_wrapper_sources']=bindings();receipt['reused_maps_no_extra_GPU_forwards']=True;receipt['prior_peak_gpu_allocated_not_recorded']=True
 for n,h in plan['inputs'].items():
  if n.startswith('groups/') and n.endswith(('rawmaps.npy','native_top.npy','index.json')):assert sha(R/n)==h,('REUSED_RAW_CHANGED',n)
 save(R/f'worker_{worker}_receipt.json',receipt);original.log('WORKER_COMPLETE_RESUMED',worker,forwards=receipt['new_forward_images'],seconds=receipt['wall_seconds'])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','run']);p.add_argument('--worker',choices=['0','1'],required=True);a=p.parse_args()
 try:globals()[a.command](a.worker)
 except Exception as e:
  save(R/f'resume_{a.worker}_failure.json',dict(status='FAILED',error=repr(e),time_unix=time.time()));raise
