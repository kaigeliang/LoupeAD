"""Future 583-view extraction; requires separately authorized immutable contract.

Not executed by Stage A. Single view/forward; STARTED without COMMITTED stops
resume, as actual GPU consumption is then ambiguous. Original caches stay read-only.
"""
import os,sys,time,hashlib,resource,traceback
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='6',OPENBLAS_NUM_THREADS='6',MKL_NUM_THREADS='6',NUMEXPR_NUM_THREADS='6',XFORMERS_DISABLED='1')
import numpy as np
from . import prepare_full
from .smoke import SOURCE,DATA,BASE,dump
from .inspect_assets import ROOT,sha,read
from .state import Ledger
from .taps import extract_taps,compare_l12

def validate(c):
 if c.get('execution_permitted') is not True or not c.get('user_authorization'):raise PermissionError('Full extraction requires separate explicit authorization')
 if c.get('status')!='AUTHORIZED_FULL_583' or c.get('layers')!=[3,6,9,12] or c.get('max_new_forwards')!=583 or c.get('l12_atol')!=2e-5 or c.get('l12_rtol')!=0:raise ValueError('Execution contract')
 if c.get('batch_size')!=1 or c.get('auto_retry') is not False:raise ValueError('Batch/retry contract')
 for k in ('max_seconds','max_gpu_gib','max_ram_gib','max_disk_gib'):
  if not isinstance(c.get(k),(int,float)) or not (0<c[k]<=dict(max_seconds=7200,max_gpu_gib=8,max_ram_gib=16,max_disk_gib=12)[k]):raise ValueError('Budget '+k)
 required=['scripts/cross_layer_audit/extract_features.py','scripts/cross_layer_audit/state.py','scripts/cross_layer_audit/prepare_full.py','scripts/cross_layer_audit/taps.py','scripts/cross_layer_audit/smoke.py','scripts/cross_layer_audit/inspect_assets.py','research/outputs/cross_layer_evidence_audit_v1/reuse_preflight01/reuse_plan.json','research/outputs/cross_layer_evidence_audit_v1/stagea_attempt02/layer_asset_manifest.json','research/outputs/cross_layer_evidence_audit_v1/a2_attempt01/qualification.json','research/outputs/cross_layer_evidence_audit_v1/a2_execution_contract.json','research/course/source_snapshots.json']
 if set(c.get('inputs',{}))!=set(required):raise ValueError('Frozen input set')
 for name in required:
  if sha(ROOT/name)!=c['inputs'][name]:raise ValueError('Frozen input hash '+name)
 a2=read(ROOT/'research/outputs/cross_layer_evidence_audit_v1/a2_execution_contract.json')
 stage=read(ROOT/'research/outputs/cross_layer_evidence_audit_v1/stagea_attempt02/layer_asset_manifest.json')
 if c.get('weight_sha256')!=a2['weight_sha256'] or c['weight_sha256']!=stage['sources']['weight']['sha256']:raise ValueError('Weight differs from qualified A.2')
 if c['inputs']['research/course/source_snapshots.json']!=a2['source_snapshots_sha256']:raise ValueError('Source snapshot differs from A.2')
 manifest_key='research/outputs/cross_layer_evidence_audit_v1/stagea_attempt02/layer_asset_manifest.json'
 reuse=read(ROOT/'research/outputs/cross_layer_evidence_audit_v1/reuse_preflight01/reuse_plan.json')
 if c['inputs'][manifest_key]!=a2['inputs'][manifest_key] or reuse['input_manifest_sha256']!=a2['inputs'][manifest_key]:raise ValueError('Cohort differs from A.2')
 if Path(c['output']).name!='attempt01' or not Path(c['output']).is_absolute():raise ValueError('Fresh bound output required')
 return c

def _validate_saved(path,row,atol,feature_sha):
 if sha(path)!=feature_sha or sha(row['path'])!=row['sha256']:raise ValueError('Feature or original cache hash mismatch')
 with np.load(path,allow_pickle=False) as z,np.load(row['path'],allow_pickle=False) as old:
  if set(z.files)!={'L3','L6','L9','L12','grid','input_sha256'} or list(z['grid'])!=row['grid'] or str(z['input_sha256'])!=row['input_sha256']:raise ValueError('Feature metadata')
  for layer in (3,6,9,12):
   v=z[f'L{layer}']
   if v.shape!=(row['grid'][0]*row['grid'][1],384) or v.dtype!=np.float32 or not np.isfinite(v).all():raise ValueError('Feature shape/dtype')
  compare_l12(z['L12'],old['features'],atol=atol)

def verify_complete(out,identity,ledger,index,bound):
 out=Path(out);seal=read(out/'extraction_seal.json');manifest_path=out/'layer_feature_manifest.json'
 if seal.get('status')!='FULL_EXTRACTION_COMPLETE_REQUIRES_REVIEW' or seal.get('contract_sha256')!=identity or seal.get('ledger_sha256')!=sha(out/'ledger.json') or seal.get('feature_manifest_sha256')!=sha(manifest_path):raise ValueError('Completed seal identity or hash')
 manifest=read(manifest_path);records=manifest.get('records',[]);smoke={r['key']:r for r in bound['smoke_reused']};committed={r['key']:r for r in ledger.data['rows']};expected=set(index)|set(smoke)
 if seal.get('new_forward_calls')!=len(index) or seal.get('unique_views')!=len(expected) or manifest.get('contract_sha256')!=identity or len(records)!=len(expected) or {r['view']['key'] for r in records}!=expected:raise ValueError('Completed cohort/contract')
 for r in records:
  key=r['view']['key']
  if key in committed:
   if r['view']!=index[key] or r['origin']!='full_extraction' or r['path']!=str(out/(key+'.npz')) or r['feature_sha256']!=committed[key]['sha256']:raise ValueError('Completed feature manifest mismatch')
  elif key in smoke:
   if r['origin']!='a2_smoke' or r['path']!=smoke[key]['path'] or r['feature_sha256']!=smoke[key]['sha256']:raise ValueError('Completed smoke mismatch')
  else:raise ValueError('Unrecognized completed view')
 return True

def run(contract_path,*,resume=False):
 run_started=time.time();c=validate(read(contract_path)); bound=read(ROOT/'research/outputs/cross_layer_evidence_audit_v1/reuse_preflight01/reuse_plan.json')
 # Revalidates four smoke NPZ against original inputs before any new image/model access.
 current=prepare_full.build_plan()
 if current!=bound:raise ValueError('Reuse plan changed')
 if time.time()-run_started>c['max_seconds']:raise RuntimeError('Preflight consumed wall budget')
 remaining=bound['remaining'];index={e['key']:e for e in remaining}
 if len(index)!=583 or len(bound['smoke_reused'])!=4:raise ValueError('Coverage mismatch')
 for e in remaining:
  p=Path(e['image'])
  if p.is_absolute() or '..' in p.parts or e['dataset'] not in ('visa','mvtec_ad'):raise ValueError('Unsafe input')
 identity=sha(contract_path);out=Path(c['output']);startup_time=time.time()
 def startup_check():
  lp=out/'ledger.json';created=read(lp).get('created_unix',startup_time) if lp.exists() else startup_time
  if time.time()-created>c['max_seconds']:raise RuntimeError('Cumulative wall budget')
  if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024>c['max_ram_gib']*2**30:raise RuntimeError('RAM budget')
 # Exclusive lock and crash ambiguity check precede all model and RGB access.
 with Ledger(out,identity,list(index),c['max_new_forwards'],resume=resume,check=startup_check,created_unix=run_started) as ledger:
  try:
   def check():
    if time.time()-ledger.data['created_unix']>c['max_seconds']:raise RuntimeError('Cumulative wall budget')
    if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024>c['max_ram_gib']*2**30:raise RuntimeError('RAM budget')
    if sum(p.stat().st_size for p in out.rglob('*') if p.is_file())>c['max_disk_gib']*2**30:raise RuntimeError('Disk budget')
   check()
   for saved in ledger.data['rows']:
    row=index[saved['key']];_validate_saved(out/(saved['key']+'.npz'),row,c['l12_atol'],saved['sha256']);check()
   # Do not change finished caches, even if a later run uses a different device.
   done={r['key'] for r in ledger.data['rows']}
   if len(done)==583:
    verify_complete(out,identity,ledger,index,bound)
    return
   snaps=read(ROOT/'research/course/source_snapshots.json')
   for repo in ('AnomalyDINO','dinov2'):
    for name,h in snaps[repo]['files'].items():
     check()
     if sha(SOURCE/'third_party'/repo/name)!=h:raise RuntimeError('Official source mismatch')
   weight=SOURCE/'weights/dinov2_vits14_pretrain.pth'
   if sha(weight)!=c['weight_sha256']:raise RuntimeError('Weight mismatch')
   import cv2,torch
   from unittest.mock import patch
   torch.set_num_threads(6);cv2.setNumThreads(1)
   if not torch.cuda.is_available() or str(torch.cuda.get_device_properties(0).uuid)!=c['gpu_uuid']:raise RuntimeError('Pinned GPU unavailable')
   torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
   torch.cuda.set_per_process_memory_fraction(min(.99,c['max_gpu_gib']*2**30/torch.cuda.get_device_properties(0).total_memory),0)
   sys.path[:0]=[str(SOURCE/'third_party/dinov2'),str(SOURCE/'third_party/AnomalyDINO')]
   from dinov2.hub.backbones import dinov2_vits14
   from src.backbones import DINOv2Wrapper
   from src.utils import rotate_image
   def load(repo,name,*args,**kwargs):
    if (repo,name)!=('facebookresearch/dinov2','dinov2_vits14'):raise ValueError('Unexpected model')
    model=dinov2_vits14(pretrained=False);model.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True),strict=True);return model.eval().requires_grad_(False)
   with patch('torch.hub.load',load):wrapper=DINOv2Wrapper('dinov2_vits14','cuda:0',448,False)
   torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
   for row in remaining:
    key=row['key']
    if key in done:continue
    check();image=DATA['mvtec_ad']/row['image'] if row['dataset']=='mvtec_ad' else DATA['visa_old']/row['image']
    if not image.exists() and row['dataset']=='visa':image=DATA['visa_new']/row['image']
    if sha(image)!=row['image_sha256'] or sha(row['path'])!=row['sha256']:raise RuntimeError('RGB/reference cache hash')
    bgr=cv2.imread(str(image),cv2.IMREAD_COLOR)
    if bgr is None:raise RuntimeError('RGB decode')
    rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);rgb=rotate_image(rgb,row['angle']) if row['angle'] else rgb
    tensor,grid=wrapper.prepare_image(rgb)
    if tensor.dtype!=torch.float32 or list(grid)!=row['grid'] or hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()!=row['input_sha256']:raise RuntimeError('Prepared input mismatch')
    with np.load(row['path'],allow_pickle=False) as z:
     if str(z['input_sha256'])!=row['input_sha256'] or list(z['grid'])!=row['grid']:raise RuntimeError('Original geometry/input mismatch')
     reference=z['features'].copy()
    check();ledger.begin(key);torch.cuda.synchronize();started=time.monotonic();features=extract_taps(wrapper.model,tensor.unsqueeze(0).to('cuda:0'),grid,authorized=True);torch.cuda.synchronize();forward_seconds=time.monotonic()-started
    parity=compare_l12(features[12],reference,atol=c['l12_atol']);check()
    if max(torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved())>c['max_gpu_gib']*2**30:raise RuntimeError('GPU budget')
    pending=out/(key+'.pending')
    with pending.open('xb') as f:
     np.savez_compressed(f,**{'L'+str(i):features[i] for i in (3,6,9,12)},grid=np.asarray(grid,np.int32),input_sha256=np.array(row['input_sha256']));f.flush();os.fsync(f.fileno())
    _validate_saved(pending,row,c['l12_atol'],sha(pending));ledger.commit(key,pending,{'l12':parity,'forward_seconds':forward_seconds,'gpu_uuid':c['gpu_uuid'],'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated(),'gpu_peak_reserved_bytes':torch.cuda.max_memory_reserved()});done.add(key)
    print('COMMITTED',len(done),'/',len(index),flush=True)
   if len(done)!=583:raise RuntimeError('Incomplete cohort')
   check()
   if sha(contract_path)!=identity or validate(read(contract_path))!=c or prepare_full.build_plan()!=bound:raise RuntimeError('Contract or smoke inputs changed during run')
   for repo in ('AnomalyDINO','dinov2'):
    for name,h in snaps[repo]['files'].items():
     check()
     if sha(SOURCE/'third_party'/repo/name)!=h:raise RuntimeError('Source changed during run')
   if sha(weight)!=c['weight_sha256']:raise RuntimeError('Weight changed during run')
   ledger.verify(check=check);check()
   records=[]
   for saved in ledger.data['rows']:
    e=index[saved['key']];records.append(dict(view=e,path=str(out/(saved['key']+'.npz')),feature_sha256=saved['sha256'],layer_shapes={str(i):[e['grid'][0]*e['grid'][1],384] for i in (3,6,9,12)},dtype='float32',metadata=saved['metadata'],origin='full_extraction'))
   full_index={e['key']:e for e in read(ROOT/'research/outputs/cross_layer_evidence_audit_v1/stagea_attempt02/layer_asset_manifest.json')['entries']}
   for saved in bound['smoke_reused']:
    e=full_index[saved['key']];records.append(dict(view=e,path=saved['path'],feature_sha256=saved['sha256'],layer_shapes={str(i):[e['grid'][0]*e['grid'][1],384] for i in (3,6,9,12)},dtype='float32',metadata={'l12':{'max_abs_error':saved['l12_max_abs_error'],'atol':0}},origin='a2_smoke'))
   if len(records)!=587 or len({r['view']['key'] for r in records})!=587:raise RuntimeError('Final coverage')
   dump(out/'layer_feature_manifest.json',{'status':'FULL_EXTRACTION_COMPLETE_REQUIRES_REVIEW','records':records,'contract_sha256':identity,'weight_sha256':c['weight_sha256'],'source_snapshots_sha256':c['inputs']['research/course/source_snapshots.json'],'frozen_input_and_code_sha256':c['inputs'],'tap_semantics':'get_intermediate_layers n=[2,5,8,11], norm=True, no row L2; float32','layers':[3,6,9,12]})
   peak_alloc=max((r['metadata'].get('gpu_peak_allocated_bytes',0) for r in ledger.data['rows']),default=0);peak_reserved=max((r['metadata'].get('gpu_peak_reserved_bytes',0) for r in ledger.data['rows']),default=0)
   check()
   dump(out/'extraction_seal.json',{'status':'FULL_EXTRACTION_COMPLETE_REQUIRES_REVIEW','contract_sha256':identity,'ledger_sha256':sha(out/'ledger.json'),'feature_manifest_sha256':sha(out/'layer_feature_manifest.json'),'new_forward_calls':583,'reused_smoke':bound['smoke_reused'],'unique_views':587,'gpu_uuid':c['gpu_uuid'],'peak_allocated_bytes_across_sessions':peak_alloc,'peak_reserved_bytes_across_sessions':peak_reserved,'training_updates':0,'gt_decodes':0})
   try:check()
   except BaseException:
    os.rename(out/'extraction_seal.json',out/'extraction_seal.budget_exceeded.json')
    raise
  except BaseException:
   failure={'status':'STOPPED_NO_AUTORETRY','time_unix':time.time(),'contract_sha256':identity,'ledger_rows':ledger.data['rows'],'error':traceback.format_exc()}
   dump(out/('failure-'+str(time.time_ns())+'-'+str(os.getpid())+'.json'),failure)
   raise
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--contract',type=Path,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();run(a.contract,resume=a.resume)
