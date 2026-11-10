"""Prepare for authorized seed-reference extraction; disabled contracts cannot run."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='6'
os.environ['XFORMERS_DISABLED']='1'
import hashlib,json,resource,time
from pathlib import Path
import numpy as np
from .state import Ledger
from .taps import extract_taps,compare_l12
from .smoke import SOURCE,dump
from .inspect_assets import sha

ROOT=Path(__file__).resolve().parents[2]
def read(p):return json.loads(Path(p).read_text())
def require(x,message):
 if not x:raise RuntimeError(message)

def validate(c):
 require(c.get('execution_permitted') is True and isinstance(c.get('user_authorization'),str) and bool(c['user_authorization']),'explicit GPU authorization required')
 require(c.get('status')=='AUTHORIZED_SEED_REFERENCE_EXTRACTION' and c.get('max_forwards')==260 and c.get('qualification_views')==4 and c.get('reference_views')==256 and c.get('batch_size')==1 and c.get('auto_retry') is False,'execution scope')
 require(c.get('l12_atol')==2e-5 and c.get('l9_atol')==2e-5 and c.get('rtol')==0,'parity limits')
 for k,limit in [('max_seconds',7200),('max_gpu_gib',8),('max_ram_gib',16),('max_disk_gib',12)]:require(isinstance(c.get(k),(int,float)) and 0<c[k]<=limit,'budget '+k)
 require(isinstance(c.get('gpu_uuid'),str) and c['gpu_uuid'].startswith('GPU-'),'GPU identity')
 require(Path(c['output']).is_absolute() and Path(c['output']).name=='attempt01','fresh output')
 expected={'scripts/cross_layer_audit/seed_extract.py','scripts/cross_layer_audit/taps.py','scripts/cross_layer_audit/state.py','scripts/cross_layer_audit/smoke.py','scripts/cross_layer_audit/inspect_assets.py','research/course/source_snapshots.json','research/course/crop_fusion_v2/selection_manifest.json','research/outputs/context_mixture_pilot_v1/contract.json','research/outputs/cross_layer_evidence_audit_v1/full_execution_contract.attempt01.json','research/outputs/cross_layer_seed_stability_v1/reference_preflight.json','research/outputs/cross_layer_evidence_audit_v1/a4_attempt01/layer_feature_manifest.json','research/outputs/cross_layer_evidence_audit_v1/a4_attempt01/extraction_seal.json'}
 require(set(c.get('inputs',{}))==expected,'input set')
 for name in expected:require(sha(ROOT/name)==c['inputs'][name],'input SHA '+name)
 return c

def main(contract_path):
 start=time.monotonic();contract_path=Path(contract_path);c=validate(read(contract_path));identity=sha(contract_path)
 require(time.monotonic()-start<c['max_seconds'],'startup wall budget')
 old=read(ROOT/'research/outputs/cross_layer_evidence_audit_v1/full_execution_contract.attempt01.json');require(c['weight_sha256']==old['weight_sha256'] and c['inputs']['research/course/source_snapshots.json']==old['inputs']['research/course/source_snapshots.json'],'A4 frozen model identity')
 pre=read(ROOT/'research/outputs/cross_layer_seed_stability_v1/reference_preflight.json');refs=pre['views'];require(len(refs)==256 and len({r['key'] for r in refs})==256,'reference coverage')
 a4=read(ROOT/'research/outputs/cross_layer_evidence_audit_v1/a4_attempt01/layer_feature_manifest.json')['records'];seal=read(ROOT/'research/outputs/cross_layer_evidence_audit_v1/a4_attempt01/extraction_seal.json');require(seal['feature_manifest_sha256']==c['inputs']['research/outputs/cross_layer_evidence_audit_v1/a4_attempt01/layer_feature_manifest.json'] and seal['contract_sha256']==c['inputs']['research/outputs/cross_layer_evidence_audit_v1/full_execution_contract.attempt01.json'],'A4 seal')
 selection=read(ROOT/'research/course/crop_fusion_v2/selection_manifest.json');scope=read(ROOT/'research/outputs/context_mixture_pilot_v1/contract.json')['scope'];expected=set()
 for sc in scope:
  ds,cl=sc['dataset'],sc['class_name'];sel=selection['datasets'][ds]['classes'][cl];require(sel['references']['4']['0']==sc['reference'] and sel['calibration']==sc['calibration'],'seed0 source or calibration')
  for seed in (1,2):
   images=sel['references']['4'][str(seed)];require(len(set(images))==4 and not (set(images)&set(sc['calibration'])),'reference selection')
   for im in images:
    for angle in range(0,360,45):expected.add((ds,cl,seed,im,angle,hashlib.sha256(f'{ds}|{im}|{angle}|whole'.encode()).hexdigest()[:24]))
 actual={(r['dataset'],r['class_name'],r['seed'],r['image'],r['angle'],r['key']) for r in refs};require(len(expected)==256 and actual==expected,'frozen reference view identities')
 classes=sorted({(r['dataset'],r['class_name']) for r in refs});require(len(classes)==4,'class count')
 qual=[]
 for ds,cl in classes:
  matches=[r for r in a4 if (r['view']['dataset'],r['view']['class_name'],r['view']['role'],r['view']['angle'])==(ds,cl,'reference',45)]
  require(len(matches)==4,'qualification set');qual.append(sorted(matches,key=lambda r:r['view']['image'])[0])
 allowed=['qual_'+r['view']['key'] for r in qual]+[r['key'] for r in refs];require(len(set(allowed))==260,'ledger identities')
 out=Path(c['output'])
 def check():
  require(time.monotonic()-start<c['max_seconds'],'wall budget')
  require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<c['max_ram_gib']*2**30,'RAM budget')
  if out.exists():require(sum(p.stat().st_size for p in out.rglob('*') if p.is_file())<c['max_disk_gib']*2**30,'disk budget')
 with Ledger(out,identity,allowed,260,check=check) as ledger:
  snaps=read(ROOT/'research/course/source_snapshots.json')
  for repo in ('AnomalyDINO','dinov2'):
   for name,h in snaps[repo]['files'].items():check();require(sha(SOURCE/'third_party'/repo/name)==h,'source SHA')
  weight=SOURCE/'weights/dinov2_vits14_pretrain.pth';require(sha(weight)==c['weight_sha256'],'weight SHA')
  import cv2,torch,sys
  from unittest.mock import patch
  torch.set_num_threads(6);cv2.setNumThreads(1);require(torch.cuda.is_available() and 'GPU-'+str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')==c['gpu_uuid'],'GPU UUID')
  torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.cuda.set_per_process_memory_fraction(min(.99,c['max_gpu_gib']*2**30/torch.cuda.get_device_properties(0).total_memory),0)
  sys.path[:0]=[str(SOURCE/'third_party/dinov2'),str(SOURCE/'third_party/AnomalyDINO')]
  from dinov2.hub.backbones import dinov2_vits14
  from src.backbones import DINOv2Wrapper
  from src.utils import rotate_image
  def load(repo,name,*args,**kwargs):
   require((repo,name)==('facebookresearch/dinov2','dinov2_vits14'),'model')
   model=dinov2_vits14(pretrained=False);model.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True),strict=True);return model.eval().requires_grad_(False)
  with patch('torch.hub.load',load):wrapper=DINOv2Wrapper('dinov2_vits14','cuda:0',448,False)
  torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
  def run(row,key,expected=None):
   check();p=Path(row['path']);require(p.is_absolute() and sha(p)==row['sha256'],'reference RGB hash')
   bgr=cv2.imread(str(p),cv2.IMREAD_COLOR);require(bgr is not None,'image decode');rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);rgb=rotate_image(rgb,row['angle']) if row['angle'] else rgb
   tensor,grid=wrapper.prepare_image(rgb);input_sha=hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest();require(list(grid)==row['grid'],'grid mismatch')
   if expected is not None:require(input_sha==expected['view']['input_sha256'] and sha(expected['path'])==expected['feature_sha256'],'A4 qualification input')
   ledger.begin(key);t0=time.monotonic();arr=extract_taps(wrapper.model,tensor.unsqueeze(0).to('cuda:0'),grid,authorized=True);torch.cuda.synchronize();seconds=time.monotonic()-t0;result={}
   if expected is not None:
    with np.load(expected['path'],allow_pickle=False) as z:
     for layer in (9,12):
      old=z['L'+str(layer)];require(arr[layer].shape==old.shape and old.dtype==np.float32 and np.isfinite(old).all(),'qualification tensor compatibility')
      diff=np.abs(arr[layer].astype(np.float64)-old.astype(np.float64));result[str(layer)]={'max_abs_error':float(diff.max()),'mean_abs_error':float(diff.mean()),'fraction_over_2e-5':float(np.mean(diff>2e-5))}
    if any(result[str(layer)]['max_abs_error']>c['l9_atol' if layer==9 else 'l12_atol'] for layer in (9,12)):
     dump(out/'qualification_failure.json',{'status':'QUALIFICATION_FAILED_STOP_NO_RETRY','key':key,'contract_sha256':identity,'parity':result});raise RuntimeError('GPU qualification parity mismatch')
   require(max(torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved())<=c['max_gpu_gib']*2**30,'GPU memory budget')
   pending=out/(key+'.pending')
   with pending.open('xb') as f:np.savez_compressed(f,L9=arr[9],L12=arr[12],grid=np.asarray(grid,np.int32),input_sha256=np.array(input_sha));f.flush();os.fsync(f.fileno())
   with np.load(pending,allow_pickle=False) as z:
    require(list(z['grid'])==list(grid) and str(z['input_sha256'])==input_sha,'saved identity')
    for layer in (9,12):require(z['L'+str(layer)].dtype==np.float32 and z['L'+str(layer)].shape==(grid[0]*grid[1],384) and np.isfinite(z['L'+str(layer)]).all(),'saved tensor')
   check();ledger.commit(key,pending,{'input_sha256':input_sha,'forward_seconds':seconds,'parity':result});print('COMMITTED',len(ledger.data['rows']),'/260',flush=True)
  from .smoke import DATA
  for item in qual:
   v=item['view'];p=DATA['mvtec_ad']/v['image'] if v['dataset']=='mvtec_ad' else DATA['visa_old']/v['image']
   if not p.exists() and v['dataset']=='visa':p=DATA['visa_new']/v['image']
   run({'path':str(p),'sha256':v['image_sha256'],'grid':v['grid'],'angle':v['angle']},'qual_'+v['key'],item)
  require(len(ledger.data['rows'])==4,'qualification incomplete')
  dump(out/'qualification_seal.json',{'status':'FOUR_CLASS_ROTATED_GPU_QUALIFICATION_PASS','contract_sha256':identity,'qualified_keys':[r['key'] for r in ledger.data['rows']]});check()
  for r in refs:run(r,r['key'])
  ledger.verify(check=check);require(len(ledger.data['rows'])==260 and sha(contract_path)==identity,'completion ledger')
  records=[{'view':r,'path':str(out/(r['key']+'.npz')),'feature_sha256':next(q['sha256'] for q in ledger.data['rows'] if q['key']==r['key'])} for r in refs]
  dump(out/'reference_feature_manifest.json',{'status':'REFERENCES_EXTRACTED_REQUIRES_INDEPENDENT_AUDIT','contract_sha256':identity,'records':records,'qualification_seal_sha256':sha(out/'qualification_seal.json')})
  check();dump(out/'extraction_seal.json',{'status':'REFERENCE_EXTRACTION_REQUIRES_INDEPENDENT_AUDIT','contract_sha256':identity,'qualification_seal_sha256':sha(out/'qualification_seal.json'),'ledger_sha256':sha(out/'ledger.json'),'manifest_sha256':sha(out/'reference_feature_manifest.json'),'forward_calls':260,'test_or_gt_reads':0,'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated(),'gpu_peak_reserved_bytes':torch.cuda.max_memory_reserved(),'wall_seconds':time.monotonic()-start})
  try:check()
  except BaseException:
   os.rename(out/'extraction_seal.json',out/'extraction_seal.budget_exceeded.json');raise
if __name__=='__main__':
 import sys
 main(sys.argv[1])
