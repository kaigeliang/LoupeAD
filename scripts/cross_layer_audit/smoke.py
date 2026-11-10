"""Four-view calibration-only extractor qualification; never resumes/retries."""
import hashlib,json,os,resource,sys,time,traceback
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='6',OPENBLAS_NUM_THREADS='6',MKL_NUM_THREADS='6',NUMEXPR_NUM_THREADS='6',XFORMERS_DISABLED='1')
import numpy as np
from .taps import extract_taps,compare_l12
from .inspect_assets import sha,read
ROOT=Path(__file__).resolve().parents[2]
SOURCE=Path('/data/disk1/home/kgliang033/projects/aiaa3201')
BASE=Path('/data/disk1/home/kgliang033/runs/crop_fusion_pilot_v1_20261104/attempt03/features')
DATA={'visa_old':SOURCE/'data/visa_course/raw','visa_new':Path('/data/disk1/home/kgliang033/projects/aiaa3201-member-b-baselines/data/visa12/raw'),'mvtec_ad':Path('/data/disk1/home/kgliang033/projects/aiaa3201-mvtec-ad-baselines/data/mvtec_ad/raw')}

def dump(p,v):
 p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');os.replace(tmp,p)
def validate_contract(c):
 if c.get('execution_permitted') is not True or not c.get('user_authorization'):raise PermissionError('Explicit user authorization required')
 if c['status']!='AUTHORIZED_A2_SMOKE' or c['layers']!=[3,6,9,12] or c['max_views']!=4 or c['l12_atol']!=2e-5 or c['l12_rtol']!=0:raise ValueError('Frozen A.2 contract mismatch')
 if len(c['views'])!=4 or len({(x['dataset'],x['class_name']) for x in c['views']})!=4 or any(x['role']!='calibration' or x['angle']!=0 for x in c['views']):raise ValueError('Only four distinct normal calibration images')
 required={'research/outputs/cross_layer_evidence_audit_v1/smoke_proposal.json','research/outputs/cross_layer_evidence_audit_v1/stagea_attempt02/layer_asset_manifest.json'}
 if set(c['inputs'])!=required:raise ValueError('Frozen input set mismatch')
 for k,v in c['inputs'].items():
  if sha(ROOT/k)!=v:raise ValueError('Frozen input changed '+k)
 proposal=read(ROOT/'research/outputs/cross_layer_evidence_audit_v1/smoke_proposal.json')
 if c['views']!=proposal['views']:raise ValueError('Authorized view identity mismatch')
 if {(v['dataset'],v['class_name']) for v in c['views']}!={('visa','candle'),('visa','pcb1'),('mvtec_ad','capsule'),('mvtec_ad','carpet')}:raise ValueError('Class set mismatch')
 manifest=read(ROOT/'research/outputs/cross_layer_evidence_audit_v1/stagea_attempt02/layer_asset_manifest.json');index={e['key']:e for e in manifest['entries']}
 for v in c['views']:
  path=Path(v['image'])
  if path.is_absolute() or '..' in path.parts:raise ValueError('Unsafe image path')
  e=index.get(v['key'])
  if not e or any(e[k]!=value for k,value in v.items()):raise ValueError('View differs from pinned manifest')
 if c['max_seconds']>600 or c['max_gpu_gib']>8 or c['max_ram_gib']>16 or c['max_disk_gib']>1:raise ValueError('Budget exceeds ceiling')
 for k in ('max_seconds','max_gpu_gib','max_ram_gib','max_disk_gib'):
  if c[k]<=0:raise ValueError('Nonpositive budget')
 if sha(ROOT/'scripts/cross_layer_audit/taps.py')!=c['taps_sha256'] or sha(Path(__file__))!=c['runner_sha256']:raise ValueError('Source identity')
 if sha(ROOT/'research/course/source_snapshots.json')!=c['source_snapshots_sha256']:raise ValueError('Snapshot identity')

def main(contract_path):
 c=read(contract_path);validate_contract(c)
 # Contract is checked before output creation, model, GPU, or image access.
 out=Path(c['output']);out.mkdir(parents=True,exist_ok=False);start=time.monotonic();rows=[];ledger=[]
 def check():
  if time.monotonic()-start>c['max_seconds']:raise RuntimeError('Wall time cap')
  rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
  if rss>c['max_ram_gib']*2**30:raise RuntimeError('RAM cap')
  if sum(p.stat().st_size for p in out.rglob('*') if p.is_file())>c['max_disk_gib']*2**30:raise RuntimeError('Disk cap')
 try:
  snaps=read(ROOT/'research/course/source_snapshots.json')
  for repo in ('AnomalyDINO','dinov2'):
   for name,h in snaps[repo]['files'].items():
    check()
    if sha(SOURCE/'third_party'/repo/name)!=h:raise RuntimeError('Source mismatch '+repo+'/'+name)
  weight=SOURCE/'weights/dinov2_vits14_pretrain.pth'
  if sha(weight)!=c['weight_sha256']:raise RuntimeError('Weight mismatch')
  import cv2,torch
  from unittest.mock import patch
  torch.set_num_threads(6);cv2.setNumThreads(1)
  if not torch.cuda.is_available():raise RuntimeError('GPU unavailable')
  # Restrict to the device pinned before the run, not a guessed index.
  if str(torch.cuda.get_device_properties(0).uuid)!=c['gpu_uuid']:raise RuntimeError('GPU UUID differs')
  torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
  torch.cuda.set_per_process_memory_fraction(min(.99,c['max_gpu_gib']*2**30/torch.cuda.get_device_properties(0).total_memory),0)
  sys.path[:0]=[str(SOURCE/'third_party/dinov2'),str(SOURCE/'third_party/AnomalyDINO')]
  from dinov2.hub.backbones import dinov2_vits14
  from src.backbones import DINOv2Wrapper
  def load(repo,name,*args,**kwargs):
   if (repo,name)!=('facebookresearch/dinov2','dinov2_vits14'):raise ValueError('Wrong model')
   model=dinov2_vits14(pretrained=False);model.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True),strict=True);return model.eval().requires_grad_(False)
  with patch('torch.hub.load',load):wrapper=DINOv2Wrapper('dinov2_vits14','cuda:0',448,False)
  torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
  for view in c['views']:
   check();p=DATA['mvtec_ad']/view['image'] if view['dataset']=='mvtec_ad' else DATA['visa_old']/view['image']
   if not p.exists() and view['dataset']=='visa':p=DATA['visa_new']/view['image']
   if sha(p)!=view['image_sha256']:raise RuntimeError('RGB identity mismatch')
   bgr=cv2.imread(str(p),cv2.IMREAD_COLOR)
   if bgr is None:raise RuntimeError('RGB decode failure')
   rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);tensor,grid=wrapper.prepare_image(rgb)
   if tensor.dtype!=torch.float32 or list(grid)!=view['grid'] or hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()!=view['input_sha256']:raise RuntimeError('Prepared input identity')
   baseline=BASE/(view['key']+'.npz')
   if sha(baseline)!=view['sha256']:raise RuntimeError('Final cache hash mismatch')
   with np.load(baseline,allow_pickle=False) as z:
    expected=z['features'].copy()
    if str(z['input_sha256'])!=view['input_sha256'] or list(z['grid'])!=view['grid']:raise RuntimeError('Baseline cache identity')
   if len(ledger)>=4:raise RuntimeError('Forward limit')
   ledger.append({'key':view['key'],'status':'STARTED'});dump(out/'forward_ledger.json',ledger)
   torch.cuda.synchronize();t0=time.monotonic();features=extract_taps(wrapper.model,tensor.unsqueeze(0).to('cuda:0'),grid,authorized=True);torch.cuda.synchronize();seconds=time.monotonic()-t0
   parity=compare_l12(features[12],expected,atol=c['l12_atol']);check()
   gpu_alloc=torch.cuda.max_memory_allocated();gpu_reserved=torch.cuda.max_memory_reserved()
   if max(gpu_alloc,gpu_reserved)>c['max_gpu_gib']*2**30:raise RuntimeError('GPU memory cap')
   dest=out/(view['key']+'.npz');np.savez_compressed(dest,**{'L'+str(i):features[i] for i in (3,6,9,12)},grid=np.array(grid,dtype=np.int32),input_sha256=np.array(view['input_sha256']))
   with np.load(dest,allow_pickle=False) as z:
    for i in (3,6,9,12):
     if not np.array_equal(z['L'+str(i)],features[i]):raise RuntimeError('Saved array verification failure')
   digest=sha(dest);ledger[-1]['status']='VERIFIED';dump(out/'forward_ledger.json',ledger)
   rows.append({'view':view,'file':dest.name,'sha256':digest,'grid':list(grid),'feature_shapes':{str(i):list(features[i].shape) for i in (3,6,9,12)},'dtype':'float32','l12':parity,'forward_seconds':seconds,'gpu_peak_allocated_bytes':gpu_alloc,'gpu_peak_reserved_bytes':gpu_reserved})
   dump(out/'progress.json',{'rows':rows,'forward_calls_started':len(ledger)});print('QUALIFIED',view['dataset'],view['class_name'],parity['max_abs_error'],flush=True)
  if len(rows)!=4:raise RuntimeError('Incomplete four images')
  check();result={'status':'A2_SMOKE_PASS','rows':rows,'forward_calls':len(ledger),'model':'dinov2_vits14','layers_one_based':[3,6,9,12],'norm':'final LayerNorm, raw float32; no row L2','contract_sha256':sha(contract_path),'source_snapshots_sha256':c['source_snapshots_sha256'],'gpu_uuid':c['gpu_uuid'],'gpu_name':torch.cuda.get_device_name(0),'wall_seconds':time.monotonic()-start,'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated(),'gpu_peak_reserved_bytes':torch.cuda.max_memory_reserved(),'training_updates':0,'gt_decodes':0,'test_views':0,'reuse':'These saved arrays qualify for later use only under an independently frozen compatible execution contract.'}
  dump(out/'qualification.json',result)
 except BaseException:
  dump(out/'failure.json',{'status':'STOPPED_NO_AUTORETRY','forward_calls_started':len(ledger),'error':traceback.format_exc(),'wall_seconds':time.monotonic()-start});raise
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--contract',type=Path,required=True);main(p.parse_args().contract)
