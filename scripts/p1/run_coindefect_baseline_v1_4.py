"""Frozen development-only baseline; evaluates no new method or confirmation set."""
import argparse,hashlib,json,os,time
from pathlib import Path
from common import ROOT,OUT,CONFIG,sha256,save_json
from run_rotref_minimal import verify_transferred_pins,load_frozen_model,nearest_gpu
P=ROOT/'research/outputs/coindefect_baseline_v1_4/protocol.json'
MP=ROOT/'research/outputs/coindefect_development_materialization_v1_1/protocol.json'

def main():
 p=argparse.ArgumentParser();p.add_argument('--materialized',type=Path,required=True);p.add_argument('--audit',type=Path,required=True);p.add_argument('--neardup',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--execute-gpu',action='store_true');a=p.parse_args();protocol=json.loads(P.read_text());mp=json.loads(MP.read_text());base=a.materialized.resolve();manifest=json.loads((base/'manifest.json').read_text());config=json.loads(CONFIG.read_text())
 if sha256(__file__)!=protocol['runner_sha256'] or sha256(MP)!=manifest['materialization_protocol_sha256'] or sha256(ROOT/'scripts/p1/materialize_coindefect_development_v1_1.py')!=mp['materializer_sha256']:raise ValueError('INSTRUMENT_PIN')
 audit=json.loads(a.audit.read_text());audit_protocol=ROOT/'research/outputs/coindefect_materialization_audit_v1_1/protocol.json';ap=json.loads(audit_protocol.read_text())
 if audit['status']!='PASS_INDEPENDENT_PAYLOAD_ROLE_AUDIT' or audit['checked_images']!=540 or audit['manifest_sha256']!=sha256(base/'manifest.json') or audit['selection_sha256']!=manifest['selection_sha256'] or audit['archive_sha256']!=manifest['archive_sha256'] or audit['audit_protocol_sha256']!=sha256(audit_protocol) or sha256(ROOT/'scripts/p1/audit_coindefect_materialization_v1_1.py')!=ap['auditor_sha256']:raise ValueError('INDEPENDENT_AUDIT_REQUIRED')
 neardup=json.loads(a.neardup.read_text());near_protocol=ROOT/'research/outputs/coindefect_nearduplicate_screen_v1_1/protocol.json';np_plan=json.loads(near_protocol.read_text())
 if neardup['status']!='NO_FLAGS_NOT_INDEPENDENCE_CERTIFICATION' or neardup['images']!=540 or neardup['flagged_pairs'] or any(neardup['flag_counts'].values()) or neardup['manifest_sha256']!=sha256(base/'manifest.json') or neardup['audit_sha256']!=sha256(a.audit) or neardup['protocol_sha256']!=sha256(near_protocol) or sha256(ROOT/'scripts/p1/screen_coindefect_nearduplicates_v1_1.py')!=np_plan['screen_sha256']:raise ValueError('NEARDUP_SCREEN_REQUIRED')
 if manifest['status']!='MATERIALIZED_NO_EXACT_DUPLICATES' or manifest['byte_duplicates'] or manifest['decoded_rgb_duplicates']:raise ValueError('DUPLICATE_GATE_NOT_PASSED')
 records=manifest['records'];counts={k:sum(r['role']==k for r in records) for k in ('reference_17','reference_29','reference_43','normal_fit','normal_calibration','query_good','query_bad')}
 if counts!=protocol['role_counts'] or len(records)!=540:raise ValueError('ROLE_COUNTS')
 if len({r['archive_path'] for r in records})!=540 or len({r['sha256'] for r in records})!=540 or len({r['decoded_rgb_sha256'] for r in records})!=540:raise ValueError('DUPLICATE_OR_PATH')
 import cv2
 for r in records:
  path=(base/r['materialized_path']).resolve()
  if base/'images' not in path.parents or sha256(path)!=r['sha256']:raise ValueError('MATERIALIZED_FILE_HASH')
  bgr=cv2.imread(str(path));rgb=None if bgr is None else cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
  if rgb is None or str(rgb.dtype)!='uint8' or list(rgb.shape[:2][::-1])!=r['size_wh'] or hashlib.sha256(rgb.tobytes()).hexdigest()!=r['decoded_rgb_sha256']:raise ValueError('OPENCV_PIL_RGB_MISMATCH:'+r['archive_path'])
 verify_transferred_pins()
 if not a.execute_gpu:print('PREFLIGHT_OK',counts);return
 out=a.output.resolve()
 if ROOT/'runs' not in out.parents or out.exists():raise ValueError('NEW_OUTPUT_REQUIRED')
 out.mkdir(parents=True)
 import cv2,faiss,numpy as np,torch
 from trace_core import normalize_features,nearest,official_image_score
 if not torch.cuda.is_available():raise ValueError('CUDA_REQUIRED')
 os.environ['XFORMERS_DISABLED']='1';torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_num_threads(2);faiss.omp_set_num_threads(4)
 start=time.monotonic();model=load_frozen_model('cuda:0',config)
 from src.utils import rotate_image
 count=0;rows=[];parity=[];mask_counts=[]
 def extract(t):
  nonlocal count
  if count>=2208 or time.monotonic()-start>protocol['wall_seconds_cap']:raise ValueError('FROZEN_BUDGET')
  x=model.extract_features(t);count+=1;return x
 def load(r):
  bgr=cv2.imread(str(base/r['materialized_path']))
  if bgr is None:raise ValueError('IMAGE_DECODE')
  return cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
 try:
  cache={}
  refs=[r for r in records if r['role'].startswith('reference_')]
  for r in refs:
   rgb=load(r)
   for angle in range(0,360,45):
    t,_=model.prepare_image(rotate_image(rgb,angle) if angle else rgb);cache[(r['archive_path'],angle)]=extract(t)
  banks={}
  for seed in (17,29,43):
   refs_seed=[r['archive_path'] for r in refs if r['role']==f'reference_{seed}']
   for bank_name,angles in (('identity',(0,)),('rotation',tuple(range(0,360,45)))):
    b=normalize_features(np.concatenate([cache[im,ang] for im in refs_seed for ang in angles]));g=torch.from_numpy(b).to('cuda:0');banks[seed,bank_name]=(b,g,torch.sum(g*g,dim=1))
  queries=[r for r in records if not r['role'].startswith('reference_')]
  for pos,r in enumerate(queries):
   tensor,grid=model.prepare_image(load(r));feats=[];shapes=[]
   for k in range(4):
    t=torch.rot90(tensor,k,dims=(1,2)).contiguous();shapes.append((int(t.shape[1]//14),int(t.shape[2]//14)));feats.append(extract(t))
   np.random.seed(config['pca_random_state']);keep=model.compute_background_mask(feats[0],grid,threshold=10,masking_type=True).reshape(grid).astype(bool)
   if not keep.any():raise ValueError('EMPTY_QUERY_MASK')
   mask_counts.append({'image':r['archive_path'],'kept_tokens':int(keep.sum()),'total_tokens':int(keep.size)})
   qs=[normalize_features(f) for f in feats];qt=[torch.from_numpy(q).to('cuda:0') for q in qs];qn=[torch.sum(q*q,dim=1,keepdim=True) for q in qt]
   for seed in (17,29,43):
    values={}
    for bank_name,ks in (('identity',(0,)),('rotation',(0,1,2,3))):
     cpu,gpu,bnorm=banks[seed,bank_name];view_scores=[]
     for k in ks:
      dist,idx=nearest_gpu(gpu,bnorm,qt[k],qn[k],torch)
      if pos==0:
       refd,refidx=nearest(cpu,qs[k]);err=float(np.max(np.abs(refd-dist)));parity.append({'seed':seed,'bank':bank_name,'rotation':k,'max_abs':err,'index_disagreements':int(np.sum(refidx!=idx))})
       if err>2e-5:raise ValueError('FAISS_PARITY')
      restored=np.rot90(dist.reshape(shapes[k]),-k)
      if restored.shape!=tuple(grid):raise ValueError('GRID_GEOMETRY')
      view_scores.append(official_image_score(restored.ravel(),keep))
     values[bank_name]=view_scores
    arms={'identity_single':values['identity'][0],'rotation_single':values['rotation'][0],'rotation_two':(values['rotation'][0]+values['rotation'][2])/2,'rotation_four':sum(values['rotation'])/4}
    for arm,value in arms.items():
     if not np.isfinite(value):raise ValueError('NONFINITE_SCORE')
     rows.append({'image':r['archive_path'],'role':r['role'],'defect_type':r['defect_type'],'seed':seed,'arm':arm,'score':float(value)})
   if (pos+1)%64==0:print('scored',pos+1,'of',len(queries),'forwards',count,flush=True)
  if count!=2208 or len(rows)!=6336 or len(parity)!=15:raise ValueError('RESULT_CARDINALITY')
  save_json(out/'raw.json',{'status':'BASELINE_SCORES_ONLY','rows':rows,'parity':parity,'mask_counts':mask_counts,'forward_images':count,'elapsed_seconds':time.monotonic()-start,'gpu':torch.cuda.get_device_name(0),'manifest_sha256':sha256(base/'manifest.json'),'materialization_audit_sha256':sha256(a.audit),'near_duplicate_screen_sha256':sha256(a.neardup),'protocol_sha256':sha256(P),'limitations':'Exposed development-only images, 3 seeds reuse queries, no pixel labels or independent confirmation; shared GPU timing is not an exclusive efficiency benchmark.'})
 except Exception as e:
  save_json(out/'failure.json',{'status':'FAILED_PRESERVED','error':f'{type(e).__name__}: {e}','forward_images':count,'elapsed_seconds':time.monotonic()-start});raise
if __name__=='__main__':main()
