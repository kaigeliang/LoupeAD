"""Four predeclared image-score arms sharing 12 rotation/gamma query views."""
import argparse,hashlib,json,os,time
from pathlib import Path
from common import ROOT,OUT,CONFIG,save_json,sha256,verify_selection
from run_rotref_minimal import load_frozen_model,nearest_gpu,verify_transferred_pins
P=ROOT/'research/outputs/rotation_gamma_tta_v1/protocol.json'
GAMMAS=(.9,1.,1.1);ROTATIONS=(0,1,2,3);ANGLES=tuple(range(0,360,45));ARMS=('original','rotation','brightness','combined')

def main():
 parser=argparse.ArgumentParser();m=parser.add_mutually_exclusive_group(required=True);m.add_argument('--preflight',action='store_true');m.add_argument('--execute-gpu',action='store_true');parser.add_argument('--output',type=Path);args=parser.parse_args();protocol=json.loads(P.read_text())
 if protocol['status']!='FROZEN_READY_TO_RUN' or sha256(__file__)!=protocol['runner_sha256']:raise ValueError('RUNNER_OR_PROTOCOL')
 for path,expected in protocol['input_sha256'].items():
  if sha256(ROOT/path)!=expected:raise ValueError('INPUT_HASH:'+path)
 probe=json.loads((ROOT/'research/outputs/rotation_gamma_probe_v1/attempt01/result.json').read_text())
 if probe['status']!='GAMMA_PROBE_QUALIFIED' or probe['gammas']!=[.9,1.,1.1]:raise ValueError('NORMAL_PROBE_NOT_QUALIFIED')
 verify_transferred_pins();selection=verify_selection();config=json.loads(CONFIG.read_text())
 if args.preflight:print(json.dumps({'status':'PASS','protocol_sha256':sha256(P),'samples':len(selection['samples']),'forwards':0}));return
 if not args.output or ROOT/'runs' not in args.output.resolve().parents or args.output.exists():raise ValueError('NEW_OUTPUT_REQUIRED')
 out=args.output.resolve();out.mkdir(parents=True);os.environ['XFORMERS_DISABLED']='1'
 import cv2,faiss,numpy as np,torch
 from trace_core import normalize_features,nearest,official_image_score
 if not torch.cuda.is_available():raise ValueError('CUDA_REQUIRED')
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_num_threads(2);faiss.omp_set_num_threads(4)
 start=time.monotonic();count=0;view_rows=[];scores=[];parity=[];geometry=[];model=load_frozen_model('cuda:0',config)
 from src.utils import rotate_image
 mean=torch.tensor([.485,.456,.406])[:,None,None];std=torch.tensor([.229,.224,.225])[:,None,None]
 save_json(out/'run_config.json',{'protocol_sha256':sha256(P),'selection_sha256':sha256(OUT/'selection_manifest.json'),'config':config,'gpu_name':torch.cuda.get_device_name(0),'training_updates':0})
 def feat(t):
  nonlocal count
  if count>=protocol['max_forwards'] or time.monotonic()-start>protocol['wall_seconds_cap']:raise RuntimeError('FROZEN_BUDGET')
  x=model.extract_features(t);count+=1;return x
 def read(path):
  bgr=cv2.imread(str(ROOT/'data/visa_p1/raw'/path))
  if bgr is None:raise ValueError('IMAGE_READ_FAIL:'+path)
  return cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
 try:
  for cls in config['classes']:
   spec=selection['classes'][cls];refs=sorted({r for d in spec['references'].values() for r in d['4']});cache={}
   for ref in refs:
    rgb=read(ref)
    for angle in ANGLES:
     t,_=model.prepare_image(rotate_image(rgb,angle) if angle else rgb);cache[ref,angle]=feat(t)
   banks={}
   for seed in config['reference_seeds']:
    refset=spec['references'][str(seed)]['4'];cpu=normalize_features(np.concatenate([cache[ref,angle] for ref in refset for angle in ANGLES]));gpu=torch.from_numpy(cpu).to('cuda:0');banks[seed]=(cpu,gpu,torch.sum(gpu*gpu,dim=1))
   images=spec['queries']['normal']+spec['queries']['anomaly']+spec['calibration']
   for pos,path in enumerate(images):
    tensor,grid=model.prepare_image(read(path));raw=(tensor.cpu()*std+mean).clamp(0,1);extracted={};shape={}
    for k in ROTATIONS:
     for gamma in GAMMAS:
      base=tensor if gamma==1. else (raw.pow(gamma)-mean)/std
      t=torch.rot90(base,k,dims=(1,2)).contiguous();shape[k,gamma]=(int(t.shape[1]//14),int(t.shape[2]//14));extracted[k,gamma]=feat(t)
    np.random.seed(config['pca_random_state']);keep=model.compute_background_mask(extracted[0,1.],grid,threshold=10,masking_type=True)
    if not np.asarray(keep).any():raise ValueError('EMPTY_FOREGROUND_MASK')
    normal={v:normalize_features(f) for v,f in extracted.items()};q={v:torch.from_numpy(x).to('cuda:0') for v,x in normal.items()};qn={v:torch.sum(x*x,dim=1,keepdim=True) for v,x in q.items()};role='calibration' if path in spec['calibration'] else 'development_query'
    for seed,(cpu,gpu,bnorm) in banks.items():
     values={}
     for k in ROTATIONS:
      for gamma in GAMMAS:
       key=(k,gamma);d,idx=nearest_gpu(gpu,bnorm,q[key],qn[key],torch)
       if pos==0:
        rd,ri=nearest(cpu,normal[key]);err=float(np.max(np.abs(rd-d)));parity.append({'class':cls,'seed':seed,'rotation_k':k,'gamma':gamma,'max_abs':err,'index_disagreements':int(np.sum(ri!=idx))})
        if err>protocol['distance_parity_abs_tolerance']:raise ValueError('FAISS_PARITY')
       restored=np.rot90(d.reshape(shape[key]),-k)
       if restored.shape!=tuple(grid):raise ValueError('INVERSE_GRID_SHAPE')
       score=official_image_score(restored.ravel(),keep)
       if not np.isfinite(score):raise ValueError('NONFINITE_SCORE')
       values[key]=float(score);view_rows.append({'image':path,'class_name':cls,'seed':seed,'role':role,'rotation_k':k,'gamma':gamma,'score':float(score)})
     arm_scores={'original':values[0,1.],'rotation':sum(values[k,1.] for k in ROTATIONS)/4,'brightness':sum(values[0,g] for g in GAMMAS)/3,'combined':sum(values[k,g] for k in ROTATIONS for g in GAMMAS)/12}
     scores.extend({'image':path,'class_name':cls,'seed':seed,'k':4,'role':role,'arm':arm,'score':float(value)} for arm,value in arm_scores.items())
    if torch.cuda.max_memory_allocated()>protocol['gpu_allocated_bytes_cap']:raise RuntimeError('GPU_MEMORY_CAP')
    if pos==0:geometry.append({'class':cls,'original_grid':list(grid),'view_grids':{f'{k}:{g}':list(v) for (k,g),v in shape.items()}})
    if (pos+1)%8==0:print(f'PROGRESS class={cls} images={pos+1}/56 forwards={count} seconds={time.monotonic()-start:.1f}',flush=True)
  if count!=3064 or len(scores)!=2688 or len(view_rows)!=8064 or len(parity)!=144:raise ValueError('CARDINALITY')
  save_json(out/'scores.json',scores);save_json(out/'view_scores.json',view_rows);save_json(out/'parity.json',{'distance_checks':parity});save_json(out/'geometry.json',geometry);save_json(out/'scoring_seal.json',{'scores_sha256':sha256(out/'scores.json'),'view_scores_sha256':sha256(out/'view_scores.json'),'forwards':count,'development_gt_mask_files_hashed_during_preflight':True,'development_gt_masks_decoded_or_used_in_scoring':False});save_json(out/'completion.json',{'status':'SEALED_IMAGE_SCORES_COMPLETE','forward_images':count,'score_rows':len(scores),'view_rows':len(view_rows),'distance_checks':len(parity),'elapsed_seconds':time.monotonic()-start,'max_gpu_allocated_bytes':int(torch.cuda.max_memory_allocated()),'training_updates':0})
 except Exception as e:save_json(out/'failure.json',{'status':'FAILED_PRESERVED','error':f'{type(e).__name__}: {e}','forward_images':count,'elapsed_seconds':time.monotonic()-start});raise
if __name__=='__main__':main()
