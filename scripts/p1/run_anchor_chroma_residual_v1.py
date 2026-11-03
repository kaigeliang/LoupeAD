"""Matched-reference per-source chroma residual development screen."""
import argparse,hashlib,json,os,time
from pathlib import Path
from common import ROOT,OUT,CONFIG,save_json,sha256,verify_selection
from run_rotref_minimal import load_frozen_model,nearest_gpu,verify_transferred_pins
P=ROOT/'research/outputs/anchor_chroma_residual_v1/protocol.json'
def main():
 ap=argparse.ArgumentParser();mode=ap.add_mutually_exclusive_group(required=True);mode.add_argument('--preflight',action='store_true');mode.add_argument('--execute-gpu',action='store_true');ap.add_argument('--output',type=Path);a=ap.parse_args();p=json.loads(P.read_text())
 if sha256(__file__)!=p['runner_sha256']:raise ValueError('RUNNER_PIN')
 for f,h in p['input_sha256'].items():
  if sha256(ROOT/f)!=h:raise ValueError('INPUT_PIN:'+f)
 verify_transferred_pins();selection=verify_selection();config=json.loads(CONFIG.read_text())
 if a.preflight:print(json.dumps({'status':'PASS','samples':len(selection['samples']),'protocol_sha256':sha256(P)}));return
 if not a.output or ROOT/'runs' not in a.output.resolve().parents or a.output.exists():raise ValueError('NEW_OUTPUT_REQUIRED')
 out=a.output.resolve();out.mkdir(parents=True);os.environ['XFORMERS_DISABLED']='1'
 import cv2,faiss,numpy as np,torch
 from PIL import Image
 from trace_core import normalize_features,nearest,official_image_score,geometry,query_mask_occupancy
 from anchor_chroma_residual_v1 import lab_grid,chroma_maps
 if not torch.cuda.is_available():raise ValueError('CUDA_REQUIRED')
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_num_threads(2);faiss.omp_set_num_threads(4);start=time.monotonic();count=0;rows=[];parity=[];fits=[];model=load_frozen_model('cuda:0',config)
 save_json(out/'run_config.json',{'protocol_sha256':sha256(P),'selection_sha256':sha256(OUT/'selection_manifest.json'),'config':config,'gpu':torch.cuda.get_device_name(0)})
 def read(path):
  x=cv2.imread(str(ROOT/'data/visa_p1/raw'/path))
  if x is None:raise ValueError('IMAGE_READ:'+path)
  return cv2.cvtColor(x,cv2.COLOR_BGR2RGB)
 def extract(rgb):
  nonlocal count
  if count>=p['max_forwards'] or time.monotonic()-start>p['wall_seconds_cap']:raise RuntimeError('BUDGET')
  t,grid=model.prepare_image(rgb);f=model.extract_features(t);count+=1
  if torch.cuda.max_memory_allocated()>p['gpu_allocated_bytes_cap']:raise RuntimeError('MEMORY_CAP')
  resized=model.transform.transforms[0](Image.fromarray(rgb));color=lab_grid(resized,grid,cv2);return f,grid,color,(resized.height,resized.width)
 try:
  for cl in config['classes']:
   s=selection['classes'][cl];refs=sorted({x for d in s['references'].values() for x in d['4']});cache={}
   for path in refs:
    f,grid,color,_=extract(read(path));cache[path]=(normalize_features(f),color)
   banks={}
   for seed in config['reference_seeds']:
    paths=s['references'][str(seed)]['4'];feat=[cache[x][0] for x in paths];colors=np.concatenate([cache[x][1] for x in paths]);offsets=np.cumsum([0]+[len(x) for x in feat[:-1]]);ref=np.ascontiguousarray(np.concatenate(feat));gpu=torch.from_numpy(ref).to('cuda:0');banks[seed]=(ref,gpu,torch.sum(gpu*gpu,dim=1),offsets,colors)
   paths=s['queries']['normal']+s['queries']['anomaly']+s['calibration']
   for i,path in enumerate(paths):
    rgb=read(path);f,grid,color,resized=extract(rgb);np.random.seed(config['pca_random_state']);keep=np.asarray(model.compute_background_mask(f,grid,threshold=10,masking_type=True),dtype=bool).ravel();q=normalize_features(f);qt=torch.from_numpy(q).to('cuda:0');qn=torch.sum(qt*qt,dim=1,keepdim=True);role='calibration' if path in s['calibration'] else 'development_query';token=hashlib.sha256(path.encode()).hexdigest()[:16]
    for seed,(ref,gpu,bn,offsets,colors) in banks.items():
     d,idx=nearest_gpu(gpu,bn,qt,qn,torch);src=np.searchsorted(offsets,idx,side='right')-1;delta=color-colors[idx];m,fit=chroma_maps(d,delta,src,keep,grid);fits.append({'class':cl,'seed':seed,'image':path,'role':role,**fit})
     if i==0:
      fd,fi=nearest(ref,q);err=float(np.max(np.abs(fd-d)));parity.append({'class':cl,'seed':seed,'max_abs':err,'index_disagreements':int(np.sum(fi!=idx))})
      if err>2e-5:raise ValueError('FAISS_PARITY')
     masked={}
     for arm,v in m.items():
      if not np.isfinite(v).all():raise ValueError('NONFINITE')
      rows.append({'class_name':cl,'seed':seed,'image':path,'role':role,'arm':arm,'k':4,'score':official_image_score(v,keep)});masked[arm]=np.where(keep,v,0.)
     if role=='development_query' and path in s['queries']['anomaly']:
      dest=out/cl/f'seed{seed}'/'k4';dest.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest/f'{token}.npz',**masked,forward_raw=d,delta=delta,source=src,keep_mask=keep)
    if role=='development_query' and path in s['queries']['anomaly']:save_json(out/f'geometry_{token}.json',geometry((rgb.shape[1],rgb.shape[0]),resized,grid,0))
   print('PROGRESS',cl,'forwards',count,'seconds',round(time.monotonic()-start,1),flush=True)
  old=json.loads((ROOT/p['prior_scores_path']).read_text())
  for r in old:
   name={'global_1nn':'full8_1nn','score_mean':'tta_four'}.get(r['arm'])
   if name:rows.append({**r,'arm':name})
  if len(rows)!=6048 or len(fits)!=672 or len(parity)!=12:raise ValueError('SCORE_COUNT')
  save_json(out/'scores.json',rows);save_json(out/'centering.json',fits);save_json(out/'parity.json',{'distance_checks':parity});save_json(out/'scoring_seal.json',{'protocol_sha256':sha256(P),'scores_sha256':sha256(out/'scores.json'),'centering_sha256':sha256(out/'centering.json'),'forwards':count,'gt_masks_decoded_before_seal':False})
  for r in selection['samples']:
   if r['role']!='development_query' or r['label']!='anomaly':continue
   token=hashlib.sha256(r['image'].encode()).hexdigest()[:16];geo=json.loads((out/f'geometry_{token}.json').read_text());mask=cv2.imread(str(ROOT/'data/visa_p1/raw'/r['mask']),cv2.IMREAD_GRAYSCALE)
   if mask is None:raise ValueError('GT_READ')
   np.savez_compressed(out/f'gt_{token}.npz',occupancy=query_mask_occupancy(mask,geo['resized_hw'],geo['grid_hw']))
  save_json(out/'completion.json',{'status':'SCORES_AND_GT_INPUTS_COMPLETE','forwards':count,'training_updates':0,'scores':len(rows),'distance_checks':len(parity),'elapsed_seconds':time.monotonic()-start})
 except Exception as e:
  save_json(out/'failure.json',{'status':'FAILED','error':str(e),'forwards':count,'elapsed_seconds':time.monotonic()-start});raise
if __name__=='__main__':main()
