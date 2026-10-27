"""GPU screen of anchor-specific paired-gamma residual projection."""
import argparse,hashlib,json,os,time
from pathlib import Path
from common import ROOT,OUT,CONFIG,save_json,sha256,verify_selection
from run_rotref_minimal import load_frozen_model,nearest_gpu,verify_transferred_pins
P=ROOT/'research/outputs/anchor_gamma_direction_v1/protocol_v1_2.json'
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
 from anchor_gamma_direction_v1 import directions,maps,scatter_pc1
 if not torch.cuda.is_available():raise ValueError('CUDA_REQUIRED')
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_num_threads(2);faiss.omp_set_num_threads(4);start=time.monotonic();count=0;rows=[];parity=[];direction_stats=[];model=load_frozen_model('cuda:0',config)
 mean=torch.tensor([.485,.456,.406])[:,None,None];std=torch.tensor([.229,.224,.225])[:,None,None]
 save_json(out/'run_config.json',{'protocol_sha256':sha256(P),'selection_sha256':sha256(OUT/'selection_manifest.json'),'config':config,'gpu':torch.cuda.get_device_name(0)})
 def read(path):
  x=cv2.imread(str(ROOT/'data/visa_p1/raw'/path))
  if x is None:raise ValueError('IMAGE_READ:'+path)
  return cv2.cvtColor(x,cv2.COLOR_BGR2RGB)
 def encode(t):
  nonlocal count
  if count>=p['max_forwards'] or time.monotonic()-start>p['wall_seconds_cap']:raise RuntimeError('BUDGET')
  f=model.extract_features(t);count+=1
  if torch.cuda.max_memory_allocated()>p['gpu_allocated_bytes_cap']:raise RuntimeError('MEMORY_CAP')
  return f
 try:
  for cl in config['classes']:
   s=selection['classes'][cl];refs=sorted({x for d in s['references'].values() for x in d['4']});cache={}
   for path in refs:
    t,grid=model.prepare_image(read(path));raw=(t.cpu()*std+mean).clamp(0,1);f0=normalize_features(encode(t));lo=normalize_features(encode((raw.pow(.9)-mean)/std));hi=normalize_features(encode((raw.pow(1.1)-mean)/std));u,n=directions(lo,hi);h,w=grid
    if len(u)!=h*w:raise ValueError('REF_GRID')
    wrong=np.roll(u.reshape(h,w,-1),(h//2,w//2),axis=(0,1)).reshape(-1,u.shape[1]);cache[path]=(f0,u,wrong,n)
   banks={}
   for seed in config['reference_seeds']:
    paths=s['references'][str(seed)]['4'];ref=np.ascontiguousarray(np.concatenate([cache[x][0] for x in paths]),dtype=np.float32);u=np.ascontiguousarray(np.concatenate([cache[x][1] for x in paths]));wrong=np.ascontiguousarray(np.concatenate([cache[x][2] for x in paths]));cov=(u.astype(np.float64).T@u.astype(np.float64));ev,V=np.linalg.eigh(cov);global_u=V[:,-1].astype(np.float32);gpu=torch.from_numpy(ref).to('cuda:0');banks[seed]=(ref,u,wrong,global_u,gpu,torch.sum(gpu*gpu,dim=1));direction_stats.append({'class':cl,'seed':seed,'reference_paths':paths,'zero_direction_count':int(sum((cache[x][3]<=1e-8).sum() for x in paths)),'total_tokens':len(ref),'top_eigenvalue':float(ev[-1]),'eigenvalue_sum':float(ev.sum()),'global_direction':global_u.tolist()})
   paths=s['queries']['normal']+s['queries']['anomaly']+s['calibration']
   for i,path in enumerate(paths):
    rgb=read(path);t,grid=model.prepare_image(rgb);f=encode(t);np.random.seed(config['pca_random_state']);keep=np.asarray(model.compute_background_mask(f,grid,threshold=10,masking_type=True),dtype=bool).ravel();q=normalize_features(f);qt=torch.from_numpy(q).to('cuda:0');qn=torch.sum(qt*qt,dim=1,keepdim=True);role='calibration' if path in s['calibration'] else 'development_query';token=hashlib.sha256(path.encode()).hexdigest()[:16]
    if not keep.any():raise ValueError('EMPTY_MASK')
    for seed,(ref,u,wrong,gu,gpu,bn) in banks.items():
     dist=torch.clamp_min(qn+bn.unsqueeze(0)-2*torch.mm(qt,gpu.T),0.);top,inds=torch.topk(dist,k=8,dim=1,largest=False,sorted=True);d=(top[:,0]*.5).cpu().numpy();idx=inds[:,0].cpu().numpy();near=gpu[inds];pc,eig=scatter_pc1(near,torch);scatter=pc.cpu().numpy();gap=float((eig[:,-1]-eig[:,-2]).min().cpu());ties=int((top[:,1]-top[:,0]<1e-7).sum().cpu());del dist,near,pc,eig,top,inds
     if i==0:
      fd,fi=nearest(ref,q);err=float(np.max(np.abs(fd-d)));parity.append({'class':cl,'seed':seed,'max_abs':err,'index_disagreements':int(np.sum(fi!=idx)),'top1_ties_within_1e-7':ties,'scatter_min_eigengap':gap})
      if err>2e-5:raise ValueError('FAISS_PARITY')
     raw_maps=maps(q,ref[idx],d,u[idx],wrong[idx],gu,scatter);masked={}
     for arm,v in raw_maps.items():
      if not np.isfinite(v).all():raise ValueError('NONFINITE')
      rows.append({'class_name':cl,'seed':seed,'image':path,'role':role,'arm':arm,'k':4,'score':official_image_score(v,keep)});masked[arm]=np.where(keep,v,0.)
     if role=='development_query' and path in s['queries']['anomaly']:
      dest=out/cl/f'seed{seed}'/'k4';dest.mkdir(parents=True,exist_ok=True);res=q-ref[idx];np.savez_compressed(dest/f'{token}.npz',**masked,forward_raw=d,local_projection=np.sum(res*u[idx],axis=1),shifted_projection=np.sum(res*wrong[idx],axis=1),global_projection=np.sum(res*gu,axis=1),scatter_projection=np.sum(res*scatter,axis=1),keep_mask=keep)
    if role=='development_query' and path in s['queries']['anomaly']:
     resized=model.transform.transforms[0](Image.fromarray(rgb));save_json(out/f'geometry_{token}.json',geometry((rgb.shape[1],rgb.shape[0]),(resized.height,resized.width),grid,0))
   print('PROGRESS',cl,'forwards',count,'seconds',round(time.monotonic()-start,1),flush=True)
  old=json.loads((ROOT/p['prior_scores_path']).read_text())
  for r in old:
   name={'global_1nn':'full8_1nn','score_mean':'tta_four'}.get(r['arm'])
   if name:rows.append({**r,'arm':name})
  if len(rows)!=4704 or len(parity)!=12:raise ValueError('SCORE_OR_PARITY_COUNT')
  save_json(out/'scores.json',rows);save_json(out/'parity.json',{'distance_checks':parity});save_json(out/'direction_stats.json',direction_stats);save_json(out/'scoring_seal.json',{'protocol_sha256':sha256(P),'scores_sha256':sha256(out/'scores.json'),'direction_stats_sha256':sha256(out/'direction_stats.json'),'forwards':count,'gt_masks_decoded_before_seal':False})
  for r in selection['samples']:
   if r['role']!='development_query' or r['label']!='anomaly':continue
   token=hashlib.sha256(r['image'].encode()).hexdigest()[:16];geo=json.loads((out/f'geometry_{token}.json').read_text());mask=cv2.imread(str(ROOT/'data/visa_p1/raw'/r['mask']),cv2.IMREAD_GRAYSCALE)
   if mask is None:raise ValueError('GT_READ')
   np.savez_compressed(out/f'gt_{token}.npz',occupancy=query_mask_occupancy(mask,geo['resized_hw'],geo['grid_hw']))
  save_json(out/'completion.json',{'status':'SCORES_AND_GT_INPUTS_COMPLETE','forwards':count,'training_updates':0,'scores':len(rows),'distance_checks':len(parity),'elapsed_seconds':time.monotonic()-start})
 except Exception as e:
  save_json(out/'failure.json',{'status':'FAILED','error':str(e),'forwards':count,'elapsed_seconds':time.monotonic()-start});raise
if __name__=='__main__':main()
