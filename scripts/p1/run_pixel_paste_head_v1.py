"""Frozen DINO token discriminator trained on same-image pixel paste supervision."""
import argparse,hashlib,json,os,time
from pathlib import Path
from common import ROOT,OUT,CONFIG,save_json,sha256,verify_selection
from run_rotref_minimal import load_frozen_model,verify_transferred_pins
P=ROOT/'research/outputs/pixel_paste_head_v1/protocol.json';HEADS=('linear','shuffled_mlp','paste_mlp')
def main():
 ap=argparse.ArgumentParser();mode=ap.add_mutually_exclusive_group(required=True);mode.add_argument('--preflight',action='store_true');mode.add_argument('--execute-gpu',action='store_true');ap.add_argument('--output',type=Path);a=ap.parse_args();p=json.loads(P.read_text())
 if os.environ.get('CUBLAS_WORKSPACE_CONFIG')!=':4096:8':raise ValueError('CUBLAS_ENV')
 if sha256(__file__)!=p['runner_sha256']:raise ValueError('RUNNER_PIN')
 for f,h in p['input_sha256'].items():
  if sha256(ROOT/f)!=h:raise ValueError('INPUT_PIN:'+f)
 verify_transferred_pins();selection=verify_selection();fit=json.loads((ROOT/p['normal_fit_manifest']).read_text());config=json.loads(CONFIG.read_text())
 from PIL import Image
 import numpy as np
 for cl,items in fit['classes'].items():
  if len(items)!=32:raise ValueError('FIT_COUNT')
  spec=selection['classes'][cl];used=set(spec['calibration']+spec['queries']['normal']+spec['queries']['anomaly']);used.update(x for q in spec['references'].values() for x in q['4']);fitpaths=[x['image'] for x in items]
  if len(set(fitpaths))!=32 or used.intersection(fitpaths):raise ValueError('FIT_SPLIT_OVERLAP')
  for item in items:
   path=ROOT/'data/visa_p1/raw'/item['image']
   if sha256(path)!=item['sha256']:raise ValueError('FIT_PIN')
   with Image.open(path) as im:arr=np.asarray(im.convert('RGB'))
   if hashlib.sha256('x'.join(map(str,arr.shape)).encode()+b'|'+arr.tobytes()).hexdigest()!=item['decoded_sha256']:raise ValueError('FIT_DECODE')
 if a.preflight:print(json.dumps({'status':'PASS','fit_images':128,'selection_images':len(selection['samples']),'protocol_sha256':sha256(P)}));return
 if not a.output or ROOT/'runs' not in a.output.resolve().parents or a.output.exists():raise ValueError('NEW_OUTPUT_REQUIRED')
 out=a.output.resolve();out.mkdir(parents=True);os.environ['XFORMERS_DISABLED']='1'
 import cv2,torch,torch.nn as nn
 from trace_core import normalize_features,official_image_score
 from pixel_paste_features_v1 import paste
 if not torch.cuda.is_available():raise ValueError('CUDA_REQUIRED')
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
 start=time.monotonic();count=0;updates=0;rows=[];train=[];maps=[];interventions=[];model=load_frozen_model('cuda:0',config)
 save_json(out/'run_config.json',{'protocol_sha256':sha256(P),'gpu':torch.cuda.get_device_name(0),'config':config})
 def extract(rgb):
  nonlocal count
  if count>=p['max_forwards'] or time.monotonic()-start>p['wall_seconds_cap']:raise RuntimeError('BUDGET')
  tensor,grid=model.prepare_image(rgb);f=model.extract_features(tensor);count+=1
  if torch.cuda.max_memory_allocated()>p['gpu_allocated_bytes_cap']:raise RuntimeError('GPU_MEMORY_CAP')
  return f,grid
 class Head(nn.Module):
  def __init__(self,kind,d):
   super().__init__();self.net=nn.Linear(d,1) if kind=='linear' else nn.Sequential(nn.Linear(d,128),nn.ReLU(),nn.Linear(128,1))
  def forward(self,x):return self.net(x).squeeze(-1)
 try:
  for cl in config['classes']:
   spec=selection['classes'][cl];fitids=[x['image'] for x in fit['classes'][cl]];queries=spec['queries']['normal']+spec['queries']['anomaly'];normal_pool=[];clean_pairs=[];paste_pairs=[];pair_image=[];features={}
   for j,path in enumerate(fitids):
    bgr=cv2.imread(str(ROOT/'data/visa_p1/raw'/path));rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);resized=np.asarray(model.transform.transforms[0](Image.fromarray(rgb)));f,grid=extract(resized);np.random.seed(config['pca_random_state']);keep=np.asarray(model.compute_background_mask(f,grid,threshold=10,masking_type=True),dtype=bool);clean=normalize_features(f);normal_pool.append(clean[keep.ravel()]);altered,idx,meta=paste(resized,keep.reshape(grid),path);f2,g2=extract(altered)
    if tuple(grid)!=tuple(g2):raise ValueError('PAIRED_GRID')
    modified=normalize_features(f2);clean_pairs.append(clean[idx]);paste_pairs.append(modified[idx]);pair_image.extend([j]*len(idx));interventions.append({'class':cl,'image':path,'grid_hw':list(grid),**meta})
   pool=np.concatenate(normal_pool);mu=pool.mean(axis=0,dtype=np.float64).astype(np.float32);std=pool.std(axis=0,dtype=np.float64).astype(np.float32)
   if not np.isfinite(std).all() or np.any(std<=1e-4):raise ValueError('DEGENERATE_FIT')
   clean=np.concatenate(clean_pairs);changed=np.concatenate(paste_pairs);pair_image=np.asarray(pair_image);save_json(out/'fit_stats'/f'{cl}.json',{'tokens':len(pool),'paired_tokens':len(clean),'mean':mu.tolist(),'std':std.tolist()})
   for path in spec['calibration']+queries:
    bgr=cv2.imread(str(ROOT/'data/visa_p1/raw'/path));rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);f,grid=extract(rgb);np.random.seed(config['pca_random_state']);keep=np.asarray(model.compute_background_mask(f,grid,threshold=10,masking_type=True),dtype=bool);values=normalize_features(f)
    if not keep.any():raise ValueError('EMPTY_KEEP')
    features[path]=(values,keep,grid,'calibration' if path in spec['calibration'] else 'development_query')
   for seed in config['reference_seeds']:
    for arm in HEADS:
     torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);head=Head(arm,clean.shape[1]).to('cuda:0');opt=torch.optim.Adam(head.parameters(),lr=p['learning_rate']);gen=torch.Generator(device='cuda:0');gen.manual_seed(seed+20000);ct=torch.from_numpy((clean-mu)/std).to('cuda:0');pt=torch.from_numpy((changed-mu)/std).to('cuda:0');switch=torch.from_numpy((pair_image%2).astype(np.float32)).to('cuda:0');losses=[]
     for step in range(p['steps_per_head']):
      if time.monotonic()-start>p['wall_seconds_cap']:raise RuntimeError('WALL_CAP')
      ids=torch.randint(len(ct),(p['batch_size'],),device='cuda:0',generator=gen);z=torch.cat((head(ct[ids]),head(pt[ids])));target=torch.cat((switch[ids],1-switch[ids])) if arm=='shuffled_mlp' else torch.cat((torch.zeros(len(ids),device='cuda:0'),torch.ones(len(ids),device='cuda:0')));loss=nn.functional.binary_cross_entropy_with_logits(z,target)
      if not torch.isfinite(loss):raise ValueError('NONFINITE_LOSS')
      opt.zero_grad(set_to_none=True);loss.backward();opt.step();updates+=1
      if step in (0,p['steps_per_head']-1):losses.append(float(loss.detach().cpu()))
     head.eval();mp=out/'models'/cl/f'seed{seed}'/f'{arm}.pt';mp.parent.mkdir(parents=True,exist_ok=True);torch.save({k:v.detach().cpu() for k,v in head.state_dict().items()},mp);train.append({'class':cl,'seed':seed,'arm':arm,'model_path':str(mp.relative_to(out)),'model_sha256':sha256(mp),'losses':losses,'paired_tokens':len(clean),'updates':p['steps_per_head']})
     for path,(value,keep,grid,role) in features.items():
      with torch.inference_mode():v=torch.sigmoid(head(torch.from_numpy((value-mu)/std).to('cuda:0'))).cpu().numpy()
      if not np.isfinite(v).all():raise ValueError('NONFINITE_SCORE')
      rows.append({'class_name':cl,'seed':seed,'image':path,'role':role,'arm':arm,'k':4,'score':official_image_score(v,keep)})
      if role=='development_query':
       token=hashlib.sha256(path.encode()).hexdigest()[:16];folder=out/cl/f'seed{seed}'/arm;folder.mkdir(parents=True,exist_ok=True);dest=folder/f'{token}.npz';np.savez_compressed(dest,score=np.where(keep.ravel(),v,0),keep_mask=keep,grid_hw=np.asarray(grid));maps.append({'class':cl,'seed':seed,'arm':arm,'image':path,'path':str(dest.relative_to(out)),'sha256':sha256(dest)})
   print('PROGRESS',cl,'forwards',count,'updates',updates,'seconds',round(time.monotonic()-start,1),flush=True)
  for name,path,arm in [('baseline',p['baseline_scores_path'],'global_1nn'),('rotation_control',p['rotation_control_scores_path'],'score_mean')]:
   old=json.loads((ROOT/path).read_text());selected=[r for r in old if r['arm']==arm and r['k']==4]
   if len(selected)!=672:raise ValueError('OLD_COUNT')
   rows.extend({'class_name':r['class_name'],'seed':r['seed'],'image':r['image'],'role':r['role'],'arm':name,'k':4,'score':r['score']} for r in selected)
  save_json(out/'scores.json',rows);save_json(out/'training.json',train);save_json(out/'interventions.json',interventions);save_json(out/'map_manifest.json',maps)
  save_json(out/'fit_stats_manifest.json',[{'class':cl,'sha256':sha256(out/'fit_stats'/f'{cl}.json')} for cl in config['classes']]);seal={f'{x}_sha256':sha256(out/f'{x}.json') for x in ('scores','training','interventions','map_manifest','fit_stats_manifest')};save_json(out/'scoring_seal.json',{'protocol_sha256':sha256(P),**seal,'forwards':count,'updates':updates,'gt_decoded_before_seal':False});save_json(out/'completion.json',{'status':'SCORES_SEALED','forward_images':count,'training_updates':updates,'score_rows':len(rows),'training_groups':len(train),'map_files':len(maps),'elapsed_seconds':time.monotonic()-start})
 except Exception as e:
  save_json(out/'failure.json',{'error':str(e),'forwards':count,'updates':updates,'elapsed_seconds':time.monotonic()-start});raise
if __name__=='__main__':main()
