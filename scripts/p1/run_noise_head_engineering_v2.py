"""Fixed synthetic-feature-noise heads on frozen DINO features; no real anomaly training."""
import argparse,hashlib,json,os,time
from pathlib import Path
from common import ROOT,OUT,CONFIG,save_json,sha256,verify_selection
from run_rotref_minimal import load_frozen_model,verify_transferred_pins

HEADS=('linear','random_hidden','mlp','adaptor_mlp')
PLAN=ROOT/'research/outputs/noise_head_engineering_v2/protocol.json'


def main():
 p=argparse.ArgumentParser();mode=p.add_mutually_exclusive_group(required=True);mode.add_argument('--preflight',action='store_true');mode.add_argument('--execute-gpu',action='store_true');p.add_argument('--output',type=Path);args=p.parse_args()
 plan=json.loads(PLAN.read_text())
 if os.environ.get('CUBLAS_WORKSPACE_CONFIG')!=':4096:8':raise ValueError('CUBLAS_WORKSPACE_CONFIG_REQUIRED_BEFORE_TORCH')
 if sha256(__file__)!=plan['runner_sha256']:raise ValueError('RUNNER_HASH_MISMATCH')
 for path,h in plan['input_sha256'].items():
  if sha256(ROOT/path)!=h:raise ValueError('INPUT_HASH_MISMATCH:'+path)
 verify_transferred_pins();selection=verify_selection();fit=json.loads((ROOT/plan['normal_fit_manifest']).read_text());config=json.loads(CONFIG.read_text())
 import numpy as np
 from PIL import Image
 for cls,items in fit['classes'].items():
  if len(items)!=32:raise ValueError('FIT_COUNT')
  for item in items:
   path=ROOT/'data/visa_p1/raw'/item['image']
   if sha256(path)!=item['sha256']:raise ValueError('FIT_BYTES_MISMATCH')
   with Image.open(path) as im:a=np.asarray(im.convert('RGB'))
   if hashlib.sha256('x'.join(map(str,a.shape)).encode()+b'|'+a.tobytes()).hexdigest()!=item['decoded_sha256']:raise ValueError('FIT_DECODE_MISMATCH')
 if args.preflight:
  print(json.dumps({'status':'PASS','normal_fit':128,'forwards':0,'plan_sha256':sha256(PLAN)},indent=2));return
 smoke_path=ROOT/'runs/noise_head_determinism_smoke_v2.json'
 smoke=json.loads(smoke_path.read_text())
 if smoke['status']!='PASS' or smoke['protocol_sha256']!=sha256(PLAN) or smoke['smoke_sha256']!=plan['smoke_sha256'] or smoke['optimizer_updates']!=3200 or smoke['encoder_forwards']!=32 or set(smoke['results'])!=set(HEADS):raise ValueError('REAL_TRAINING_SMOKE_REQUIRED')
 for runs in smoke['results'].values():
  if len(runs)!=2 or runs[0]!=runs[1]:raise ValueError('REAL_TRAINING_SMOKE_MISMATCH')
 if not args.output or ROOT/'runs' not in args.output.resolve().parents or args.output.exists():raise ValueError('REQUIRES_NEW_RUN_DIRECTORY')
 out=args.output.resolve();out.mkdir(parents=True);os.environ['XFORMERS_DISABLED']='1'
 import cv2,torch,torch.nn as nn
 from trace_core import normalize_features,official_image_score,geometry
 if not torch.cuda.is_available():raise ValueError('CUDA_REQUIRED')
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
 start=time.monotonic();forwards=0;updates=0;scores=[];training=[];mask_records=[];fit_stats=[];maps=[]
 model=load_frozen_model('cuda:0',config)
 save_json(out/'run_config.json',{'protocol_sha256':sha256(PLAN),'config':config,'gpu_name':torch.cuda.get_device_name(0),'synthetic_supervision':True})
 from PIL import Image
 class Head(nn.Module):
  def __init__(self,kind,dim):
   super().__init__();self.kind=kind
   if kind=='linear':self.net=nn.Linear(dim,1)
   else:
    self.hidden=nn.Linear(dim,128);self.out=nn.Linear(128,1)
    if kind=='random_hidden':self.hidden.requires_grad_(False)
    if kind=='adaptor_mlp':
     self.adaptor=nn.Linear(dim,dim);nn.init.zeros_(self.adaptor.weight);nn.init.zeros_(self.adaptor.bias)
  def forward(self,x):
   if self.kind=='linear':return self.net(x).squeeze(-1)
   if self.kind=='adaptor_mlp':x=x+0.1*self.adaptor(x)
   return self.out(torch.relu(self.hidden(x))).squeeze(-1)
 try:
  for cls in config['classes']:
   spec=selection['classes'][cls];fit_ids=[x['image'] for x in fit['classes'][cls]];query=spec['queries']['normal']+spec['queries']['anomaly'];all_ids=fit_ids+spec['calibration']+query
   features={}
   for pos,path in enumerate(all_ids):
    if forwards>=plan['max_forwards'] or time.monotonic()-start>plan['wall_seconds_cap']:raise RuntimeError('BUDGET_REACHED')
    bgr=cv2.imread(str(ROOT/'data/visa_p1/raw'/path));
    if bgr is None:raise ValueError('IMAGE_READ_FAIL')
    rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);tensor,grid=model.prepare_image(rgb);f=model.extract_features(tensor);forwards+=1
    np.random.seed(config['pca_random_state']);keep=model.compute_background_mask(f,grid,threshold=10,masking_type=True)
    values=normalize_features(f);role='normal_fit' if path in fit_ids else ('calibration' if path in spec['calibration'] else 'development_query')
    if not np.any(keep):raise ValueError('EMPTY_MASK')
    features[path]=(values,keep,grid,role);mask_records.append({'class':cls,'image':path,'role':role,'grid_hw':list(grid),'kept':int(keep.sum()),'cells':int(keep.size)})
    if (pos+1)%32==0:print(f'FEATURE class={cls} inputs={pos+1} forwards={forwards} seconds={time.monotonic()-start:.1f}',flush=True)
   fit_array=np.concatenate([features[i][0][features[i][1].ravel()] for i in fit_ids]);mu=fit_array.mean(axis=0,dtype=np.float64).astype(np.float32);std=fit_array.std(axis=0,dtype=np.float64).astype(np.float32)
   if not np.isfinite(std).all() or np.any(std<=1e-4):raise ValueError('FIT_SCALE_DEGENERATE')
   fit_path=out/'fit_stats'/f'{cls}.npz';fit_path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(fit_path,mean=mu,std=std)
   fit_stats.append({'class':cls,'path':str(fit_path.relative_to(out)),'sha256':sha256(fit_path),'fit_tokens':len(fit_array)})
   fit_tensor=torch.from_numpy((fit_array-mu)/std).to('cuda:0');mu_t=torch.from_numpy(mu).to('cuda:0');std_t=torch.from_numpy(std).to('cuda:0')
   for seed in config['reference_seeds']:
    for arm in HEADS:
     torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);head=Head(arm,fit_tensor.shape[1]).to('cuda:0');opt=torch.optim.Adam([x for x in head.parameters() if x.requires_grad],lr=plan['learning_rate'])
     generator=torch.Generator(device='cuda:0');generator.manual_seed(seed+10000);losses=[]
     head.train()
     for step in range(plan['steps_per_head']):
      if time.monotonic()-start>plan['wall_seconds_cap']:raise RuntimeError('BUDGET_REACHED')
      ids=torch.randint(len(fit_tensor),(plan['batch_size'],),device='cuda:0',generator=generator);normal=fit_tensor[ids]
      noise=torch.randn(normal.shape,device='cuda:0',generator=generator)*plan['noise_sigma'];negative=normal+noise
      logits=head(torch.cat((normal,negative),dim=0));target=torch.cat((torch.zeros(len(normal),device='cuda:0'),torch.ones(len(normal),device='cuda:0')))
      loss=nn.functional.binary_cross_entropy_with_logits(logits,target)
      if not torch.isfinite(loss):raise ValueError('NONFINITE_TRAINING')
      opt.zero_grad(set_to_none=True);loss.backward();opt.step();updates+=1
      if step in (0,plan['steps_per_head']-1):losses.append(float(loss.detach().cpu()))
     head.eval();model_path=out/'models'/cls/f'seed{seed}'/f'{arm}.pt';model_path.parent.mkdir(parents=True,exist_ok=True)
     torch.save({k:v.detach().cpu() for k,v in head.state_dict().items()},model_path)
     training.append({'class':cls,'seed':seed,'arm':arm,'updates':plan['steps_per_head'],'trainable_parameters':sum(x.numel() for x in head.parameters() if x.requires_grad),'fit_tokens':len(fit_tensor),'first_last_loss':losses,'model_path':str(model_path.relative_to(out)),'model_sha256':sha256(model_path)})
     for path in spec['calibration']+query:
      value,keep,grid,role=features[path]
      with torch.inference_mode():
       z=(torch.from_numpy(value).to('cuda:0')-mu_t)/std_t;d=torch.sigmoid(head(z)).cpu().numpy()
      if not np.isfinite(d).all():raise ValueError('NONFINITE_SCORE')
      scores.append({'class_name':cls,'seed':seed,'image':path,'role':role,'arm':arm,'k':4,'score':official_image_score(d,keep)})
      if role=='development_query':
       token=hashlib.sha256(path.encode()).hexdigest()[:16];folder=out/cls/f'seed{seed}'/arm;folder.mkdir(parents=True,exist_ok=True)
       map_path=folder/f'{token}.npz';np.savez_compressed(map_path,score=np.where(keep.ravel(),d,0),keep_mask=keep,grid_hw=np.asarray(grid))
       maps.append({'class':cls,'seed':seed,'arm':arm,'image':path,'path':str(map_path.relative_to(out)),'sha256':sha256(map_path)})
     print(f'TRAIN class={cls} seed={seed} arm={arm} updates={updates} seconds={time.monotonic()-start:.1f}',flush=True)
   del fit_tensor
  for name,path,arm in [('baseline',plan['baseline_scores_path'],'global_1nn'),('rotation_control',plan['rotation_control_scores_path'],'score_mean')]:
   old=json.loads((ROOT/path).read_text()); selected=[r for r in old if r['arm']==arm and r['k']==4]
   if len(selected)!=672:raise ValueError('OLD_CONTROL_COUNT')
   for r in selected:scores.append({'class_name':r['class_name'],'seed':r['seed'],'image':r['image'],'role':r['role'],'arm':name,'k':4,'score':r['score']})
  save_json(out/'scores.json',scores);save_json(out/'training.json',training);save_json(out/'fit_stats.json',fit_stats);save_json(out/'mask_records.json',mask_records);save_json(out/'map_manifest.json',maps)
  save_json(out/'scoring_seal.json',{'scores_sha256':sha256(out/'scores.json'),'training_sha256':sha256(out/'training.json'),'fit_stats_sha256':sha256(out/'fit_stats.json'),'map_manifest_sha256':sha256(out/'map_manifest.json'),'forwards':forwards,'updates':updates,'development_gt_mask_files_hashed_during_preflight':True,'development_gt_masks_decoded_or_used_in_scoring':False})
  save_json(out/'completion.json',{'status':'SCORES_SEALED','forward_images':forwards,'training_updates':updates,'score_rows':len(scores),'training_groups':len(training),'map_files':len(maps),'elapsed_seconds':time.monotonic()-start})
 except Exception as exc:
  save_json(out/'failure.json',{'status':'FAILED_OR_BUDGET_STOP','error':str(exc),'forward_images':forwards,'updates':updates,'elapsed_seconds':time.monotonic()-start});raise

if __name__=='__main__':main()
