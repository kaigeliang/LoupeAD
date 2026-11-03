"""Normal-only fixed perturbation diagnosis of saved noise-head models."""
import argparse,hashlib,json,os,time
from pathlib import Path
from common import ROOT,OUT,CONFIG,sha256,save_json
PLAN=ROOT/'research/outputs/noise_head_radial_diagnostic_v1/protocol.json'
OLD=Path('/data/disk1/home/kgliang033/runs/luna_noise_head_engineering_v2_20261027/source/runs/attempt02')
def main():
 p=argparse.ArgumentParser();m=p.add_mutually_exclusive_group(required=True);m.add_argument('--preflight',action='store_true');m.add_argument('--execute-gpu',action='store_true');p.add_argument('--output',type=Path);a=p.parse_args();plan=json.loads(PLAN.read_text())
 if sha256(__file__)!=plan['runner_sha256']:raise ValueError('RUNNER_HASH_MISMATCH')
 for f,h in plan['input_sha256'].items():
  if sha256(ROOT/f)!=h:raise ValueError('INPUT_HASH_MISMATCH:'+f)
 for f,h in plan['old_artifact_sha256'].items():
  if sha256(OLD/f)!=h:raise ValueError('OLD_ARTIFACT_HASH_MISMATCH:'+f)
 selection=json.loads((OUT/'selection_manifest.json').read_text());files=json.loads((OUT/'prepared_files.json').read_text())['files'];filehash={x['source_path']:x['sha256'] for x in files};fit=json.loads((ROOT/plan['fit_manifest']).read_text());samples={x['image']:x for x in selection['samples']}
 for cls in plan['classes']:
  cal=selection['classes'][cls]['calibration']; f={x['image'] for x in fit['classes'][cls]}
  if len(cal)!=32 or f.intersection(cal):raise ValueError('SPLIT_MISMATCH')
  for im in cal:
   if samples[im]['role']!='calibration' or samples[im]['label']!='normal' or sha256(ROOT/'data/visa_p1/raw'/im)!=filehash[im]:raise ValueError('CALIBRATION_IMAGE_MISMATCH')
 if a.preflight:print(json.dumps({'status':'PASS','normal_images':128,'model_forwards':0,'protocol_sha256':sha256(PLAN)}));return
 if not a.output or ROOT/'runs' not in a.output.resolve().parents or a.output.exists():raise ValueError('REQUIRES_NEW_RUN_DIRECTORY')
 out=a.output.resolve();out.mkdir(parents=True);os.environ['XFORMERS_DISABLED']='1'
 import cv2,numpy as np,torch,torch.nn as nn
 from run_rotref_minimal import load_frozen_model,verify_transferred_pins
 from trace_core import normalize_features,official_image_score
 if not torch.cuda.is_available():raise ValueError('CUDA_REQUIRED')
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_num_threads(2);verify_transferred_pins();config=json.loads(CONFIG.read_text());model=load_frozen_model('cuda:0',config);start=time.monotonic();count=0;records=[];errors=[]
 oldscores=json.loads((OLD/'scores.json').read_text());scores={(r['class_name'],r['seed'],r['arm'],r['image']):r['score'] for r in oldscores if r['role']=='calibration'}
 fitstats={x['class']:x for x in json.loads((OLD/'fit_stats.json').read_text())};training=json.loads((OLD/'training.json').read_text())
 class Head(nn.Module):
  def __init__(self,kind,dim):
   super().__init__();self.kind=kind
   if kind=='linear':self.net=nn.Linear(dim,1)
   else:
    self.hidden=nn.Linear(dim,128);self.out=nn.Linear(128,1)
    if kind=='adaptor_mlp':self.adaptor=nn.Linear(dim,dim)
  def forward(self,x):
   if self.kind=='linear':return self.net(x).squeeze(-1)
   if self.kind=='adaptor_mlp':x=x+0.1*self.adaptor(x)
   return self.out(torch.relu(self.hidden(x))).squeeze(-1)
 try:
  for cls in plan['classes']:
   f=fitstats[cls];path=OLD/f['path']
   if sha256(path)!=f['sha256']:raise ValueError('FIT_STATS_MISMATCH')
   z=np.load(path);mu=z['mean'];std=z['std'];heads={}
   for t in training:
    if t['class']!=cls:continue
    path=OLD/t['model_path']
    if sha256(path)!=t['model_sha256']:raise ValueError('MODEL_HASH_MISMATCH')
    h=Head(t['arm'],len(mu)).to('cuda:0');h.load_state_dict(torch.load(path,map_location='cuda:0',weights_only=True));h.eval();heads[(t['seed'],t['arm'])]=h
   if len(heads)!=12:raise ValueError('MODEL_COUNT_MISMATCH')
   for image in selection['classes'][cls]['calibration']:
    if count>=128 or time.monotonic()-start>plan['wall_seconds_cap']:raise ValueError('BUDGET_REACHED')
    bgr=cv2.imread(str(ROOT/'data/visa_p1/raw'/image));rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);tensor,grid=model.prepare_image(rgb);features=model.extract_features(tensor);count+=1;np.random.seed(config['pca_random_state']);keep=model.compute_background_mask(features,grid,threshold=10,masking_type=True).ravel().astype(bool)
    if not keep.any():raise ValueError('EMPTY_MASK')
    val=normalize_features(features);x=(val-mu)/std;x=x.astype(np.float32);kept=x[keep];rng=np.random.default_rng(int.from_bytes(hashlib.sha256(('radial-probe-v1|'+image).encode()).digest()[:8],'big'));epsilon=rng.normal(0,.5,size=kept.shape).astype(np.float32);noisy=kept+epsilon
    r=np.linalg.norm(kept,axis=1,keepdims=True);rnoisy=np.linalg.norm(noisy,axis=1,keepdims=True)
    if np.any(r<1e-8) or np.any(rnoisy<1e-8):raise ValueError('DEGENERATE_NORM')
    fixed=noisy*(r/rnoisy);radial=kept*(rnoisy/r);normerr=float(np.max(np.abs(np.linalg.norm(fixed,axis=1)-r.ravel())))
    variants=np.stack((kept,noisy,fixed,radial));variants_t=torch.from_numpy(variants).to('cuda:0')
    for (seed,arm),h in heads.items():
     with torch.inference_mode():
      full=torch.from_numpy(x).to('cuda:0');prob=torch.sigmoid(h(full)).cpu().numpy();logits=h(variants_t).cpu().numpy();ps=1/(1+np.exp(-np.clip(logits,-80,80)))
     err=abs(official_image_score(prob,keep)-scores[(cls,seed,arm,image)]);errors.append(err)
     records.append({'class':cls,'seed':seed,'arm':arm,'image':image,'tokens':int(keep.sum()),'normal_score_error':err,'norm_fixed_max_error':normerr,'normal_norm':float(r.mean()),'noisy_norm':float(rnoisy.mean()),'perturbation_l2':float(np.linalg.norm(epsilon,axis=1).mean()),'mean_logit':{name:float(logits[i].mean()) for i,name in enumerate(('normal','noisy','norm_matched','radial_only'))},'mean_probability':{name:float(ps[i].mean()) for i,name in enumerate(('normal','noisy','norm_matched','radial_only'))}})
   print('CLASS',cls,'forwards',count,flush=True)
  if count!=128 or len(records)!=1536 or max(errors)>plan['score_tolerance']:raise ValueError('RECONSTRUCTION_OR_COUNT_MISMATCH')
  outdata={'status':'COMPLETE','protocol_sha256':sha256(PLAN),'runner_sha256':sha256(__file__),'forwards':count,'records':records,'score_reconstruction_max_error':max(errors),'elapsed_seconds':time.monotonic()-start,'scope':'Normal-calibration images only; norm intervention changes perturbation direction and magnitude; no claim about real anomaly mechanisms or performance. No training and no anomaly/mask/confirmation access.'}
  save_json(out/'records.json',outdata);save_json(out/'completion.json',{'status':'COMPLETE','records_sha256':sha256(out/'records.json'),'forwards':count,'records':len(records)})
 except Exception as e:
  save_json(out/'failure.json',{'status':'FAILED','error':str(e),'forwards':count});raise
if __name__=='__main__':main()
