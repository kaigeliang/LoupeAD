"""Fixed cross-layer same-anchor excess screen with matched and permutation controls."""
import argparse,hashlib,json,os,time
from pathlib import Path
from common import ROOT,OUT,CONFIG,save_json,sha256,verify_selection
from run_rotref_minimal import load_frozen_model,nearest_gpu,verify_transferred_pins
PLAN=ROOT/'research/outputs/cross_depth_anchor_engineering_v1_1/protocol.json';ANGLES=(0,45,90,135,180,225,270,315)
def main():
 p=argparse.ArgumentParser();m=p.add_mutually_exclusive_group(required=True);m.add_argument('--preflight',action='store_true');m.add_argument('--execute-gpu',action='store_true');p.add_argument('--output',type=Path);a=p.parse_args();plan=json.loads(PLAN.read_text())
 if sha256(__file__)!=plan['runner_sha256']:raise ValueError('RUNNER_HASH_MISMATCH')
 for f,h in plan['input_sha256'].items():
  if sha256(ROOT/f)!=h:raise ValueError('INPUT_HASH_MISMATCH:'+f)
 verify_transferred_pins();sel=verify_selection();config=json.loads(CONFIG.read_text())
 if a.preflight:print(json.dumps({'status':'PASS','forwards':0,'protocol_sha256':sha256(PLAN)}));return
 if not a.output or ROOT/'runs' not in a.output.resolve().parents or a.output.exists():raise ValueError('NEW_RUN_REQUIRED')
 out=a.output.resolve();out.mkdir(parents=True);os.environ['XFORMERS_DISABLED']='1'
 import cv2,numpy as np,torch,faiss
 from trace_core import normalize_features,nearest,official_image_score
 if not torch.cuda.is_available():raise ValueError('CUDA_REQUIRED')
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_num_threads(2);faiss.omp_set_num_threads(4);model=load_frozen_model('cuda:0',config);start=time.monotonic();count=0;rows=[];maps=[];parity=[];featcheck=[];permutations=[]
 from src.utils import rotate_image
 def extract(im,angle,check=False):
  nonlocal count
  if count+(2 if check else 1)>plan['max_forwards'] or time.monotonic()-start>plan['wall_seconds_cap']:raise ValueError('BUDGET_REACHED')
  bgr=cv2.imread(str(ROOT/'data/visa_p1/raw'/im));rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);rgb=rotate_image(rgb,angle) if angle else rgb;t,grid=model.prepare_image(rgb)
  with torch.inference_mode():ls=model.model.get_intermediate_layers(t.unsqueeze(0).to('cuda:0'),n=[5,11],norm=True)
  count+=1;f=[q.squeeze(0).cpu().numpy() for q in ls]
  if check:
   x=model.extract_features(t);count+=1;err=float(np.max(np.abs(f[1]-x)));featcheck.append({'image':im,'max_abs':err})
   if err>1e-6:raise ValueError('FEATURE_PARITY_FAIL')
  return f,grid
 def build(b):
  cpu=np.ascontiguousarray(b,dtype=np.float32);gpu=torch.from_numpy(cpu).to('cuda:0');return cpu,gpu,torch.sum(gpu*gpu,dim=1)
 def get(bank,q,verify=None,anchor=False):
  cpu,gpu,n=bank;qt=torch.from_numpy(q).to('cuda:0');d,idx=nearest_gpu(gpu,n,qt,torch.sum(qt*qt,dim=1,keepdim=True),torch)
  if verify:
   ref,ri=nearest(cpu,q);err=float(np.max(np.abs(ref-d)));dis=int(np.sum(ri!=idx));parity.append({'tag':verify,'max_abs':err,'index_disagreements':dis})
   if err>plan['distance_tolerance'] or (anchor and dis):raise ValueError('NEAREST_PARITY_FAIL')
  return d,idx
 try:
  for cls in config['classes']:
   spec=sel['classes'][cls];refs=sorted({im for v in spec['references'].values() for im in v['4']});cache={(im,ang):extract(im,ang)[0] for im in refs for ang in ANGLES};banks={}
   for seed in config['reference_seeds']:
    refs4=spec['references'][str(seed)]['4'];b6=normalize_features(np.concatenate([cache[(im,ang)][0] for im in refs4 for ang in ANGLES]));b12=normalize_features(np.concatenate([cache[(im,ang)][1] for im in refs4 for ang in ANGLES]));
    if b6.shape!=b12.shape:raise ValueError('BANK_ALIGNMENT_FAIL')
    h=hashlib.sha256(f'cross-depth-permutation-v1|{cls}|{seed}'.encode()).digest();perm=np.random.default_rng(int.from_bytes(h[:8],'big')).permutation(len(b6));joint=np.concatenate((b6,b12),axis=1)/np.sqrt(2);banks[seed]=(build(b6),build(b12),build(joint),perm);permutations.append({'class':cls,'seed':seed,'count':len(perm),'sha256':hashlib.sha256(perm.astype('<i8').tobytes()).hexdigest()})
   query=spec['queries']['normal']+spec['queries']['anomaly']
   for pos,im in enumerate(query+spec['calibration']):
    f,grid=extract(im,0,check=(pos==0));np.random.seed(config['pca_random_state']);keep=model.compute_background_mask(f[1],grid,threshold=10,masking_type=True).ravel().astype(bool);q6=normalize_features(f[0]);q12=normalize_features(f[1]);qjoint=np.concatenate((q6,q12),axis=1)/np.sqrt(2);role='calibration' if im in spec['calibration'] else 'development_query';token=hashlib.sha256(im.encode()).hexdigest()[:16]
    if not keep.any():raise ValueError('EMPTY_MASK')
    for seed in config['reference_seeds']:
     b6,b12,bj,perm=banks[seed];d6,i6=get(b6,q6,f'{cls}|{seed}|L6' if pos==0 else None);d12,i12=get(b12,q12,f'{cls}|{seed}|L12' if pos==0 else None,anchor=True);joint,_=get(bj,qjoint,f'{cls}|{seed}|joint' if pos==0 else None)
     qt=torch.from_numpy(q6).to('cuda:0');anchor=b6[1][torch.from_numpy(i12).to('cuda:0')];wrong=b6[1][torch.from_numpy(perm[i12]).to('cuda:0')];danchor=(torch.sum((qt-anchor)**2,dim=1)*.5).cpu().numpy();dwrong=(torch.sum((qt-wrong)**2,dim=1)*.5).cpu().numpy();gap=np.maximum(danchor-d6,0);shuf=np.maximum(dwrong-d6,0);ind=(d6+d12)/2
     if np.any(joint+2e-5<ind) or np.any(danchor+2e-5<d6) or np.any(dwrong+2e-5<d6):raise ValueError('DISTANCE_INVARIANT_FAIL')
     choices={'L6':d6,'L12':d12,'independent_mean':ind,'paired_joint':joint,'candidate':d12+.5*gap,'permuted':d12+.5*shuf}
     for arm,v in choices.items():
      if not np.isfinite(v).all():raise ValueError('NONFINITE')
      rows.append({'class':cls,'seed':seed,'image':im,'role':role,'arm':arm,'score':official_image_score(v,keep)})
     folder=out/cls/f'seed{seed}';folder.mkdir(parents=True,exist_ok=True);path=folder/f'{token}.npz';np.savez_compressed(path,keep=keep,d6=d6,d12=d12,anchor6=danchor,wrong6=dwrong,joint=joint);maps.append({'class':cls,'seed':seed,'image':im,'role':role,'path':str(path.relative_to(out)),'sha256':sha256(path)})
    if (pos+1)%16==0:print('PROGRESS',cls,pos+1,count,flush=True)
  old=json.loads((ROOT/plan['rotation_scores_path']).read_text());selected=[r for r in old if r['arm']=='score_mean' and r['k']==4]
  if len(selected)!=672:raise ValueError('ROTATION_COUNT')
  for r in selected:rows.append({'class':r['class_name'],'seed':r['seed'],'image':r['image'],'role':r['role'],'arm':'rotation','score':r['score']})
  baseline=json.loads((ROOT/plan['baseline_scores_path']).read_text());previous={(r['class_name'],r['seed'],r['image']):r['score'] for r in baseline if r['arm']=='L12' and r['k']==4};err=max(abs(r['score']-previous[(r['class'],r['seed'],r['image'])]) for r in rows if r['arm']=='L12')
  if count!=604 or len(rows)!=4704 or len(maps)!=672 or len(parity)!=36 or len(featcheck)!=4 or err>1e-6:raise ValueError('COUNT_OR_BASELINE_MISMATCH')
  save_json(out/'scores.json',rows);save_json(out/'map_manifest.json',maps);save_json(out/'parity.json',parity);save_json(out/'feature_parity.json',featcheck);save_json(out/'permutations.json',permutations);save_json(out/'seal.json',{'scores_sha256':sha256(out/'scores.json'),'map_manifest_sha256':sha256(out/'map_manifest.json'),'protocol_sha256':sha256(PLAN),'gt_decoded_before_seal':False,'baseline_max_abs':err});save_json(out/'completion.json',{'status':'SCORES_SEALED','forwards':count,'scores':len(rows),'maps':len(maps),'distance_checks':len(parity),'elapsed_seconds':time.monotonic()-start});print('COMPLETE',count,flush=True)
 except Exception as e:save_json(out/'failure.json',{'status':'FAILED','error':str(e),'forwards':count});raise
if __name__=='__main__':main()
