"""Fixed cross-reference support and reverse query coverage screen."""
import argparse,hashlib,json,os,time
from pathlib import Path
from common import ROOT,OUT,CONFIG,save_json,sha256,verify_selection
from run_rotref_minimal import load_frozen_model,nearest_gpu,verify_transferred_pins
PLAN=ROOT/'research/outputs/reference_coverage_screen_v1/protocol.json'
def main():
 p=argparse.ArgumentParser();m=p.add_mutually_exclusive_group(required=True);m.add_argument('--preflight',action='store_true');m.add_argument('--execute-gpu',action='store_true');p.add_argument('--output',type=Path);a=p.parse_args();plan=json.loads(PLAN.read_text())
 if sha256(__file__)!=plan['runner_sha256']:raise ValueError('RUNNER_HASH_MISMATCH')
 for f,h in plan['input_sha256'].items():
  if sha256(ROOT/f)!=h:raise ValueError('INPUT_HASH_MISMATCH:'+f)
 verify_transferred_pins();sel=verify_selection();config=json.loads(CONFIG.read_text())
 if a.preflight:print(json.dumps({'status':'PASS','protocol_sha256':sha256(PLAN),'forwards':0}));return
 if not a.output or ROOT/'runs' not in a.output.resolve().parents or a.output.exists():raise ValueError('NEW_RUN_REQUIRED')
 out=a.output.resolve();out.mkdir(parents=True);os.environ['XFORMERS_DISABLED']='1'
 import cv2,numpy as np,torch,faiss
 from trace_core import normalize_features,nearest
 if not torch.cuda.is_available():raise ValueError('CUDA_REQUIRED')
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_num_threads(2);faiss.omp_set_num_threads(4);model=load_frozen_model('cuda:0',config);start=time.monotonic();count=0;rows=[];meta=[];parity=[];maps=[]
 def extract(im):
  nonlocal count
  if count>=plan['max_forwards'] or time.monotonic()-start>plan['wall_seconds_cap']:raise ValueError('BUDGET_REACHED')
  bgr=cv2.imread(str(ROOT/'data/visa_p1/raw'/im));
  if bgr is None:raise ValueError('IMAGE_READ_FAIL')
  rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);t,grid=model.prepare_image(rgb);f=model.extract_features(t);count+=1;np.random.seed(config['pca_random_state']);keep=model.compute_background_mask(f,grid,threshold=10,masking_type=True).ravel().astype(bool)
  if not np.any(keep):raise ValueError('EMPTY_MASK')
  return np.ascontiguousarray(normalize_features(f)[keep],dtype=np.float32)
 def retrieve(bank,query,check=None):
  bt=torch.from_numpy(bank).to('cuda:0');qt=torch.from_numpy(query).to('cuda:0');d,idx=nearest_gpu(bt,torch.sum(bt*bt,dim=1),qt,torch.sum(qt*qt,dim=1,keepdim=True),torch)
  if check is not None:
   ref,ri=nearest(bank,query);err=float(np.max(np.abs(ref-d)));parity.append({'tag':check,'max_abs':err,'index_disagreements':int(np.sum(ri!=idx))})
   if err>plan['distance_tolerance']:raise ValueError('DISTANCE_PARITY_FAIL')
  return d
 def top(d):
  n=max(1,int(len(d)*.01));return float(np.mean(np.sort(d)[-n:]))
 try:
  for cls in config['classes']:
   spec=sel['classes'][cls];refs=sorted({r for group in spec['references'].values() for r in group['4']});cache={im:extract(im) for im in refs};banks={}
   for seed in config['reference_seeds']:
    refset=spec['references'][str(seed)]['4'];group=[cache[r] for r in refset];indexes=[]
    for j,features in enumerate(group):
     support=retrieve(np.ascontiguousarray(np.concatenate([g for k,g in enumerate(group) if j!=k])),features);n=max(1,len(support)//2);chosen=np.argsort(support,kind='stable')[:n];h=hashlib.sha256(f'coverage-v1|{cls}|{seed}|{j}'.encode()).digest();rnd=np.random.default_rng(int.from_bytes(h[:8],'big')).permutation(len(support))[:n];indexes.append((chosen,rnd))
     meta.append({'class':cls,'seed':seed,'reference':refset[j],'tokens':len(support),'selected':n,'support_values':support.tolist(),'supported_indexes':chosen.tolist(),'random_indexes':rnd.tolist()})
    banks[seed]=(group,indexes)
   queries=spec['queries']['normal']+spec['queries']['anomaly']
   for pos,im in enumerate(queries+spec['calibration']):
    q=extract(im);role='calibration' if im in spec['calibration'] else 'development_query';token=hashlib.sha256(im.encode()).hexdigest()[:16]
    for seed in config['reference_seeds']:
     group,idxs=banks[seed];reverse=[retrieve(q,features,f'{cls}|{seed}|{j}' if pos==0 else None) for j,features in enumerate(group)]
     full=float(np.median([top(d) for d in reverse]));support=float(np.median([top(d[ix[0]]) for d,ix in zip(reverse,idxs)]));random=float(np.median([top(d[ix[1]]) for d,ix in zip(reverse,idxs)]))
     if not np.isfinite([full,support,random]).all():raise ValueError('NONFINITE_SCORE')
     for arm,v in [('reverse_full',full),('reverse_supported',support),('reverse_random',random)]:rows.append({'class':cls,'seed':seed,'image':im,'role':role,'arm':arm,'score':v})
     folder=out/cls/f'seed{seed}';folder.mkdir(parents=True,exist_ok=True);path=folder/f'{token}.npz';np.savez_compressed(path,**{f'd{j}':d for j,d in enumerate(reverse)});maps.append({'class':cls,'seed':seed,'image':im,'path':str(path.relative_to(out)),'sha256':sha256(path)})
    if (pos+1)%16==0:print('PROGRESS',cls,pos+1,count,flush=True)
  for arm,path,oldarm in [('baseline',plan['baseline_scores_path'],'global_1nn'),('rotation',plan['rotation_scores_path'],'score_mean')]:
   old=json.loads((ROOT/path).read_text());selected=[r for r in old if r['arm']==oldarm and r['k']==4]
   if len(selected)!=672:raise ValueError('BASELINE_COUNT_MISMATCH')
   for r in selected:rows.append({'class':r['class_name'],'seed':r['seed'],'image':r['image'],'role':r['role'],'arm':arm,'score':r['score']})
  if count!=271 or len(rows)!=3360 or len(meta)!=48 or len(maps)!=672 or len(parity)!=48:raise ValueError('COUNT_MISMATCH')
  save_json(out/'scores.json',rows);save_json(out/'reference_selection.json',meta);save_json(out/'map_manifest.json',maps);save_json(out/'parity.json',parity);save_json(out/'seal.json',{'status':'SCORES_SEALED','scores_sha256':sha256(out/'scores.json'),'reference_selection_sha256':sha256(out/'reference_selection.json'),'map_manifest_sha256':sha256(out/'map_manifest.json'),'protocol_sha256':sha256(PLAN),'forwards':count,'development_gt_decoded':False});save_json(out/'completion.json',{'status':'SCORES_SEALED','forwards':count,'scores':len(rows),'maps':len(maps),'parity_checks':len(parity),'elapsed_seconds':time.monotonic()-start});print('COMPLETE',count,flush=True)
 except Exception as e:
  save_json(out/'failure.json',{'status':'FAILED','error':str(e),'forwards':count});raise
if __name__=='__main__':main()
