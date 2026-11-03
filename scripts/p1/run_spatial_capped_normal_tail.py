"""Fixed normal-only spatial tail readout on previously sealed MVTec maps."""
import argparse,hashlib,json,time,warnings
from pathlib import Path
import numpy as np
from common import ROOT,save_json,sha256
PLAN=ROOT/'research/outputs/spatial_capped_normal_tail_v1/protocol.json'
OLD=Path('/data/disk1/home/kgliang033/runs/luna_mvtec_rotation_expanded_v1_20261027/source/runs/expanded01')
ARMS=('baseline','rotation','spatial_capped','spatial_uncapped','shuffled_capped','global_capped')
def main():
 p=argparse.ArgumentParser();p.add_argument('--preflight',action='store_true');p.add_argument('--output',type=Path);a=p.parse_args();plan=json.loads(PLAN.read_text())
 if sha256(__file__)!=plan['runner_sha256']:raise ValueError('RUNNER_HASH_MISMATCH')
 for f,h in plan['input_sha256'].items():
  if sha256(ROOT/f)!=h:raise ValueError('INPUT_HASH_MISMATCH:'+f)
 for f,h in plan['old_sha256'].items():
  if sha256(OLD/f)!=h:raise ValueError('OLD_ARTIFACT_MISMATCH:'+f)
 sel=json.loads((ROOT/plan['selection_path']).read_text());manifest=json.loads((OLD/'map_manifest.json').read_text());score_rows=json.loads((OLD/'scores.json').read_text());maps={(x['class'],x['seed'],x['image']):x for x in manifest};old={(r['class_name'],r['seed'],r['image'],r['arm']):r['score'] for r in score_rows}
 if len(maps)!=5787 or len(old)!=40509:raise ValueError('INPUT_COUNT_MISMATCH')
 if a.preflight:print(json.dumps({'status':'PASS','manifest_count':len(maps),'old_score_rows':len(old),'forwards':0,'protocol_sha256':sha256(PLAN)}));return
 if not a.output or ROOT/'runs' not in a.output.resolve().parents or a.output.exists():raise ValueError('NEW_RUN_REQUIRED')
 out=a.output.resolve();out.mkdir(parents=True);start=time.monotonic();rows=[];fits=[];maxerr=0.;visited=0
 def get(cls,seed,image):
  nonlocal visited
  x=maps[(cls,seed,image)];p=OLD/x['path']
  if sha256(p)!=x['sha256']:raise ValueError('MAP_SHA_MISMATCH')
  z=np.load(p);shape=tuple(z['grid_hw']);d=z['single'].reshape(shape).astype(np.float64);keep=z['keep'].reshape(shape).astype(bool)
  if shape!=(32,32) or not np.isfinite(d).all() or not keep.any() or np.any(d<0):raise ValueError('MAP_GEOMETRY_OR_VALUE')
  visited+=1;return d,keep
 def score(x):
  v=x.ravel();n=max(1,int(len(v)*.01));return float(np.sort(v)[-n:].mean())
 try:
  for cls,spec in sel['classes'].items():
   ordered=sorted(spec['calibration'],key=lambda im:hashlib.sha256(('spatial-tail-v1|'+cls+'|'+im).encode()).hexdigest());fit_ids=ordered[:10];cal_ids=ordered[10:]
   if len(fit_ids)!=10 or len(cal_ids)!=10 or set(fit_ids)&set(cal_ids):raise ValueError('SPLIT_MISMATCH')
   for seed in (17,29,43):
    arrays=[get(cls,seed,im) for im in fit_ids];stack=np.stack([np.where(k,d,np.nan) for d,k in arrays]);count=np.sum(np.isfinite(stack),axis=0);globalq=float(np.quantile(stack[np.isfinite(stack)],.9,method='linear'))
    with warnings.catch_warnings():
     warnings.simplefilter('ignore',RuntimeWarning);q=np.nanquantile(stack,.9,axis=0,method='linear')
    q=np.where(count>=5,q,globalq)
    if not np.isfinite(q).all() or np.any(q<0):raise ValueError('INVALID_PRIOR')
    h=hashlib.sha256(f'spatial-tail-permutation-v1|{cls}|{seed}'.encode()).digest();perm=np.random.default_rng(int.from_bytes(h[:8],'big')).permutation(1024);shuffle=q.ravel()[perm].reshape(32,32)
    folder=out/'fit'/cls;folder.mkdir(parents=True,exist_ok=True);path=folder/f'seed{seed}.npz';np.savez_compressed(path,q90=q,count=count,global_q=np.array(globalq),permutation=perm)
    fits.append({'class':cls,'seed':seed,'fit_images':fit_ids,'calibration_images':cal_ids,'fit_path':str(path.relative_to(out)),'fit_sha256':sha256(path),'fallback_cells':int(np.sum(count<5)),'global_q':globalq})
    for im in cal_ids+spec['queries']:
     if time.monotonic()-start>plan['wall_seconds_cap']:raise ValueError('BUDGET_REACHED')
     d,k=get(cls,seed,im);base=score(np.where(k,d,0));oldbase=old[(cls,seed,im,'single')];maxerr=max(maxerr,abs(base-oldbase));
     if abs(base-oldbase)>plan['score_tolerance']:raise ValueError('BASELINE_SCORE_MISMATCH')
     cap=np.where(k,np.maximum(.5*d,d-q),0);uncap=np.where(k,np.maximum(d-q,0),0);shuf=np.where(k,np.maximum(.5*d,d-shuffle),0);glob=np.where(k,np.maximum(.5*d,d-globalq),0)
     if np.any(cap[k]<.5*d[k]-1e-12) or np.any(cap[k]>d[k]+1e-12):raise ValueError('CAP_INVARIANT_FAIL')
     vals={'baseline':base,'rotation':old[(cls,seed,im,'score_mean')],'spatial_capped':score(cap),'spatial_uncapped':score(uncap),'shuffled_capped':score(shuf),'global_capped':score(glob)};role='calibration' if im in cal_ids else 'development_query'
     for arm,v in vals.items():rows.append({'class':cls,'seed':seed,'image':im,'role':role,'arm':arm,'score':v})
   print('CLASS',cls,'files',visited,flush=True)
  if visited!=5787 or len(rows)!=32022 or len(fits)!=45:raise ValueError('COUNT_MISMATCH')
  save_json(out/'scores.json',rows);save_json(out/'fit_manifest.json',fits);save_json(out/'seal.json',{'status':'SCORES_SEALED','protocol_sha256':sha256(PLAN),'scores_sha256':sha256(out/'scores.json'),'fit_manifest_sha256':sha256(out/'fit_manifest.json'),'forwards':0,'visited_maps':visited,'max_baseline_abs_error':maxerr,'development_labels_in_preexisting_selection_metadata':True,'development_labels_used_in_scoring':False,'gt_mask_files_read':False});save_json(out/'completion.json',{'status':'SCORES_SEALED','rows':len(rows),'fit_groups':len(fits),'elapsed_seconds':time.monotonic()-start})
 except Exception as e:save_json(out/'failure.json',{'status':'FAILED','error':str(e),'visited_maps':visited});raise
if __name__=='__main__':main()
