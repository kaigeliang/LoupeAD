"""Frozen two-phase normal-fitted residual fusion screen from sealed scores."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from common import ROOT,OUT,sha256,save_json
PLAN=ROOT/'research/outputs/conditional_score_residual_v1/protocol.json'
OLD=ROOT/'research/outputs/noise_head_engineering_v2/attempt02/source/runs/attempt02'
ARMS=('baseline','head','rotation','max','mean','residual','conditional','shuffled')
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();plan=json.loads(PLAN.read_text())
 if sha256(__file__)!=plan['runner_sha256']:raise ValueError('RUNNER_HASH_MISMATCH')
 for f,h in plan['input_sha256'].items():
  if sha256(ROOT/f)!=h:raise ValueError('INPUT_HASH_MISMATCH:'+f)
 out=a.output.resolve()
 if ROOT/'research/outputs/conditional_score_residual_v1' not in out.parents or out.exists():raise ValueError('NEW_OUTPUT_REQUIRED')
 out.mkdir(parents=True);old=json.loads((OLD/'scores.json').read_text());groups={};
 for row in old:
  if row['arm'] not in ('baseline','mlp','rotation_control'):continue
  k=(row['class_name'],row['seed'],row['image']);groups.setdefault(k,{})[row['arm']]=row
 result=[];fit_records=[]
 for cls in ('pcb1','macaroni1','capsules','cashew'):
  for seed in (17,29,43):
   subset={k[2]:v for k,v in groups.items() if k[:2]==(cls,seed)}
   if any(set(v)!=set(('baseline','mlp','rotation_control')) for v in subset.values()):raise ValueError('MISSING_SCORES')
   cal=sorted((i for i,v in subset.items() if v['baseline']['role']=='calibration'),key=lambda i:hashlib.sha256(('conditional-fit-v1|'+cls+'|'+i).encode()).hexdigest());dev=sorted(i for i,v in subset.items() if v['baseline']['role']=='development_query')
   if len(cal)!=32 or len(dev)!=24:raise ValueError('GROUP_SIZE_MISMATCH')
   fit=cal[:16];hold=cal[16:];vec=lambda im,name:subset[im][name]['score'];train=np.array([[vec(i,n) for n in ('baseline','mlp','rotation_control')] for i in fit]);mu=train.mean(axis=0);std=train.std(axis=0)
   if np.any(std<1e-8):raise ValueError('DEGENERATE_SCALE')
   z=(train-mu)/std;x=z[:,0];y=z[:,1];beta=float(x@y/(x@x+1.0));beta_shuffle=float(x@np.roll(y,1)/(x@x+1.0));r=y-beta*x;rs=y-beta_shuffle*x
   rmu,rstd=float(r.mean()),float(r.std());smu,sstd=float(rs.mean()),float(rs.std())
   if min(rstd,sstd)<1e-8:raise ValueError('DEGENERATE_RESIDUAL')
   fit_records.append({'class':cls,'seed':seed,'fit_images':fit,'calibration_images':hold,'mean':mu.tolist(),'std':std.tolist(),'beta':beta,'beta_shuffled':beta_shuffle,'residual_mean':rmu,'residual_std':rstd,'shuffled_mean':smu,'shuffled_std':sstd})
   for im in fit+hold+dev:
    z=(np.array([vec(im,n) for n in ('baseline','mlp','rotation_control')])-mu)/std; b,h,t=map(float,z);r=(h-beta*b-rmu)/rstd;s=(h-beta_shuffle*b-smu)/sstd
    vals={'baseline':b,'head':h,'rotation':t,'max':max(b,h),'mean':(b+h)/2,'residual':r,'conditional':max(b,r),'shuffled':max(b,s)}
    role='fit' if im in fit else ('calibration' if im in hold else 'development_query')
    for arm,v in vals.items():
     if not np.isfinite(v):raise ValueError('NONFINITE_SCORE')
     result.append({'class':cls,'seed':seed,'image':im,'role':role,'arm':arm,'score':v})
 if len(result)!=5376 or len(fit_records)!=12:raise ValueError('COUNT_MISMATCH')
 save_json(out/'scores.json',result);save_json(out/'normal_fit.json',fit_records);save_json(out/'seal.json',{'status':'SCORES_SEALED','scores_sha256':sha256(out/'scores.json'),'normal_fit_sha256':sha256(out/'normal_fit.json'),'protocol_sha256':sha256(PLAN),'development_labels_read':False,'new_forwards':0,'training_updates':0});print(json.dumps({'status':'SCORES_SEALED','rows':len(result),'groups':len(fit_records),'output':str(out)}))
if __name__=='__main__':main()
