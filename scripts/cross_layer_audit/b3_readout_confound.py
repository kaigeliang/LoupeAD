#!/usr/bin/env python3
"""Qualify and replay rendered single-layer controls against frozen B3 outputs."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for x in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[x]='1'
import csv,hashlib,json,resource,shutil,time,sys
from pathlib import Path
import cv2,numpy as np
from scipy.ndimage import gaussian_filter
BASE=Path('/data/disk1/home/kgliang033/runs');B1=BASE/'cross_layer_b1_20261110/attempt01';B2=BASE/'cross_layer_b2_20261110/attempt01';B3=BASE/'cross_layer_b3_20261110/attempt01';A4=BASE/'cross_layer_evidence_audit_full_20261110/attempt01';OUT=BASE/'b3_readout_confound_v1/attempt01'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(p.read_text())
def dump(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def top(x):
 x=x.ravel();n=max(1,int(len(x)*.01));return np.partition(x,len(x)-n)[-n:]
def calc(z,hw,bank,qualify=False):
 vals={}; hashes={}
 for l in (9,12):
  a=z['L'+str(l)]; assert a.ndim==2 and np.isfinite(a).all()
  m=np.ascontiguousarray(gaussian_filter(cv2.resize(a,(hw[1],hw[0]),interpolation=cv2.INTER_LINEAR),4),dtype='<f8');hashes[str(l)]=hashlib.sha256(m.tobytes()).hexdigest()
  topvals=top(m); vals['render_L'+str(l)]=float(topvals.mean());rank=np.asarray(np.searchsorted(bank[l],topvals,side='right')/len(bank[l]),dtype='<f4');vals['rank_L'+str(l)]=float(rank.mean())
  if qualify:
   full=np.asarray(np.searchsorted(bank[l],m,side='right')/len(bank[l]),dtype='<f4');assert abs(float(top(full).mean())-vals['rank_L'+str(l)])<1e-7
 return vals,hashes
def main(contractpath):
 start=time.monotonic();c=read(Path(contractpath));assert c['execution_permitted'] and sha(Path(__file__))==c['script_sha256'] and not OUT.exists();assert shutil.disk_usage(OUT.parent.parent).free>1024**3
 def guard():
  if time.monotonic()-start>c['wall_seconds_max'] or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024>c['ram_bytes_max'] or shutil.disk_usage(OUT).free<512*1024**2 or sum(f.stat().st_size for f in OUT.iterdir() if f.is_file())>c['resources']['output_bytes_max']:raise RuntimeError('resource guard')
 for path,h in c['inputs'].items():assert sha(BASE/path)==h,path
 manifest=read(A4/'layer_feature_manifest.json')['records'];views={x['view']['key']:x['view'] for x in manifest};assert len(views)==587
 cal=read(B2/'calibration_predictions.json'); tests=read(B2/'test_predictions.json'); bankrows=read(B3/'rank_banks.json');assert len(cal)==80 and len(tests)==379
 for role,rs in [('calibration',cal),('test',tests)]:
  assert len({r['key'] for r in rs})==len(rs) and {r['key'] for r in rs}=={k for k,v in views.items() if v['role']==role}
 banks={(x['dataset'],x['class_name'],x['layer']):x for x in bankrows}; assert len(banks)==16
 OUT.mkdir(parents=True); calout=[];ths={}
 for ds,cl in sorted({(r['dataset'],r['class_name']) for r in cal}):
  group=[x for x in cal if (x['dataset'],x['class_name'])==(ds,cl)];assert len(group)==20;bank={}
  for l in (9,12):
   row=banks[(ds,cl,l)];p=B3/row['path'];assert sha(p)==row['sha256'];bank[l]=np.load(p,mmap_mode='r');assert len(bank[l])==row['pixels'] and bank[l].dtype==np.float64 and np.isfinite(bank[l]).all() and np.all(bank[l][1:]>=bank[l][:-1])
  for j,r in enumerate(group):
   guard();v=views[r['key']];assert (v['dataset'],v['class_name'],v['image'],v['role'])==(ds,cl,r['image'],'calibration');p=B2/r['map'];assert sha(p)==r['map_sha256']
   with np.load(p,allow_pickle=False) as z:
    for l in (9,12):
     a=z['L'+str(l)];assert list(a.shape)==v['grid'] and np.isfinite(a).all() and float(top(a).mean())==r['scores'][str(l)]
    vals,_=calc(z,v['size_wh'][::-1],bank,qualify=(j==0))
   guard()
   calout.append({'dataset':ds,'class_name':cl,'image':r['image'],'key':r['key'],'scores':vals})
  ths[ds+'/'+cl]={name:float(np.quantile([x['scores'][name] for x in calout if (x['dataset'],x['class_name'])==(ds,cl)],.95,method='linear')) for name in ['render_L9','render_L12','rank_L9','rank_L12']}; print('CAL',ds,cl,flush=True)
 dump(OUT/'calibration_scores.json',calout);dump(OUT/'thresholds.json',ths);dump(OUT/'calibration_seal.json',{'status':'CALIBRATION_SEALED_BEFORE_TEST','calibration_scores_sha256':sha(OUT/'calibration_scores.json'),'thresholds_sha256':sha(OUT/'thresholds.json'),'count':80,'contract_sha256':sha(Path(contractpath))})
 cs=read(OUT/'calibration_seal.json');assert sha(OUT/'calibration_scores.json')==cs['calibration_scores_sha256'] and sha(OUT/'thresholds.json')==cs['thresholds_sha256']
 result=[];verified=0
 for ds,cl in sorted({(r['dataset'],r['class_name']) for r in tests}):
  bank={l:np.load(B3/banks[(ds,cl,l)]['path'],mmap_mode='r') for l in (9,12)}
  for r in [x for x in tests if (x['dataset'],x['class_name'])==(ds,cl)]:
   guard();v=views[r['key']];assert (v['dataset'],v['class_name'],v['image'],v['role'],v['size_wh'])==(ds,cl,r['image'],'test',r['size_wh']);p=B1/r['b1_map'];assert sha(p)==r['b1_map_sha256']
   with np.load(p,allow_pickle=False) as z:
    for l in (9,12):
     a=z['L'+str(l)];assert list(a.shape)==v['grid'] and np.isfinite(a).all() and float(top(a).mean())==r['scores'][str(l)]
    vals,hashes=calc(z,r['size_wh'][::-1],bank)
   guard()
   for l in (9,12):assert hashes[str(l)]==r['rendered_map_sha256_le_float64'][str(l)];verified+=1
   result.append({'dataset':ds,'class_name':cl,'image':r['image'],'key':r['key'],'scores':vals})
  print('TEST',ds,cl,flush=True)
 guard();assert len(result)==379 and verified==758
 for path,h in c['inputs'].items():assert sha(BASE/path)==h
 dump(OUT/'test_scores.json',result);dump(OUT/'prediction_seal.json',{'status':'TEST_SCORES_SEALED','calibration_seal_sha256':sha(OUT/'calibration_seal.json'),'test_scores_sha256':sha(OUT/'test_scores.json'),'render_sha_verified':verified,'test_count':379,'wall_seconds':time.monotonic()-start,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'nn_calls':0,'gpu_calls':0,'encoder_calls':0,'raw_gt_reads':0})
 print('COMPLETE',flush=True)
if __name__=='__main__':main(sys.argv[1])
