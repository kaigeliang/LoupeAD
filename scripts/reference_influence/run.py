"""Frozen cache-only source deletion, with independent official replay and pre-GT seal."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='6'
import json, hashlib, sys, time
from pathlib import Path
import numpy as np, faiss
from scipy.ndimage import gaussian_filter
from scipy.stats import spearmanr
from scripts.crop_fusion import core

ROOT=Path(__file__).resolve().parents[2]
OLD=Path('/data/disk1/home/kgliang033/runs/crop_fusion_pilot_v1_20261104/attempt03')
def read(p): return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''): h.update(b)
 return h.hexdigest()
def dump(p,x): Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def key(ds,img,a): return hashlib.sha256(f'{ds}|{img}|{a}|whole'.encode()).hexdigest()[:24]
def main(out):
 out=Path(out); out.mkdir(parents=True,exist_ok=False); (out/'maps').mkdir(); start=time.time()
 inv=read(ROOT/'research/outputs/deep_position_control_v1/cache_inventory.json')['entries']; lookup={e['key']:e for e in inv}
 assert len(inv)==len(lookup)==587
 for e in inv:
  if sha(e['path'])!=e['sha256']: raise ValueError('cache hash '+e['path'])
 contract=read(ROOT/'research/outputs/context_mixture_pilot_v1/contract.json')
 for n,h in contract['baseline_receipts'].items():
  if sha(OLD/n)!=h: raise ValueError('receipt '+n)
 for n,h in read(OLD/'score_seal.json')['files'].items():
  if sha(OLD/n)!=h: raise ValueError('seal '+n)
 oldrows={(r['dataset'],r['image']):r for r in read(OLD/'scores.json')}; oldmaps={(r['dataset'],r['image']):r for r in read(OLD/'maps.json')}; thresholds=read(OLD/'thresholds.json')
 def load(ds,img,a=0):
  e=lookup[key(ds,img,a)]
  with np.load(e['path'],allow_pickle=False) as z:
   f=z['features'].copy(); g=tuple(map(int,z['grid']))
   assert list(g)==e['grid'] and str(z['input_sha256'])==e['input_sha256'] and f.shape==(g[0]*g[1],384) and np.isfinite(f).all()
  return f,g
 records=[]; max_score=0.; max_map=0.; max_full=0.; source_info={}; counters=0
 bindings={'inventory':sha(ROOT/'research/outputs/deep_position_control_v1/cache_inventory.json'),'contract':sha(ROOT/'research/outputs/context_mixture_pilot_v1/contract.json'),'official_core':sha(ROOT/'scripts/crop_fusion/core.py'),'runner':sha(__file__)}
 for role in ('calibration','test'):
  if role=='test':
   t_seal=read(out/'calibration_seal.json'); assert sha(out/'thresholds.json')==t_seal['thresholds_sha256'] and sha(out/'calibration_predictions.json')==t_seal['calibration_predictions_sha256']
  for sc in contract['scope']:
   ds=sc['dataset']; cls=sc['class_name']; ck=ds+'/'+cls; refs=sorted(sc['reference']); assert len(set(refs))==4
   indexes=[]; raw=[]
   for img in refs:
    views=[]
    for angle in range(0,360,45):
     e=lookup[key(ds,img,angle)]; assert e['role']=='reference' and e['image']==img and e['angle']==angle
     f,g=load(ds,img,angle); views.append(f); raw.append(f)
    indexes.append(core.bank(views))
   full=core.bank(raw); cal=[]
   for img in sc[role]:
    f,g=load(ds,img); keep=core.keep_mask(f,g,sc['official_query_masking']); assert keep.shape==g
    dscores=np.stack([core.distances(i,f,g,keep) for i in indexes]); baseline=core.distances(full,f,g,keep); full_from_sources=dscores.min(axis=0)
    err=float(np.max(np.abs(baseline-full_from_sources))); max_full=max(max_full,err)
    if err>2e-5: raise ValueError('source/full parity')
    # Independent full-index oracle and source exclusion validation on kept cells.
    loo=np.stack([np.min(np.delete(dscores,i,axis=0),axis=0) for i in range(4)])
    if np.any(loo < full_from_sources-1e-7): raise ValueError('monotonicity')
    if role=='calibration' and img==sc['calibration'][0]:
     for i in range(4):
      direct=core.distances(core.bank([v for j in range(4) if j!=i for v in raw[j*8:(j+1)*8]]),f,g,keep)
      if np.max(np.abs(direct-loo[i]))>2e-5: raise ValueError('direct LOO mismatch')
     if not np.array_equal(baseline,core.distances(full,f,g,keep)): raise ValueError('nonrepeatable full scoring')
     repeat=np.stack([core.distances(i,f,g,keep) for i in indexes]); repeat_loo=np.stack([np.min(np.delete(repeat,i,axis=0),axis=0) for i in range(4)])
     if not np.array_equal(loo,repeat_loo) or [core.top1(v) for v in loo]!=[core.top1(v) for v in repeat_loo]: raise ValueError('nonrepeatable loo map/score')
    order=np.argsort(dscores,axis=0,kind='stable'); winner=order[0]; margin=np.take_along_axis(dscores,order[1:2],axis=0)[0]-full_from_sources
    influence=loo-full_from_sources
    for i in range(4):
     if np.max(np.abs(influence[i]-np.where(winner==i,margin,0)))>2e-6: raise ValueError('margin identity')
    scores=[core.top1(full_from_sources)]+[core.top1(x) for x in loo]; original=oldrows[(ds,img)]; es=abs(scores[0]-original['scores']['AD_official']); max_score=max(max_score,es)
    if es>2e-5: raise ValueError('score mismatch')
    if role=='calibration': cal.append(scores)
    else:
     om=oldmaps[(ds,img)]; p=OLD/om['path']; assert sha(p)==om['sha256']
     hw=sc['expected_assets'][img]['size_wh'][::-1]; rendered=gaussian_filter(core.whole_map(full_from_sources,hw),4)
     with np.load(p,allow_pickle=False) as z: em=float(np.max(np.abs(rendered-z['AD_official'])))
     max_map=max(max_map,em)
     if em>2e-5: raise ValueError('map mismatch')
    flat=full_from_sources.ravel(); k=max(1,int(flat.size*.01)); top=np.argsort(flat,kind='stable')[-k:]; shares=np.bincount(winner.ravel()[top],minlength=4)/k; ent=float(-sum(x*np.log(x) for x in shares if x>0)/np.log(4))
    js=[]; cor=[]
    for v in loo:
     t=np.argsort(v.ravel(),kind='stable')[-k:]; js.append(len(set(top)&set(t))/len(set(top)|set(t)))
     a=full_from_sources[keep]; b=v[keep]
     rho=spearmanr(a,b).statistic if len(a)>1 and np.ptp(a)>0 and np.ptp(b)>0 else np.nan
     cor.append(float(rho) if np.isfinite(rho) else None)
    name=hashlib.sha256((ds+'|'+img).encode()).hexdigest()[:24]+'.npz'; path=out/'maps'/name
    np.savez_compressed(path,source_distance=dscores,full=full_from_sources,loo=loo,keep=keep,winner=winner,margin=margin,influence=influence)
    records.append(dict(dataset=ds,class_name=cls,image=img,role=role,scores=scores,share=shares.tolist(),entropy=ent,top_jaccard=js,keep_rank_correlation=cor,map='maps/'+name,map_sha256=sha(path)))
    counters+=1
    if counters%25==0: print('processed',counters,flush=True)
   if role=='calibration':
    q=np.quantile(np.array(cal),.95,axis=0,method='linear'); old=thresholds[ck]['AD_official']
    if abs(q[0]-old)>2e-5: raise ValueError('threshold mismatch')
    source_info[ck]={'references':refs,'thresholds':q.tolist(),'old_threshold':old}
  if role=='calibration':
   assert len(records)==80 and len(source_info)==4
   dump(out/'thresholds.json',source_info); dump(out/'calibration_predictions.json',records)
   dump(out/'calibration_seal.json',{'status':'CALIBRATION_SEALED_BEFORE_TEST','thresholds_sha256':sha(out/'thresholds.json'),'calibration_predictions_sha256':sha(out/'calibration_predictions.json'),'bindings':bindings})
   print('CALIBRATION_SEALED',flush=True)
 if len(records)!=459: raise ValueError('wrong count')
 for e in inv:
  if sha(e['path'])!=e['sha256']: raise ValueError('cache changed')
 dump(out/'predictions.json',records)
 for name,path in [('inventory',ROOT/'research/outputs/deep_position_control_v1/cache_inventory.json'),('contract',ROOT/'research/outputs/context_mixture_pilot_v1/contract.json'),('official_core',ROOT/'scripts/crop_fusion/core.py'),('runner',Path(__file__))]:
  if sha(path)!=bindings[name]: raise ValueError('source changed '+name)
 dump(out/'seal.json',{'status':'PREDICTIONS_SEALED','files':{'predictions.json':sha(out/'predictions.json'),'thresholds.json':sha(out/'thresholds.json'),'calibration_seal.json':sha(out/'calibration_seal.json'),'calibration_predictions.json':sha(out/'calibration_predictions.json')},'bindings':bindings,'maps':len(records),'max_full_grid_error':max_full,'max_score_error':max_score,'max_rendered_map_error':max_map,'elapsed_seconds':time.time()-start,'feature_hashes_unchanged':True,'encoder_calls':0,'gpu_calls':0,'gt_decodes':0,'script_sha256':sha(__file__)})
 print('SEALED',out,flush=True)
if __name__=='__main__': main(sys.argv[1])
