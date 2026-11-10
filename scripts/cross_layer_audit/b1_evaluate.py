"""Evaluate frozen B1 distances only after verifying the full pre-GT seal."""
import csv, hashlib, json, os, sys, time, resource
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='2'
import cv2
import numpy as np
from scipy.ndimage import label
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT=Path('/data/disk1/home/kgliang033/projects/reference-influence-audit-20261109')
RIA=Path('/data/disk1/home/kgliang033/runs/reference_influence_audit_v1_20261109/attempt02')
DATA=Path('/data/disk1/home/kgliang033/projects')
LAYERS=(3,6,9,12)
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def require(ok,msg):
 if not ok: raise RuntimeError(msg)
def save(p,x): Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def mask_path(ds,p):
 q=Path(p);require(not q.is_absolute() and '..' not in q.parts,'unsafe mask path')
 if ds=='mvtec_ad': return DATA/'aiaa3201-mvtec-ad-baselines/data/mvtec_ad/raw'/q
 require(ds=='visa','dataset'); a=DATA/'aiaa3201/data/visa_course/raw'/q
 return a if a.exists() else DATA/'aiaa3201-member-b-baselines/data/visa12/raw'/q

def project(gt,grid,mode):
 h,w=gt.shape; rh,rw=(int(448*h/w),448) if w<=h else (448,int(448*w/h))
 require((rh//14,rw//14)==tuple(grid),'mask geometry/grid mismatch')
 # Area yields fractional source-pixel coverage; crop matches encoder right/bottom crop.
 if mode=='area':
  resized=cv2.resize(gt.astype(np.float32),(rw,rh),interpolation=cv2.INTER_AREA)
  return resized[:grid[0]*14,:grid[1]*14].reshape(grid[0],14,grid[1],14).mean(axis=(1,3))
 resized=cv2.resize(gt.astype(np.uint8),(rw,rh),interpolation=cv2.INTER_NEAREST)[:grid[0]*14,:grid[1]*14]
 return cv2.resize(resized,(grid[1],grid[0]),interpolation=cv2.INTER_NEAREST).astype(np.float32)

def main(out, eval_contract_path):
 out=Path(out); eval_contract_hash=sha(eval_contract_path); ec=read(eval_contract_path); start=time.monotonic()
 require(0<ec.get('wall_seconds_max',0)<=7200 and 0<ec.get('ram_bytes_max',0)<=4294967296 and 0<ec.get('output_bytes_max',0)<=1073741824,'evaluation budget')
 result_names=('b1_image_metrics.csv','b1_patch_metrics.csv','b1_area_stratification.csv','b1_casebook.csv','b1_audit.json','b1_evaluation_seal.json','b1_evaluation_seal.pending.json','b1_evaluation_seal.budget_failed.json')
 def guard():
  used=sum((out/n).stat().st_size for n in result_names if (out/n).exists())
  require(time.monotonic()-start < ec['wall_seconds_max'] and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 < ec['ram_bytes_max'] and used < ec['output_bytes_max'],'evaluation budget exceeded')
 guard()
 require(ec.get('status')=='B1_EVALUATION_CONTRACT_FROZEN_PRE_GT' and ec.get('execution_permitted') is True and str(out)==ec.get('prediction_output_path'),'evaluation authorization or output path')
 result_names=('b1_image_metrics.csv','b1_patch_metrics.csv','b1_area_stratification.csv','b1_casebook.csv','b1_audit.json','b1_evaluation_seal.json','b1_evaluation_seal.pending.json','b1_evaluation_seal.budget_failed.json')
 require(not any((out/n).exists() for n in result_names),'evaluation output exists; no overwrite or automatic retry')
 require(sha(out/'prediction_seal.json')==ec.get('prediction_seal_sha256'),'prediction seal SHA')
 seal=read(out/'prediction_seal.json')
 require(ec['evaluator_sha256']==sha(__file__),'evaluator hash')
 require(seal['status']=='PREDICTIONS_SEALED_BEFORE_GT' and seal['count']==379 and seal['max_l12_native_error']==0,'prediction seal')
 require(sha(out/'predictions.json')==seal['predictions_sha256'] and sha(ec['score_contract_path'])==seal['contract_sha256'],'prediction binding')
 rows=read(out/'predictions.json');require(len(rows)==379 and len({(r['dataset'],r['image']) for r in rows})==379,'coverage')
 for r in rows: require(sha(out/r['map'])==r['map_sha256'] and r['l12_max_error']==r['l12_score_error']==0,'prediction map')
 require(sha(RIA/'image_evaluation_seal.json')==ec['ria_image_seal_sha256'],'RIA image seal')
 prior=read(RIA/'image_evaluation_seal.json'); require(prior['prediction_seal_sha256']==sha(RIA/'seal.json'),'RIA prediction binding')
 for n,h in prior['files'].items():require(sha(RIA/n)==h,'RIA image audit file')
 scopepath=ROOT/'research/outputs/context_mixture_pilot_v1/contract.json'; require(sha(scopepath)==ec['scope_contract_sha256'],'scope identity')
 # Only after all 379 distances and frozen identities verify do GT and labels become accessible.
 scope=read(scopepath)['scope']; assets={(s['dataset'],im):s['expected_assets'][im] for s in scope for im in s['test']}
 priorrows=read(RIA/'paired_changes.json'); groups={}
 for r in priorrows:
  if r['source']==0 and r['threshold_mode']=='own': groups[(r['dataset'],r['image'])]=(r['label'],r['baseline_pred'])
 require(len(groups)==379 and set(groups)=={(r['dataset'],r['image']) for r in rows},'frozen group coverage')
 require(sum(v[0]==1 and v[1]==0 for v in groups.values())==18 and sum(v[0]==1 and v[1]==1 for v in groups.values())==110 and sum(v[0]==0 and v[1]==1 for v in groups.values())==51 and sum(v[0]==0 and v[1]==0 for v in groups.values())==200,'frozen TP/FN/FP/TN counts')
 require(all(int(assets[k]['label'])==v[0] for k,v in groups.items()),'frozen GT label metadata mismatch')
 images=[];patch=[]
 for r in rows:
  guard()
  key=(r['dataset'],r['image']); asset=assets[key]; y,pred=groups[key];require(int(asset['label'])==y,'label mismatch')
  w,h=asset['size_wh']; gt=np.zeros((h,w),bool)
  if y:
   path=mask_path(r['dataset'],asset['mask']);require(sha(path)==asset['mask_sha256'],'mask hash')
   m=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE);require(m is not None and m.shape==(h,w),'mask geometry');gt=m>0;require(gt.any(),'empty anomaly GT')
  comps,n=label(gt,structure=np.array([[0,1,0],[1,1,1],[0,1,0]])); sizes=np.bincount(comps.ravel())[1:]; area=int(gt.sum()); largest=int(sizes.max()) if len(sizes) else 0
  group=('FN' if not pred else 'TP') if y else ('FP' if pred else 'TN')
  require(sha(out/r['map'])==r['map_sha256'],'prediction map changed')
  with np.load(out/r['map'],allow_pickle=False) as z:
   keep=z['keep'].astype(bool); require(keep.shape==tuple(r['grid']),'keep shape')
   distances={l:z[f'L{l}'] for l in LAYERS}
   for mode in ('area','nearest'):
    occ=project(gt,r['grid'],mode); pos=(occ>0)&keep; neg=(occ==0)&keep
    for l in LAYERS:
     d=distances[l]; require(d.shape==keep.shape and np.isfinite(d).all(),'distance shape/finite')
     row={'dataset':r['dataset'],'class_name':r['class_name'],'image':r['image'],'key':r['key'],'prediction_map':r['map'],'prediction_map_sha256':r['map_sha256'],'group':group,'label':y,'projection':mode,'layer':l,'positive_count':int(pos.sum()),'negative_count':int(neg.sum()),'partial_count':int(((occ>0)&(occ<.5)&keep).sum()),'majority_count':int(((occ>=.5)&keep).sum()),'gt_area':area,'gt_area_ratio':area/(h*w),'largest_component':largest,'negative_mean':float(d[neg].mean()) if neg.any() else None,'negative_q95':float(np.quantile(d[neg],.95)) if neg.any() else None,'positive_mean':float(d[pos].mean()) if pos.any() else None,'auroc':None,'ap':None,'partial_auroc':None,'partial_ap':None,'majority_auroc':None,'majority_ap':None,'invalid_reason':None}
     if not pos.any() or not neg.any(): row['invalid_reason']='no_positive_kept' if not pos.any() else 'no_negative_kept'
     else:
      valid=pos|neg; labels=pos[valid]; row['auroc']=float(roc_auc_score(labels,d[valid]));row['ap']=float(average_precision_score(labels,d[valid]))
     for subset_name,positive in [('partial',(occ>0)&(occ<.5)&keep),('majority',(occ>=.5)&keep)]:
      subset=positive|neg
      if positive.any() and neg.any():
       row[subset_name+'_auroc']=float(roc_auc_score(positive[subset],d[subset]));row[subset_name+'_ap']=float(average_precision_score(positive[subset],d[subset]))
     images.append(row)
     for name,mask in [('zero',neg),('partial',(occ>0)&(occ<.5)&keep),('majority',(occ>=.5)&keep)]:
      x=d[mask];patch.append({'dataset':r['dataset'],'class_name':r['class_name'],'image':r['image'],'group':group,'projection':mode,'layer':l,'occupancy':name,'count':len(x),'distance_mean':float(x.mean()) if len(x) else None,'distance_q95':float(np.quantile(x,.95)) if len(x) else None})
 require(sum(v[0]==1 and v[1]==0 for v in groups.values())==18 and sum(v[0]==1 and v[1]==1 for v in groups.values())==110 and sum(v[0]==0 and v[1]==1 for v in groups.values())==51 and sum(v[0]==0 and v[1]==0 for v in groups.values())==200,'frozen TP/FN/FP/TN counts')
 def csvwrite(path,values):
  with open(path,'w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values)
 csvwrite(out/'b1_image_metrics.csv',images); csvwrite(out/'b1_patch_metrics.csv',patch)
 csvwrite(out/'b1_casebook.csv',[r for r in images if r['group'] in ('FN','FP')])
 # Class-stratified paired image bootstrap; valid-pair denominator is explicit.
 rng=np.random.default_rng(20261109); summaries=[]; area_rows=[]
 for mode in ('area','nearest'):
  guard()
  for group in ('FN','TP','abnormal'):
   for metric in ('auroc','ap'):
    for layer in (3,6,9):
     cases={}
     for row in images:
      if row['projection']==mode and row['group'] in (('FN','TP') if group=='abnormal' else (group,)) and row['layer'] in (layer,12): cases.setdefault((row['dataset'],row['class_name'],row['image']),{})[row['layer']]=row
     paired=[]
     for key,p in cases.items():
      if len(p)==2 and p[layer][metric] is not None and p[12][metric] is not None: paired.append((key,float(p[layer][metric]-p[12][metric]),p[layer]['gt_area_ratio'],p[layer]['largest_component']))
     allclasses=sorted({(r['dataset'],r['class_name']) for r in rows})
     byclass={cl:[] for cl in allclasses}
     for key,d,a,largest in paired:byclass[key[:2]].append(d)
     boots=[]
     if paired:
      for _ in range(2000): boots.append(float(np.mean(np.concatenate([rng.choice(v,size=len(v),replace=True) for v in byclass.values() if v]))))
     summaries.append({'projection':mode,'group':group,'metric':metric,'layer':layer,'valid_pairs':len(paired),'invalid_pairs':len(cases)-len(paired),'mean_delta_vs_L12':float(np.mean([x[1] for x in paired])) if paired else None,'ci95':np.quantile(boots,[.025,.975]).tolist() if boots else None,'by_class':{'/'.join(k):{'valid':len(v),'invalid':sum(1 for key in cases if key[:2]==k)-len(v),'group_total':sum(1 for key in cases if key[:2]==k),'mean_delta':float(np.mean(v)) if v else None,'invalid_reason':('no_group_images' if not any(key[:2]==k for key in cases) else 'no_valid_pairs') if not v else None} for k,v in byclass.items()}})
     subsets={'pooled_image_weighted':paired}
     for k in allclasses: subsets['/'.join(k)]=[item for item in paired if item[0][:2]==k]
     for class_name,sub in subsets.items():
      for name,idx in [('gt_area_ratio',2),('largest_component',3)]:
       x=np.array([r[idx] for r in sub]);y=np.array([r[1] for r in sub]);rho=spearmanr(x,y).statistic if len(sub)>2 and np.ptp(x)>0 and np.ptp(y)>0 else np.nan
       area_rows.append({'projection':mode,'group':group,'metric':metric,'layer':layer,'class':class_name,'covariate':name,'n':len(sub),'spearman':float(rho) if np.isfinite(rho) else None,'invalid_reason':None if np.isfinite(rho) else 'fewer_than_3_or_constant'})
 csvwrite(out/'b1_area_stratification.csv',area_rows)
 guard()
 summary={'status':'B1_METRICS_COMPLETE_REQUIRES_REVIEW','scope':'historically exposed development data','groups':{'FN':18,'TP':110,'normal':251},'bootstrap':{'seed':20261109,'replicates':2000,'resampling':'paired images within class; pooled mean is image-weighted, not macro'},'summary':summaries,'controls':'all zero-overlap distributions in per-image csv; no common cross-layer raw threshold','limitations':['no independent confirmation','GT projection is a patch occupancy proxy, not receptive field','no automatic B1 gate decision','nearest-neighbor source tie IDs not saved']}
 save(out/'b1_audit.json',summary)
 require(sha(eval_contract_path)==eval_contract_hash and sha(out/'prediction_seal.json')==ec['prediction_seal_sha256'] and sha(out/'predictions.json')==seal['predictions_sha256'],'binding changed during evaluation')
 guard()
 save(out/'b1_evaluation_seal.pending.json',{'status':'B1_EVALUATION_COMPLETE_REQUIRES_REVIEW','prediction_seal_sha256':sha(out/'prediction_seal.json'),'evaluation_contract_sha256':sha(eval_contract_path),'files':{p:sha(out/p) for p in ('b1_image_metrics.csv','b1_patch_metrics.csv','b1_area_stratification.csv','b1_casebook.csv','b1_audit.json')}})
 try:
  guard()
  (out/'b1_evaluation_seal.pending.json').rename(out/'b1_evaluation_seal.json')
  guard()
 except Exception:
  if (out/'b1_evaluation_seal.json').exists(): (out/'b1_evaluation_seal.json').rename(out/'b1_evaluation_seal.budget_failed.json')
  raise
 print('B1_EVALUATED',flush=True)
if __name__=='__main__':main(sys.argv[1],sys.argv[2])
