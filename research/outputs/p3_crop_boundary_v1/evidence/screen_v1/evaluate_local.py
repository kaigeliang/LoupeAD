"""Independent CPU development evaluation; run only after score receipt exists."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import ast,csv,gzip,hashlib,json,time
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score
from scipy.ndimage import label
HERE=Path(__file__).resolve().parent;ROOT=Path(os.environ['P3_EVAL_ROOT']) if 'P3_EVAL_ROOT' in os.environ else HERE.parents[3]
if not hasattr(np,'trapezoid'):np.trapezoid=np.trapz
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def csvwrite(p,rows):
 with Path(p).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def metrics(rows,labels,arms):
 result=[]
 for cls in sorted({r['class_name'] for r in rows}):
  for seed in (17,29,43):
   for condition in ('clean','dim_070','bright_130','shift_12_m8'):
    rr=[r for r in rows if r['class_name']==cls and r['seed']==seed and r['condition']==condition and r['group']=='test']
    yy=np.array([labels[r['image']] for r in rr],bool)
    for arm in arms:
     cal=sorted(r['scores'][arm] for r in rows if r['class_name']==cls and r['seed']==seed and r['group']=='normal_threshold')
     assert len(cal)==50;tau=cal[48]
     scores=np.array([r['scores'][arm] for r in rr]);pred=scores>tau
     result.append(dict(class_name=cls,seed=seed,condition=condition,arm=arm,recall=float(pred[yy].mean()),fpr=float(pred[~yy].mean()),auroc=float(roc_auc_score(yy,scores)),ap=float(average_precision_score(yy,scores)),TP=int(pred[yy].sum()),FN=int((~pred[yy]).sum()),FP=int(pred[~yy].sum()),TN=int((~pred[~yy]).sum()),threshold=tau))
 return result

def bootstrap(rows,labels,candidates,baseline):
 """Same sampled original image IDs across seeds/conditions, class/label stratified."""
 rng=np.random.default_rng(20261023);lookup={(r['class_name'],r['seed'],r['condition'],r['image']):r for r in rows if r['group']=='test'}
 thresholds={}
 for cls in sorted({r['class_name'] for r in rows}):
  for seed in (17,29,43):
   for arm in candidates+[baseline]:
    thresholds[(cls,seed,arm)]=sorted(r['scores'][arm] for r in rows if r['class_name']==cls and r['seed']==seed and r['group']=='normal_threshold')[48]
 result={}
 for scope,conditions in [('clean',['clean']),('all4',['clean','dim_070','bright_130','shift_12_m8'])]:
  result[scope]={}
  for candidate in candidates:
   diffs={}
   for lab,metric in [(True,'recall'),(False,'fpr')]:
    draws=np.zeros(2000);point=0.
    for cls in sorted({r['class_name'] for r in rows}):
     ids=sorted({r['image'] for r in rows if r['group']=='test' and r['class_name']==cls and bool(labels[r['image']])==lab})
     delta=[]
     for image in ids:
      values=[]
      for seed in (17,29,43):
       for condition in conditions:
        r=lookup[(cls,seed,condition,image)];s=r['scores']
        values.append(int(s[candidate]>thresholds[(cls,seed,candidate)])-int(s[baseline]>thresholds[(cls,seed,baseline)]))
      delta.append(np.mean(values))
     delta=np.array(delta);point+=delta.mean()/6
     draws+=delta[rng.integers(0,len(ids),size=(2000,len(ids)))].mean(1)/6
    diffs[metric]=dict(delta=float(point),conditional_paired_bootstrap_95=np.quantile(draws,[.025,.975]).tolist())
   result[scope][candidate]=diffs
 return result

def evaluate_pixels(rows,labels,arms,mapfiles):
 # Reuse exact audited aggregation function, not the old experiment's scores.
 source=ROOT/'cache/local_only/region_readout_4f529a0/scripts/research/validate_region_readout.py'
 tree=ast.parse(source.read_text());fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='exact_pixel_metrics')
 namespace={'np':np};exec(compile(ast.Module(body=[fn],type_ignores=[]),str(source),'exec'),namespace);metric=namespace['exact_pixel_metrics']
 cache=ROOT/'cache/region_readout_v1';receipt=read(cache/'mask_receipt.json')
 for n,h in receipt['output_sha256'].items():assert sha(cache/n)==h
 mi=read(cache/'mask_index.json');masks=np.load(cache/'masks.npz')['masks'];maskby={r['image']:masks[i].astype(bool) for i,r in enumerate(mi)}
 occ={};mass={};ccs={}
 for image,gt in maskby.items():
  cc,n=label(gt,np.ones((3,3)));areas=np.bincount(cc.ravel());m=np.zeros(gt.shape)
  if n:m[gt]=1/areas[cc[gt]]
  occ[image]=gt.reshape(32,14,32,14).sum((1,3));mass[image]=m.reshape(32,14,32,14).sum((1,3));ccs[image]=(cc,areas)
 with np.load(HERE/'maps.npz',allow_pickle=False) as z: maps={a:z[a] for a in arms}
 result=[]
 for cls in sorted({r['class_name'] for r in rows}):
  for seed in (17,29,43):
   inds=[i for i,r in enumerate(rows) if r['class_name']==cls and r['seed']==seed and r['condition']=='clean' and r['group']=='test'];rr=[rows[i] for i in inds]
   positive=np.stack([occ[r['image']] for r in rr]);m=np.stack([mass[r['image']] for r in rr]);regions=sum(len(ccs[r['image']][1])-1 for r in rr)
   for arm in arms:
    arr=maps[arm][inds];stats=metric(arr,positive,m,regions)
    # Separate localization threshold calibrated on per-map max, avoiding P-score/map unit mismatch.
    calids=[i for i,r in enumerate(rows) if r['class_name']==cls and r['seed']==seed and r['group']=='normal_threshold']
    tau=sorted(float(maps[arm][i].max()) for i in calids)[48];hits=arr>tau;normal=np.array([not labels[r['image']] for r in rr]);bg=196-positive
    hitcomp=0;coverage=0.;smallhit=0;smalln=0
    for j,r in enumerate(rr):
     cc,areas=ccs[r['image']]
     if len(areas)==1:continue
     hitmask=np.repeat(np.repeat(hits[j],14,0),14,1);overlap=np.bincount(cc[hitmask],minlength=len(areas))[1:]
     hitcomp+=int((overlap>0).sum());coverage+=float((overlap/areas[1:]).sum());small=areas[1:]<=196;smalln+=int(small.sum());smallhit+=int((overlap[small]>0).sum())
    result.append(dict(class_name=cls,seed=seed,arm=arm,**stats,component_any_hit=hitcomp/regions,component_mean_coverage=coverage/regions,small_any_hit=smallhit/smalln if smalln else 0.,normal_pixel_fpr=float(hits[normal].mean()),anomalous_background_fpr=float((hits[~normal]*bg[~normal]).sum()/bg[~normal].sum())))
 return result
# Entrypoint intentionally added after export schema is confirmed, before results are inspected.
if __name__=='__main__':
 start=time.perf_counter()
 if (HERE/'evaluation_receipt.json').exists():raise RuntimeError('Do not overwrite a completed evaluation')
 plan=read(HERE/'evaluation_plan.json');assert sha(Path(__file__))==plan['evaluation_script_sha256']
 for name,h in plan['evaluation_dependencies'].items():assert sha(ROOT/name)==h
 receipt=read(HERE/'score_receipt.json')
 assert receipt['script_sha256']==sha(HERE/'screen.py') and receipt['protocol_sha256']==sha(HERE/'protocol.json')
 for name in ('scores.json.gz','index.json.gz','parameters.json','input_verification.json.gz','maps.npz'):
  assert sha(HERE/name)==receipt['artifact_sha256'][name]
 for name,h in receipt['source_manifest_sha256'].items():assert sha(ROOT/name)==h
 with gzip.open(HERE/'scores.json.gz','rt') as f:rows=json.load(f)
 assert len(rows)==13320 and all(r['index']==i for i,r in enumerate(rows))
 manifest=read(ROOT/'research/outputs/course_p1p2/manifest.json');labels={r['image']:r['label'] for r in manifest['samples']}
 arms=plan['arms'];result=metrics(rows,labels,arms);csvwrite(HERE/'image_metrics.csv',result)
 params=read(HERE/'parameters.json')
 for r in result:assert abs(r['threshold']-params[r['class_name']][str(r['seed'])]['thresholds'][r['arm']])<1e-12
 # Old baselines must be byte-value equal at score level across all conditions.
 with gzip.open(ROOT/'research/outputs/course_p3_af_v1/scores.json.gz','rt') as f: old=json.load(f)
 bykey={(r['class_name'],r['seed'],r['image'],r['condition']):r for r in old}
 for r in rows:
  original=bykey[(r['class_name'],r['seed'],r['image'],r['condition'])]
  for a in ('AD','AD_P'):assert r['scores'][a]==original['scores'][a]
 pixel=evaluate_pixels(rows,labels,['C0','R2','Q'],None);csvwrite(HERE/'pixel_diagnostics.csv',pixel)
 summary={}
 for condition in ('clean','dim_070','bright_130','shift_12_m8','all4'):
  summary[condition]={}
  for a in arms:
   rr=[r for r in result if r['arm']==a and (condition=='all4' or r['condition']==condition)]
   summary[condition][a]={k:float(np.mean([r[k] for r in rr])) for k in ('recall','fpr','auroc','ap')}
   summary[condition][a].update({k:sum(r[k] for r in rr) for k in ('TP','FN','FP','TN')})
 pixels={a:{k:float(np.mean([r[k] for r in pixel if r['arm']==a])) for k in ('pixel_ap','pixel_auroc','aupro_005','component_any_hit','component_mean_coverage','small_any_hit','normal_pixel_fpr','anomalous_background_fpr')} for a in ('C0','R2','Q')}
 gate={}
 for arm in plan['primary_candidates']:
  improvements=[];image_pass=True
  for condition in ('clean','all4'):
   a=summary[condition][arm];b=summary[condition]['AD_P']
   image_pass &= a['recall']>=b['recall'] and a['fpr']<=b['fpr']
   improvements.extend([a['recall']>b['recall'],a['fpr']<b['fpr']])
  image_pass &= any(improvements)
  pa=pixels[arm.split('_')[0]];pb=pixels['C0'];pixel_pass=pa['pixel_ap']>=pb['pixel_ap'] and pa['aupro_005']>=pb['aupro_005']
  gate[arm]=dict(image_pass=bool(image_pass),pixel_pass=bool(pixel_pass),decision='DEVELOPMENT_SIGNAL_REQUIRES_CONTROLS_AND_CONFIRMATION' if image_pass and pixel_pass else 'NO_GO_CURRENT_VERSION')
 boots=bootstrap(rows,labels,plan['primary_candidates'],'AD_P')
 write(HERE/'summary.json',dict(image_macro=summary,clean_pixel_macro=pixels,promotion=gate,bootstrap=boots,evidence='old six-class development only; no new6 or independent confirmation; pixel diagnostic nearest geometry'))
 # Changes retain paired original image identity; no testing based selection.
 changes=[]
 thresholds={(r['class_name'],r['seed'],r['arm']):r['threshold'] for r in result}
 for arm in plan['primary_candidates']:
  for condition in ('clean','dim_070','bright_130','shift_12_m8'):
   counts=dict(rescued_FN=0,lost_TP=0,removed_FP=0,new_FP=0)
   for r in rows:
    if r['group']!='test' or r['condition']!=condition:continue
    base=r['scores']['AD_P']>thresholds[(r['class_name'],r['seed'],'AD_P')];pred=r['scores'][arm]>thresholds[(r['class_name'],r['seed'],arm)]
    if base==pred:continue
    if labels[r['image']]:counts['rescued_FN' if pred else 'lost_TP']+=1
    else:counts['new_FP' if pred else 'removed_FP']+=1
   changes.append(dict(arm=arm,condition=condition,**counts))
 csvwrite(HERE/'decision_changes.csv',changes)
 write(HERE/'evaluation_receipt.json',dict(status='VERIFIED_DEVELOPMENT_SCREEN',score_receipt_sha256=sha(HERE/'score_receipt.json'),evaluation_plan_sha256=sha(HERE/'evaluation_plan.json'),wall_seconds=time.perf_counter()-start,new_GPU_hours=0,new_encoder_calls=0,
   old_baseline_scores_exact=26640,independently_recomputed_image_metric_rows=len(result),clean_pixel_metric_rows=len(pixel),outputs={name:sha(HERE/name) for name in ('image_metrics.csv','pixel_diagnostics.csv','decision_changes.csv','summary.json')}))
 print(json.dumps(dict(promotion=gate,clean=summary['clean'],all4=summary['all4'],pixel=pixels),indent=2))
