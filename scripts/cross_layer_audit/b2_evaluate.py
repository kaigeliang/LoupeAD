"""B2 CPU evaluation: verify every frozen map digest before reading GT masks."""
import csv,hashlib,inspect,json,multiprocessing,os,resource,sys,tempfile,time
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='6'
import numpy as np,cv2
from scipy.ndimage import label
from sklearn.metrics import roc_auc_score,average_precision_score
from scripts.cross_layer_audit import b2_score as score
ROOT=Path('/data/disk1/home/kgliang033/projects/reference-influence-audit-20261109')
sys.path.append(str(ROOT))
from scripts.reference_influence.pixel import exact
from scripts.context_mixture.evaluate import load_gt
from threadpoolctl import threadpool_limits
cv2.setNumThreads(1)
score.faiss.omp_set_num_threads(6)
threadpool_limits(limits=6)
LAYERS=(3,6,9,12);B1=score.B1;RIA=score.RIA
sha=score.sha;read=score.read;require=score.require;dump=score.dump

def pixel_worker(v,y,w,connection):
 try:connection.send(('ok',exact(v,y,w)))
 except BaseException as e:connection.send(('error',repr(e)))
 finally:connection.close()

def current_rss(pid):
 for line in Path(f'/proc/{pid}/status').read_text().splitlines():
  if line.startswith('VmRSS:'):return int(line.split()[1])*1024
 raise RuntimeError('RSS unavailable')

def run_pixel(v,y,w,guard,ram_limit):
 parent,child=multiprocessing.get_context('fork').Pipe(duplex=False)
 proc=multiprocessing.get_context('fork').Process(target=pixel_worker,args=(v,y,w,child));proc.start();child.close();peak_combined=0
 try:
  while not parent.poll(.25):
   guard()
   if not proc.is_alive():
    if parent.poll(.25):break
    raise RuntimeError('pixel worker exited without result')
   try:combined=current_rss(os.getpid())+current_rss(proc.pid)
   except (FileNotFoundError,RuntimeError) as e:
    if isinstance(e,RuntimeError) and str(e)!='RSS unavailable':raise
    if parent.poll(.25):break
    raise
   peak_combined=max(peak_combined,combined);require(combined<ram_limit,'pixel worker RSS budget')
  status,result=parent.recv();proc.join(timeout=3)
  require(status=='ok' and not proc.is_alive(),'pixel worker failure: '+str(result))
  guard();return result,peak_combined
 finally:
  parent.close()
  if proc.is_alive():
   proc.terminate();proc.join(timeout=3)
   if proc.is_alive():proc.kill();proc.join(timeout=3)
   if proc.is_alive():raise RuntimeError('pixel worker could not be stopped')

def main(out,contract_path):
 out=Path(out);contract_path=Path(contract_path);ch=sha(contract_path);c=read(contract_path);start=time.monotonic();output_names=('b2_image_evaluation.json','b2_pixel_evaluation.json','b2_paired_changes.csv','b2_image_bootstrap.json','b2_evaluation_seal.json','b2_evaluation_seal.pending.json','b2_evaluation_seal.budget_failed.json')
 require(c.get('status')=='B2_EVALUATION_CONTRACT_FROZEN' and c.get('execution_permitted') is True and c.get('output_path')==str(out),'evaluation authorization')
 require(c.get('cpu_threads')==6,'CPU thread contract')
 require(0<c['wall_seconds_max']<=7200 and 0<c['ram_bytes_max']<=17179869184 and 0<c['output_bytes_max']<=12884901888,'budget invalid')
 def guard():
  used=sum(p.stat().st_size for p in out.rglob('*') if p.is_file() and not p.is_symlink())
  require(time.monotonic()-start<c['wall_seconds_max'] and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<c['ram_bytes_max'] and used<c['output_bytes_max'],'evaluation budget')
 require(not any((out/n).exists() for n in output_names) and not any(out.glob('pixel_work_*')),'evaluation output or orphan work exists');guard()
 require(sha(__file__)==c['evaluator_sha256'] and sha(score.__file__)==c['scorer_sha256'] and sha(score.core.__file__)==c['core_sha256'],'source hash')
 require(sha(inspect.getsourcefile(exact))==c['pixel_code_sha256'] and sha(inspect.getsourcefile(load_gt))==c['gt_loader_sha256'],'actual loaded pixel source hash')
 require(sha(out/'prediction_seal.json')==c['prediction_seal_sha256'],'B2 prediction seal hash');seal=read(out/'prediction_seal.json')
 require(seal['status']=='B2_PREDICTIONS_SEALED_BEFORE_B2_GT_EVALUATION' and seal['test_count']==379 and sha(out/'test_predictions.json')==seal['test_predictions_sha256'],'B2 seal')
 require(sha(c['score_contract_path'])==seal['contract_sha256'] and sha(out/'calibration_seal.json')==seal['calibration_seal_sha256'],'B2 binding')
 cs=read(out/'calibration_seal.json');require(cs['status']=='B2_CALIBRATION_SEALED_BEFORE_B2_TEST_MAPS' and cs['count']==80 and sha(out/'thresholds.json')==cs['thresholds_sha256'] and sha(out/'calibration_predictions.json')==cs['predictions_sha256'],'calibration binding')
 cal=read(out/'calibration_predictions.json');th=read(out/'thresholds.json');require(len(cal)==80 and len({(r['dataset'],r['image']) for r in cal})==80,'calibration count')
 for r in cal:require(sha(out/r['map'])==r['map_sha256'],'calibration map')
 for key in th:
  ds,cl=key.split('/');subset=[r for r in cal if (r['dataset'],r['class_name'])==(ds,cl)];require(len(subset)==20,'per class calibration')
  for l in LAYERS:require(float(np.quantile([r['scores'][str(l)] for r in subset],.95,method='linear'))==th[key][str(l)],'calibration q95 mismatch')
 require(sha(B1/'prediction_seal.json')==c['b1_prediction_seal_sha256'] and sha(RIA/'seal.json')==c['ria_seal_sha256'],'prior seal')
 rows=read(out/'test_predictions.json');require(len(rows)==379 and len({(r['dataset'],r['image']) for r in rows})==379,'test coverage')
 require(seal['runtime_versions']=={'numpy':np.__version__,'opencv':cv2.__version__,'scipy':score.scipy.__version__,'faiss':score.faiss.__version__},'runtime version')
 # Re-render all 1516 deterministic anomaly maps and verify before opening GT.
 for j,r in enumerate(rows):
  guard();require(sha(B1/r['b1_map'])==r['b1_map_sha256'],'native map hash')
  with np.load(B1/r['b1_map'],allow_pickle=False) as z:
   for l in LAYERS:
    m=score.render(z[f'L{l}'],r['size_wh'][::-1]);require(score.map_hash(m)==r['rendered_map_sha256_le_float64'][str(l)],'rendered map hash')
  if (j+1)%50==0:print('verified maps',j+1,flush=True)
 require(ch==sha(contract_path) and sha(out/'prediction_seal.json')==c['prediction_seal_sha256'],'seal changed before GT')
 # Existing historical ground truth is opened only after this B2 verification.
 scopepath=ROOT/'research/outputs/context_mixture_pilot_v1/contract.json';require(sha(scopepath)==c['scope_contract_sha256'],'scope hash')
 scope=read(scopepath)['scope'];assets={(s['dataset'],im):s['expected_assets'][im] for s in scope for im in s['test']}
 ria_eval=read(RIA/'image_evaluation_seal.json');require(sha(RIA/'image_evaluation_seal.json')==c['ria_image_seal_sha256'],'RIA image seal')
 for n,h in ria_eval['files'].items():require(sha(RIA/n)==h,'RIA image file')
 require(sha(RIA/'pixel_evaluation_seal.json')==c['ria_pixel_seal_sha256'],'RIA pixel seal hash')
 rp=read(RIA/'pixel_evaluation_seal.json');require(rp['prediction_seal_sha256']==sha(RIA/'seal.json') and sha(RIA/'pixel_evaluation.json')==rp['pixel_evaluation.json'],'RIA pixel seal')
 old_image=read(RIA/'image_evaluation.json')['summary'];old_pixel=read(RIA/'pixel_evaluation.json')['results']
 prior={(r['dataset'],r['image']):r for r in read(RIA/'paired_changes.json') if r['source']==0 and r['threshold_mode']=='own'}
 require(len(prior)==379 and set(prior)=={(r['dataset'],r['image']) for r in rows},'prior group coverage')
 require(sum(r['label']==1 and r['baseline_pred']==0 for r in prior.values())==18 and sum(r['label']==0 and r['baseline_pred']==1 for r in prior.values())==51 and sum(r['label']==1 and r['baseline_pred']==1 for r in prior.values())==110 and sum(r['label']==0 and r['baseline_pred']==0 for r in prior.values())==200,'prior group count')
 thresholds=read(out/'thresholds.json');image_results=[];paired=[];pixel_results=[];bootstrap=[];rng=np.random.default_rng(20261109);peak_combined_rss=0
 for sc in scope:
  ds,cl=sc['dataset'],sc['class_name'];lookup={r['image']:r for r in rows if (r['dataset'],r['class_name'])==(ds,cl)};require(set(lookup)==set(sc['test']),'class coverage');rr=[lookup[im] for im in sc['test']]
  y=np.array([assets[ds,r['image']]['label'] for r in rr]);require(all(int(y[i])==prior[ds,r['image']]['label'] for i,r in enumerate(rr)),'label identity')
  base=np.array([prior[ds,r['image']]['baseline_pred'] for r in rr],dtype=bool);t=thresholds[ds+'/'+cl]
  for l in LAYERS:
   v=np.array([r['scores'][str(l)] for r in rr]);pred=v>t[str(l)];require(l!=12 or np.array_equal(pred,base),'L12 classification parity')
   entry={'dataset':ds,'class_name':cl,'layer':l,'threshold':t[str(l)],'n':len(y),'normal':int((y==0).sum()),'anomaly':int((y==1).sum()),'image_auroc':float(roc_auc_score(y,v)),'image_ap':float(average_precision_score(y,v)),'fp':int(((y==0)&pred).sum()),'fn':int(((y==1)&~pred).sum()),'recall':float(((y==1)&pred).sum()/(y==1).sum()),'fpr':float(((y==0)&pred).sum()/(y==0).sum()),'tp_rescue':int(((y==1)&~base&pred).sum()),'lost_tp':int(((y==1)&base&~pred).sum()),'tn_to_fp':int(((y==0)&~base&pred).sum()),'fp_removal':int(((y==0)&base&~pred).sum())};image_results.append(entry)
   for i,r in enumerate(rr):paired.append({'dataset':ds,'class_name':cl,'image':r['image'],'layer':l,'label':int(y[i]),'baseline_pred':int(base[i]),'pred':int(pred[i]),'score':float(v[i]),'threshold':t[str(l)]})
  for layer in (3,6,9):
   values=np.array([r['scores'][str(layer)] for r in rr]);base_values=np.array([r['scores']['12'] for r in rr]);pred=values>t[str(layer)];samples={k:[] for k in ('auroc','ap','recall','fpr')}
   for rep in range(2000):
    if rep%100==0:guard()
    ix=rng.integers(0,len(y),size=len(y));yy=y[ix]
    if not np.any(yy==0) or not np.any(yy==1):continue
    pp=pred[ix];bb=base[ix];pos=yy==1;neg=yy==0
    samples['auroc'].append(float(roc_auc_score(yy,values[ix])-roc_auc_score(yy,base_values[ix])))
    samples['ap'].append(float(average_precision_score(yy,values[ix])-average_precision_score(yy,base_values[ix])))
    samples['recall'].append(float(pp[pos].mean()-bb[pos].mean()));samples['fpr'].append(float(pp[neg].mean()-bb[neg].mean()))
   bootstrap.append({'dataset':ds,'class_name':cl,'layer':layer,'paired_vs':12,'n_images':len(y),'metrics':{k:{'valid_replicates':len(v),'ci95':np.quantile(v,[.025,.975]).tolist() if v else None} for k,v in samples.items()}})
  current=next(r for r in image_results if (r['dataset'],r['class_name'],r['layer'])==(ds,cl,12));baseline=next(r for r in old_image if (r['dataset'],r['class_name'],r['arm'])==(ds,cl,0))
  for key in ('threshold','fp','fn','fpr','recall','image_auroc','image_ap'):require(current[key]==baseline[key],'L12 image metric mismatch '+key)
  sizes=[int(np.prod(assets[ds,r['image']]['size_wh'])) for r in rr];off=np.r_[0,np.cumsum(sizes)];n=int(off[-1])
  with tempfile.TemporaryDirectory(prefix='pixel_work_',dir=out) as td:
   yy=np.memmap(Path(td)/'labels',dtype='bool',mode='w+',shape=(n,));ww=np.memmap(Path(td)/'weights',dtype='float32',mode='w+',shape=(n,));vv=np.memmap(Path(td)/'values',dtype='float64',mode='w+',shape=(n,));regions=0
   for j,r in enumerate(rr):
    guard();gt=load_gt(ds,assets[ds,r['image']]);comp,count=label(gt,structure=np.array([[0,1,0],[1,1,1],[0,1,0]],np.int8));regions+=count;sl=slice(off[j],off[j+1]);yy[sl]=gt.ravel();weight=np.zeros(gt.shape,np.float32)
    if count:
     area=np.bincount(comp.ravel());weight[gt]=1/area[comp[gt]]
    ww[sl]=weight.ravel()
   require(regions>0,'no GT regions')
   for j in range(0,n,1_000_000):ww[j:j+1_000_000]/=regions
   for l in LAYERS:
    for j,r in enumerate(rr):
     guard();require(sha(B1/r['b1_map'])==r['b1_map_sha256'],'native changed')
     with np.load(B1/r['b1_map'],allow_pickle=False) as z:m=score.render(z[f'L{l}'],r['size_wh'][::-1])
     require(score.map_hash(m)==r['rendered_map_sha256_le_float64'][str(l)],'render changed');vv[off[j]:off[j+1]]=m.ravel()
    guard();result,peak=run_pixel(vv,yy,ww,guard,c['ram_bytes_max']);peak_combined_rss=max(peak_combined_rss,peak);guard();pixel_results.append({'dataset':ds,'class_name':cl,'layer':l,'regions':regions,**result});print('pixel',ds,cl,l,flush=True)
   del yy,ww,vv
  current=next(r for r in pixel_results if (r['dataset'],r['class_name'],r['layer'])==(ds,cl,12));baseline=next(r for r in old_pixel if (r['dataset'],r['class_name'],r['arm'])==(ds,cl,0))
  for key in ('regions','positive_pixels','negative_pixels','pixel_ap','pixel_auroc','aupro30'):require(current[key]==baseline[key],'L12 pixel metric mismatch '+key)
  guard()
 dump(out/'b2_image_evaluation.json',{'status':'B2_IMAGE_EVALUATION_COMPLETE_REQUIRES_REVIEW','scope':'historically exposed development data','results':image_results})
 dump(out/'b2_image_bootstrap.json',{'seed':20261109,'replicates':2000,'unit':'paired images within class','results':bootstrap})
 dump(out/'b2_pixel_evaluation.json',{'status':'B2_PIXEL_EVALUATION_COMPLETE_REQUIRES_REVIEW','scope':'historically exposed development data','method':'exact score ties; equal 4-connected region weight float32; AUPRO@0.30','results':pixel_results})
 with open(out/'b2_paired_changes.csv','x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(paired[0]));w.writeheader();w.writerows(paired)
 guard();require(ch==sha(contract_path) and sha(out/'prediction_seal.json')==c['prediction_seal_sha256'] and sha(out/'test_predictions.json')==seal['test_predictions_sha256'],'binding changed')
 dump(out/'b2_evaluation_seal.pending.json',{'status':'B2_EVALUATION_COMPLETE_REQUIRES_REVIEW','contract_sha256':ch,'prediction_seal_sha256':sha(out/'prediction_seal.json'),'files':{n:sha(out/n) for n in ('b2_image_evaluation.json','b2_pixel_evaluation.json','b2_image_bootstrap.json','b2_paired_changes.csv')},'wall_seconds':time.monotonic()-start,'parent_peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'sampled_peak_parent_plus_worker_rss_bytes':peak_combined_rss,'rss_note':'sampled sum may double-count shared pages; not physical unique memory'})
 try:
  guard();(out/'b2_evaluation_seal.pending.json').rename(out/'b2_evaluation_seal.json');guard()
 except Exception:
  if (out/'b2_evaluation_seal.json').exists():(out/'b2_evaluation_seal.json').rename(out/'b2_evaluation_seal.budget_failed.json')
  raise
 print('B2_EVALUATION_COMPLETE',flush=True)
if __name__=='__main__':main(sys.argv[1],sys.argv[2])
