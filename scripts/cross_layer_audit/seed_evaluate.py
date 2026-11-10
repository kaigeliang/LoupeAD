"""Evaluate frozen seed 1/2 layer predictions; historical data, no training."""
import csv,hashlib,inspect,json,os,resource,sys,tempfile,time
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='6'
import numpy as np,cv2,faiss,scipy,sklearn
from scipy.ndimage import label
from sklearn.metrics import roc_auc_score,average_precision_score
from scripts.cross_layer_audit import b2_evaluate as be,seed_score as ss
ROOT=be.ROOT;RIA=be.RIA;sha=be.sha;read=be.read;require=be.require;dump=be.dump

def main(out,contract):
 start=time.monotonic();out=Path(out);contract=Path(contract);ch=sha(contract);c=read(contract)
 names=('image_metrics.json','pixel_metrics.json','bootstrap.json','paired.csv','evaluation_seal.json','evaluation_seal.pending.json','evaluation_seal.budget_failed.json')
 require(c.get('status')=='SEED_EVALUATION_AUTHORIZED' and c.get('execution_permitted') is True and str(out)==c.get('output_path'),'authorization')
 require(0<c['max_seconds']<=7200 and 0<c['max_ram_gib']<=16 and 0<c['max_disk_gib']<=12 and c['cpu_threads']==6,'budget')
 def guard():
  require(time.monotonic()-start<c['max_seconds'] and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<c['max_ram_gib']*2**30,'time/RAM')
  require(sum(p.stat().st_size for p in out.rglob('*') if p.is_file() and not p.is_symlink())<c['max_disk_gib']*2**30,'disk')
 require(not any((out/n).exists() for n in names) and not any(out.glob('pixel_work_*')),'output/orphan')
 require(sha(__file__)==c['evaluator_sha256'] and sha(ss.__file__)==c['scorer_sha256'] and sha(ss.core.__file__)==c['core_sha256'] and sha(be.score.__file__)==c['b2_scorer_sha256'] and sha(be.__file__)==c['b2_evaluator_sha256'] and sha(inspect.getsourcefile(be.exact))==c['pixel_code_sha256'] and sha(inspect.getsourcefile(be.load_gt))==c['gt_loader_sha256'],'source hash')
 require(sha(out/'prediction_seal.json')==c['prediction_seal_sha256'] and sha(RIA/'image_evaluation_seal.json')==c['ria_image_seal_sha256'],'input seal')
 seal=read(out/'prediction_seal.json');require(seal['status']=='SEED_PREDICTIONS_SEALED_BEFORE_GT' and sha(c['scoring_contract_path'])==seal['contract_sha256'] and seal['runtime_versions']=={'numpy':np.__version__,'faiss':faiss.__version__} and seal['test_records']==758 and sha(out/'test_predictions.json')==seal['test_predictions_sha256'] and sha(out/'calibration_seal.json')==seal['calibration_seal_sha256'],'score seal')
 cs=read(out/'calibration_seal.json');require(cs['status']=='ALL_SEED_CALIBRATION_SEALED_BEFORE_TEST' and cs['contract_sha256']==seal['contract_sha256'] and sha(out/'seed0_parity.json')==cs['seed0_parity_sha256'] and sha(out/'thresholds.json')==cs['thresholds_sha256'] and sha(out/'calibration_predictions.json')==cs['calibration_sha256'],'cal seal')
 cal=read(out/'calibration_predictions.json');thresholds=read(out/'thresholds.json');require(len(cal)==160 and len(thresholds)==8,'cal count')
 require(sha(ss.A4)==c['a4_manifest_sha256'],'A4 manifest SHA');a4=read(ss.A4)['records'];idx={r['view']['key']:r['view'] for r in a4};require(len(idx)==587,'A4 manifest')
 expected_cal={(seed,v['dataset'],v['image']) for v in idx.values() if v['role']=='calibration' for seed in (1,2)};require({(r['seed'],r['dataset'],r['image']) for r in cal}==expected_cal,'cal identity set')
 for r in cal:
  guard();require(sha(out/r['map'])==r['map_sha256'],'cal map');v=idx[r['key']];require((v['dataset'],v['class_name'],v['image'],v['role'])==(r['dataset'],r['class_name'],r['image'],'calibration'),'cal metadata')
  with np.load(out/r['map'],allow_pickle=False) as z:
   k=z['keep'];require(k.dtype==np.bool_ and k.shape==tuple(v['grid']) and k.any(),'cal keep')
   for l in (9,12):require(z['L'+str(l)].shape==k.shape and np.isfinite(z['L'+str(l)]).all() and core_top(z['L'+str(l)])==r['scores'][str(l)],'cal map/score')
 for key,t in thresholds.items():
  seed,ds,cl=key.split('/');cc=[r for r in cal if (r['seed'],r['dataset'],r['class_name'])==(int(seed),ds,cl)];require(len(cc)==20,'cal class')
  for l in (9,12):require(float(np.quantile([r['scores'][str(l)] for r in cc],.95,method='linear'))==t[str(l)],'q95')
 rows=read(out/'test_predictions.json');require(len(rows)==758 and len({(r['seed'],r['dataset'],r['image']) for r in rows})==758,'test coverage')
 expected_test={(seed,v['dataset'],v['image']) for v in idx.values() if v['role']=='test' for seed in (1,2)};require({(r['seed'],r['dataset'],r['image']) for r in rows}==expected_test,'test identity set')
 for r in rows:
  v=idx[r['key']];require((v['dataset'],v['class_name'],v['image'],v['role'],v['grid'],v['size_wh'])==(r['dataset'],r['class_name'],r['image'],'test',r['grid'],r['size_wh']),'test A4 identity/geometry')
  guard();require(sha(out/r['map'])==r['map_sha256'],'test map SHA')
  with np.load(out/r['map'],allow_pickle=False) as z:
   keep=z['keep'];require(keep.dtype==np.bool_ and keep.shape==tuple(r['grid']) and keep.any(),'test keep')
   for l in (9,12):require(np.isfinite(z['L'+str(l)]).all() and z['L'+str(l)].shape==tuple(r['grid']) and core_top(z['L'+str(l)])==r['scores'][str(l)],'test map/score')
 # Freeze verification completes before GT masks are read.
 scopepath=ROOT/'research/outputs/context_mixture_pilot_v1/contract.json';require(sha(scopepath)==c['scope_sha256'],'scope SHA');scope=read(scopepath)['scope'];assets={(s['dataset'],im):s['expected_assets'][im] for s in scope for im in s['test']}
 rseal=read(RIA/'image_evaluation_seal.json')
 for n,h in rseal['files'].items():require(sha(RIA/n)==h,'prior identity')
 prior={(r['dataset'],r['image']):r for r in read(RIA/'paired_changes.json') if r['source']==0 and r['threshold_mode']=='own'};require(len(prior)==379,'prior identities')
 require(sum(x['label']==1 and x['baseline_pred']==0 for x in prior.values())==18 and sum(x['label']==1 and x['baseline_pred']==1 for x in prior.values())==110 and sum(x['label']==0 and x['baseline_pred']==1 for x in prior.values())==51 and sum(x['label']==0 and x['baseline_pred']==0 for x in prior.values())==200,'baseline counts')
 for seed in (1,2):
  for sc in scope:
   got={r['image'] for r in rows if (r['seed'],r['dataset'],r['class_name'])==(seed,sc['dataset'],sc['class_name'])};require(got==set(sc['test']),'global class/seed test set')
 for r in rows:
  k=(r['dataset'],r['image']);require(k in prior and k in assets and int(assets[k]['label'])==prior[k]['label'] and assets[k]['size_wh']==r['size_wh'],'global test labels/geometry')
 image=[];pixel=[];paired=[];boots=[];rng=np.random.default_rng(20261109);peak=0
 for seed in (1,2):
  for sc in scope:
   ds,cl=sc['dataset'],sc['class_name'];lookup={r['image']:r for r in rows if (r['seed'],r['dataset'],r['class_name'])==(seed,ds,cl)};require(set(lookup)==set(sc['test']),'class test identity');rr=[lookup[x] for x in sc['test']]
   y=np.array([assets[ds,r['image']]['label'] for r in rr]);require(all(int(y[i])==prior[ds,r['image']]['label'] for i,r in enumerate(rr)),'label identity')
   scores={l:np.array([r['scores'][str(l)] for r in rr]) for l in (9,12)};t=thresholds[f'{seed}/{ds}/{cl}'];pred={l:scores[l]>t[str(l)] for l in (9,12)};base=pred[12]
   for l in (9,12):
    p=pred[l];image.append({'seed':seed,'dataset':ds,'class_name':cl,'layer':l,'threshold':t[str(l)],'n':len(y),'normal':int((y==0).sum()),'anomaly':int((y==1).sum()),'fp':int(((y==0)&p).sum()),'fn':int(((y==1)&~p).sum()),'recall':float(p[y==1].mean()),'fpr':float(p[y==0].mean()),'image_auroc':float(roc_auc_score(y,scores[l])),'image_ap':float(average_precision_score(y,scores[l])),'tp_rescue':int(((y==1)&~base&p).sum()),'lost_tp':int(((y==1)&base&~p).sum()),'tn_to_fp':int(((y==0)&~base&p).sum()),'fp_removal':int(((y==0)&base&~p).sum())})
    for i,r in enumerate(rr):paired.append({'seed':seed,'dataset':ds,'class_name':cl,'image':r['image'],'layer':l,'label':int(y[i]),'baseline_pred':int(base[i]),'pred':int(p[i]),'score':float(scores[l][i]),'threshold':t[str(l)]})
   samples={k:[] for k in ('auroc','ap','recall','fpr')}
   for rep in range(2000):
    if rep%100==0:guard()
    ix=rng.integers(0,len(y),size=len(y));yy=y[ix]
    if not (np.any(yy==0) and np.any(yy==1)):continue
    pp=pred[9][ix];bb=base[ix];pos=yy==1;neg=yy==0
    samples['auroc'].append(float(roc_auc_score(yy,scores[9][ix])-roc_auc_score(yy,scores[12][ix])));samples['ap'].append(float(average_precision_score(yy,scores[9][ix])-average_precision_score(yy,scores[12][ix])));samples['recall'].append(float(pp[pos].mean()-bb[pos].mean()));samples['fpr'].append(float(pp[neg].mean()-bb[neg].mean()))
   boots.append({'seed':seed,'dataset':ds,'class_name':cl,'metrics':{k:{'valid_replicates':len(v),'ci95':np.quantile(v,[.025,.975]).tolist() if v else None} for k,v in samples.items()}})
   sizes=[int(np.prod(assets[ds,r['image']]['size_wh'])) for r in rr];off=np.r_[0,np.cumsum(sizes)];n=int(off[-1])
   with tempfile.TemporaryDirectory(prefix='pixel_work_',dir=out) as td:
    yy=np.memmap(Path(td)/'labels',dtype='bool',mode='w+',shape=(n,));ww=np.memmap(Path(td)/'weights',dtype='float32',mode='w+',shape=(n,));vv=np.memmap(Path(td)/'values',dtype='float64',mode='w+',shape=(n,));regions=0
    for j,r in enumerate(rr):
     guard();gt=be.load_gt(ds,assets[ds,r['image']]);comp,count=label(gt,structure=np.array([[0,1,0],[1,1,1],[0,1,0]],np.int8));regions+=count;sl=slice(off[j],off[j+1]);yy[sl]=gt.ravel();weight=np.zeros(gt.shape,np.float32)
     if count:
      area=np.bincount(comp.ravel());weight[gt]=1/area[comp[gt]]
     ww[sl]=weight.ravel()
    require(regions>0,'GT regions')
    for j in range(0,n,1_000_000):ww[j:j+1_000_000]/=regions
    for l in (9,12):
     for j,r in enumerate(rr):
      guard();require(sha(out/r['map'])==r['map_sha256'],'map changed')
      with np.load(out/r['map'],allow_pickle=False) as z:m=be.score.render(z['L'+str(l)],r['size_wh'][::-1])
      vv[off[j]:off[j+1]]=m.ravel()
     result,p=be.run_pixel(vv,yy,ww,guard,c['max_ram_gib']*2**30);peak=max(peak,p);pixel.append({'seed':seed,'dataset':ds,'class_name':cl,'layer':l,'regions':regions,**result});print('PIXEL',seed,ds,cl,l,flush=True)
    del yy,ww,vv
   guard()
 dump(out/'image_metrics.json',{'status':'HISTORICAL_SEED_STABILITY_RESULTS_REQUIRES_REVIEW','results':image});dump(out/'pixel_metrics.json',{'status':'HISTORICAL_SEED_STABILITY_RESULTS_REQUIRES_REVIEW','results':pixel,'method':'exact ties, 4-connected region AUPRO@0.30'});dump(out/'bootstrap.json',{'seed':20261109,'replicates':2000,'unit':'paired image within class; same images across reference seeds','results':boots})
 with open(out/'paired.csv','x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(paired[0]));w.writeheader();w.writerows(paired)
 guard();require(sha(contract)==ch and sha(out/'prediction_seal.json')==c['prediction_seal_sha256'],'binding changed')
 dump(out/'evaluation_seal.pending.json',{'status':'SEED_EVALUATION_COMPLETE_REQUIRES_REVIEW','contract_sha256':ch,'prediction_seal_sha256':sha(out/'prediction_seal.json'),'files':{n:sha(out/n) for n in ('image_metrics.json','pixel_metrics.json','bootstrap.json','paired.csv')},'wall_seconds':time.monotonic()-start,'parent_peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'sampled_parent_plus_worker_rss_bytes':peak,'rss_note':'sum may double-count shared pages and miss short peaks','runtime_versions':{'numpy':np.__version__,'faiss':faiss.__version__,'opencv':cv2.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__}})
 try:guard();(out/'evaluation_seal.pending.json').rename(out/'evaluation_seal.json');guard()
 except BaseException:
  if (out/'evaluation_seal.json').exists():(out/'evaluation_seal.json').rename(out/'evaluation_seal.budget_failed.json')
  raise
 print('SEED_EVALUATION_COMPLETE',flush=True)
def core_top(x):return ss.core.top1(x)
if __name__=='__main__':main(sys.argv[1],sys.argv[2])
