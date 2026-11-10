"""B3 evaluate sealed fixed fusions, reusing sealed B2 L12 baseline."""
import csv,inspect,json,os,resource,sys,tempfile,time
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='6'
import numpy as np,cv2,scipy,sklearn
from scipy.ndimage import label
from sklearn.metrics import roc_auc_score,average_precision_score
from scripts.cross_layer_audit import b2_evaluate as be, b3_score as fusion
ROOT=be.ROOT;B2=fusion.B2;RIA=be.RIA;ARMS=fusion.ARMS
sha=be.sha;read=be.read;require=be.require;dump=be.dump

def main(out,contract_path):
 out=Path(out);contract_path=Path(contract_path);ch=sha(contract_path);c=read(contract_path);start=time.monotonic();names=('b3_image_evaluation.json','b3_pixel_evaluation.json','b3_image_bootstrap.json','b3_paired_changes.csv','b3_evaluation_seal.json','b3_evaluation_seal.pending.json','b3_evaluation_seal.budget_failed.json')
 require(c.get('status')=='B3_EVALUATION_CONTRACT_FROZEN' and c.get('execution_permitted') is True and c.get('output_path')==str(out) and c.get('cpu_threads')==6,'evaluation authorization')
 require(0<c['wall_seconds_max']<=7200 and 0<c['ram_bytes_max']<=17179869184 and 0<c['output_bytes_max']<=17179869184,'budget invalid')
 def guard():
  used=sum(p.stat().st_size for p in out.rglob('*') if p.is_file() and not p.is_symlink())
  require(time.monotonic()-start<c['wall_seconds_max'] and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<c['ram_bytes_max'] and used<c['output_bytes_max'],'evaluation budget')
 require(not any((out/n).exists() for n in names) and not any(out.glob('pixel_work_*')),'existing output or orphan');guard()
 require(sha(__file__)==c['evaluator_sha256'] and sha(fusion.__file__)==c['scorer_sha256'] and sha(be.__file__)==c['b2_evaluator_sha256'] and sha(fusion.b2.core.__file__)==c['core_sha256'],'source identity')
 require(sha(inspect.getsourcefile(be.exact))==c['pixel_code_sha256'] and sha(inspect.getsourcefile(be.load_gt))==c['gt_loader_sha256'],'actual loaded pixel/GT source')
 require(sha(out/'prediction_seal.json')==c['prediction_seal_sha256'] and sha(B2/'b2_evaluation_seal.json')==c['b2_evaluation_seal_sha256'] and sha(B2/'prediction_seal.json')==c['b2_prediction_seal_sha256'],'upstream seal hashes')
 ps=read(out/'prediction_seal.json');require(ps['status']=='B3_PREDICTIONS_SEALED_BEFORE_B3_GT_EVALUATION' and ps['count']==379 and sha(out/'test_predictions.json')==ps['test_predictions_sha256'] and sha(out/'calibration_seal.json')==ps['calibration_seal_sha256'] and sha(c['score_contract_path'])==ps['contract_sha256'],'prediction seal')
 es=read(B2/'b2_evaluation_seal.json');require(es['status']=='B2_EVALUATION_COMPLETE_REQUIRES_REVIEW' and es['prediction_seal_sha256']==sha(B2/'prediction_seal.json'),'B2 eval binding')
 for n,h in es['files'].items():require(sha(B2/n)==h,'B2 eval result hash')
 b2ps=read(B2/'prediction_seal.json');require(sha(B2/'calibration_seal.json')==b2ps['calibration_seal_sha256'] and sha(B2/'test_predictions.json')==b2ps['test_predictions_sha256'],'B2 prediction files')
 b2cs=read(B2/'calibration_seal.json');require(sha(B2/'thresholds.json')==b2cs['thresholds_sha256'],'original L12 threshold hash')
 cs=read(out/'calibration_seal.json');require(cs['status']=='B3_CALIBRATION_SEALED_BEFORE_B3_TEST' and cs['calibration_count']==80 and cs['bank_count']==16 and sha(out/'rank_banks.json')==cs['banks_sha256'] and sha(out/'calibration_predictions.json')==cs['calibration_predictions_sha256'] and sha(out/'thresholds.json')==cs['thresholds_sha256'],'B3 calibration binding')
 banks=read(out/'rank_banks.json');cal=read(out/'calibration_predictions.json');th=read(out/'thresholds.json');require(len(banks)==16 and len(cal)==80 and len({(r['dataset'],r['image']) for r in cal})==80,'calibration coverage')
 score_contract=read(c['score_contract_path']);require(sha(fusion.A4)==score_contract['manifest_sha256'],'A4 manifest')
 views={r['view']['key']:r['view'] for r in read(fusion.A4)['records']};require(len(views)==587,'A4 manifest keys')
 classes={(r['dataset'],r['class_name']) for r in cal};require(len(classes)==4 and set(th)=={ds+'/'+cl for ds,cl in classes} and {(r['dataset'],r['class_name'],r['layer']) for r in banks}=={(ds,cl,l) for ds,cl in classes for l in fusion.LAYERS},'bank or threshold coverage')
 require({r['key'] for r in cal}=={v['key'] for v in views.values() if v['role']=='calibration'},'calibration A4 identity set')
 for r in banks:guard();require(sha(out/r['path'])==r['sha256'],'rank bank hash')
 for r in cal:
  guard();require(sha(out/r['map'])==r['map_sha256'],'cal map hash')
  with np.load(out/r['map'],allow_pickle=False) as z:
   v=views[r['key']];require((v['dataset'],v['class_name'],v['image'])==(r['dataset'],r['class_name'],r['image']),'cal identity')
   for a in ARMS:
    q=z[a];require(q.dtype==np.float32 and q.shape==tuple(v['size_wh'][::-1]) and np.isfinite(q).all() and (q>=0).all() and (q<=1).all() and float(fusion.b2.core.top1(q))==r['scores'][a],'cal map/score mismatch')
 for key in th:
  ds,cl=key.split('/');subset=[r for r in cal if (r['dataset'],r['class_name'])==(ds,cl)];require(len(subset)==20,'per-class cal')
  for a in ARMS:require(float(np.quantile([r['scores'][a] for r in subset],.95,method='linear'))==th[key][a],'fusion q95 mismatch')
 rows=read(out/'test_predictions.json');b2rows={(r['dataset'],r['image']):r for r in read(B2/'test_predictions.json')};require(len(rows)==379 and len({(r['dataset'],r['image']) for r in rows})==379 and {(r['dataset'],r['image']) for r in rows}==set(b2rows),'test coverage')
 # All saved fusion maps, scores and shapes are checked before B3 mask reads.
 for j,r in enumerate(rows):
  guard();prior=b2rows[r['dataset'],r['image']];require(r['class_name']==prior['class_name'] and r['key']==prior['key'] and r['size_wh']==prior['size_wh'] and r['scores']['L12']==prior['scores']['12'],'baseline identity')
  require(sha(out/r['map'])==r['map_sha256'],'fusion map hash')
  with np.load(out/r['map'],allow_pickle=False) as z:
   for a in ARMS:
    q=z[a];require(q.dtype==np.float32 and q.shape==tuple(r['size_wh'][::-1]) and np.isfinite(q).all() and (q>=0).all() and (q<=1).all() and float(fusion.b2.core.top1(q))==r['scores'][a],'fusion map/score')
  if (j+1)%50==0:print('verified B3 maps',j+1,flush=True)
 require(ch==sha(contract_path) and sha(out/'prediction_seal.json')==c['prediction_seal_sha256'],'binding changed before GT')
 scopepath=ROOT/'research/outputs/context_mixture_pilot_v1/contract.json';require(sha(scopepath)==c['scope_contract_sha256'],'scope hash');scope=read(scopepath)['scope'];assets={(s['dataset'],im):s['expected_assets'][im] for s in scope for im in s['test']}
 require(sha(RIA/'image_evaluation_seal.json')==c['ria_image_seal_sha256'],'RIA image seal');ri=read(RIA/'image_evaluation_seal.json')
 for n,h in ri['files'].items():require(sha(RIA/n)==h,'RIA image file')
 prior={(r['dataset'],r['image']):r for r in read(RIA/'paired_changes.json') if r['source']==0 and r['threshold_mode']=='own'};require(set(prior)=={(r['dataset'],r['image']) for r in rows},'baseline groups')
 require(sum(r['label']==1 and r['baseline_pred']==0 for r in prior.values())==18 and sum(r['label']==1 and r['baseline_pred']==1 for r in prior.values())==110 and sum(r['label']==0 and r['baseline_pred']==1 for r in prior.values())==51 and sum(r['label']==0 and r['baseline_pred']==0 for r in prior.values())==200,'baseline counts')
 b2image=read(B2/'b2_image_evaluation.json')['results'];b2pixel=read(B2/'b2_pixel_evaluation.json')['results'];b2thresholds=read(B2/'thresholds.json')
 for sc in scope:
  ds,cl=sc['dataset'],sc['class_name'];lookup={r['image']:r for r in rows if (r['dataset'],r['class_name'])==(ds,cl)};require(set(lookup)==set(sc['test']),'global class identity')
  for im in sc['test']:
   r=lookup[im];v=views[r['key']];p=prior[ds,im];a=assets[ds,im]
   require(v['role']=='test' and (v['dataset'],v['class_name'],v['image'])==(ds,cl,im) and r['size_wh']==v['size_wh']==a['size_wh'] and int(a['label'])==p['label'] and int(r['scores']['L12']>b2thresholds[ds+'/'+cl]['12'])==p['baseline_pred'],'global test identity, geometry, label or baseline')
 images=[];pixels=[];paired=[];boot=[];rng=np.random.default_rng(20261109);peak_combined=0
 for sc in scope:
  ds,cl=sc['dataset'],sc['class_name'];lookup={r['image']:r for r in rows if (r['dataset'],r['class_name'])==(ds,cl)};require(set(lookup)==set(sc['test']),'class identity');rr=[lookup[x] for x in sc['test']]
  y=np.array([assets[ds,r['image']]['label'] for r in rr]);require(all(int(y[i])==prior[ds,r['image']]['label'] for i,r in enumerate(rr)),'label metadata')
  base=np.array([prior[ds,r['image']]['baseline_pred'] for r in rr],bool);base_score=np.array([r['scores']['L12'] for r in rr]);base_thr=b2thresholds[ds+'/'+cl]['12'];require(np.array_equal(base,base_score>base_thr),'L12 original threshold')
  base_image=next(r for r in b2image if (r['dataset'],r['class_name'],r['layer'])==(ds,cl,12));base_pixel=next(r for r in b2pixel if (r['dataset'],r['class_name'],r['layer'])==(ds,cl,12));images.append({**base_image,'arm':'L12','source':'sealed B2 native-grid baseline'});pixels.append({**base_pixel,'arm':'L12','source':'sealed B2 original pixel map'})
  for a in ARMS:
   v=np.array([r['scores'][a] for r in rr]);threshold=th[ds+'/'+cl][a];pred=v>threshold
   images.append({'dataset':ds,'class_name':cl,'arm':a,'threshold':threshold,'n':len(y),'normal':int((y==0).sum()),'anomaly':int((y==1).sum()),'image_auroc':float(roc_auc_score(y,v)),'image_ap':float(average_precision_score(y,v)),'fp':int(((y==0)&pred).sum()),'fn':int(((y==1)&~pred).sum()),'recall':float(((y==1)&pred).sum()/(y==1).sum()),'fpr':float(((y==0)&pred).sum()/(y==0).sum()),'tp_rescue':int(((y==1)&~base&pred).sum()),'lost_tp':int(((y==1)&base&~pred).sum()),'tn_to_fp':int(((y==0)&~base&pred).sum()),'fp_removal':int(((y==0)&base&~pred).sum()),'source':'rank fusion; full-resolution top1 percent'})
   for i,r in enumerate(rr):paired.append({'dataset':ds,'class_name':cl,'image':r['image'],'arm':a,'label':int(y[i]),'baseline_pred':int(base[i]),'pred':int(pred[i]),'score':float(v[i]),'threshold':threshold})
   samples={k:[] for k in ('auroc','ap','recall','fpr')}
   for rep in range(2000):
    if rep%100==0:guard()
    ix=rng.integers(0,len(y),size=len(y));yy=y[ix]
    if not np.any(yy==0) or not np.any(yy==1):continue
    pp=pred[ix];bb=base[ix];pos=yy==1;neg=yy==0
    samples['auroc'].append(float(roc_auc_score(yy,v[ix])-roc_auc_score(yy,base_score[ix])));samples['ap'].append(float(average_precision_score(yy,v[ix])-average_precision_score(yy,base_score[ix])));samples['recall'].append(float(pp[pos].mean()-bb[pos].mean()));samples['fpr'].append(float(pp[neg].mean()-bb[neg].mean()))
   boot.append({'dataset':ds,'class_name':cl,'arm':a,'paired_vs':'L12','n_images':len(y),'metrics':{k:{'valid_replicates':len(vv),'ci95':np.quantile(vv,[.025,.975]).tolist() if vv else None} for k,vv in samples.items()}})
  sizes=[int(np.prod(assets[ds,r['image']]['size_wh'])) for r in rr];off=np.r_[0,np.cumsum(sizes)];n=int(off[-1])
  with tempfile.TemporaryDirectory(prefix='pixel_work_',dir=out) as td:
   yy=np.memmap(Path(td)/'labels',dtype='bool',mode='w+',shape=(n,));ww=np.memmap(Path(td)/'weights',dtype='float32',mode='w+',shape=(n,));vv=np.memmap(Path(td)/'values',dtype='float64',mode='w+',shape=(n,));regions=0
   for j,r in enumerate(rr):
    guard();gt=be.load_gt(ds,assets[ds,r['image']]);comp,count=label(gt,structure=np.array([[0,1,0],[1,1,1],[0,1,0]],np.int8));regions+=count;sl=slice(off[j],off[j+1]);yy[sl]=gt.ravel();weight=np.zeros(gt.shape,np.float32)
    if count:
     area=np.bincount(comp.ravel());weight[gt]=1/area[comp[gt]]
    ww[sl]=weight.ravel()
   require(regions>0 and regions==base_pixel['regions'],'GT regions')
   for j in range(0,n,1_000_000):ww[j:j+1_000_000]/=regions
   for a in ARMS:
    for j,r in enumerate(rr):
     guard();require(sha(out/r['map'])==r['map_sha256'],'fusion map changed')
     with np.load(out/r['map'],allow_pickle=False) as z:vv[off[j]:off[j+1]]=z[a].ravel()
    guard();result,peak=be.run_pixel(vv,yy,ww,guard,c['ram_bytes_max']);peak_combined=max(peak_combined,peak);pixels.append({'dataset':ds,'class_name':cl,'arm':a,'regions':regions,**result});print('B3 pixel',ds,cl,a,flush=True)
   del yy,ww,vv
  guard()
 dump(out/'b3_image_evaluation.json',{'status':'B3_IMAGE_EVALUATION_COMPLETE_REQUIRES_REVIEW','scope':'historically exposed development data','limitations':c['limitations'],'results':images})
 dump(out/'b3_pixel_evaluation.json',{'status':'B3_PIXEL_EVALUATION_COMPLETE_REQUIRES_REVIEW','scope':'historically exposed development data','method':'exact score ties, float32 region weights; equal four-connected GT regions, AUPRO@0.30','results':pixels})
 dump(out/'b3_image_bootstrap.json',{'seed':20261109,'replicates':2000,'unit':'paired images within class','results':boot})
 with open(out/'b3_paired_changes.csv','x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(paired[0]));w.writeheader();w.writerows(paired)
 guard();require(ch==sha(contract_path) and sha(out/'prediction_seal.json')==c['prediction_seal_sha256'] and sha(out/'test_predictions.json')==ps['test_predictions_sha256'] and sha(B2/'b2_evaluation_seal.json')==c['b2_evaluation_seal_sha256'],'binding changed')
 dump(out/'b3_evaluation_seal.pending.json',{'status':'B3_EVALUATION_COMPLETE_REQUIRES_REVIEW','contract_sha256':ch,'prediction_seal_sha256':sha(out/'prediction_seal.json'),'b2_evaluation_seal_sha256':sha(B2/'b2_evaluation_seal.json'),'files':{n:sha(out/n) for n in ('b3_image_evaluation.json','b3_pixel_evaluation.json','b3_image_bootstrap.json','b3_paired_changes.csv')},'wall_seconds':time.monotonic()-start,'parent_peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'sampled_peak_parent_plus_worker_rss_bytes':peak_combined,'rss_note':'sampled sum may double-count shared pages and miss short peaks','runtime_versions':{'numpy':np.__version__,'scipy':scipy.__version__,'opencv':cv2.__version__,'sklearn':sklearn.__version__}})
 try:
  guard();(out/'b3_evaluation_seal.pending.json').rename(out/'b3_evaluation_seal.json');guard()
 except Exception:
  if (out/'b3_evaluation_seal.json').exists():(out/'b3_evaluation_seal.json').rename(out/'b3_evaluation_seal.budget_failed.json')
  raise
 print('B3_EVALUATION_COMPLETE',flush=True)
if __name__=='__main__':main(sys.argv[1],sys.argv[2])
