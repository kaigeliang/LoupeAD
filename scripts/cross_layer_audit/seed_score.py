"""CPU-only fixed seed1/2 scoring. Seal all calibration before test scoring."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='6'
import json,resource,time,sys
from pathlib import Path
import numpy as np,faiss
from scripts.crop_fusion import core
from scripts.cross_layer_audit import b1_score as b1
A4=b1.MANIFEST;RIA=b1.RIA
REF=Path('/data/disk1/home/kgliang033/runs/cross_layer_seed_stability_v1/attempt01')
B2=Path('/data/disk1/home/kgliang033/runs/cross_layer_b2_20261110/attempt01')
ROOT=Path(__file__).resolve().parents[2]
sha=b1.sha;read=b1.read;dump=b1.dump

def require(x,m):
 if not x:raise RuntimeError(m)
def check_features(a,grid,keep=None):
 require(a.dtype==np.float32 and a.shape==(int(np.prod(grid)),384) and np.isfinite(a).all(),'feature shape/dtype/finite')
 if keep is not None:
  require(keep.dtype==np.bool_ and keep.shape==tuple(grid) and keep.any(),'invalid or empty keep');a=a[keep.ravel()]
 require(np.all(np.linalg.norm(a,axis=1)>0),'zero feature norm')

def main(out,contract):
 start=time.monotonic();out=Path(out);contract=Path(contract);c=read(contract);ch=sha(contract)
 require(c.get('status')=='SEED_SCORE_AUTHORIZED' and c.get('execution_permitted') is True and str(out)==c.get('output_path'),'authorization')
 require(c['seeds']==[1,2] and c['layers']==[9,12] and 0<c['max_seconds']<=7200 and 0<c['max_ram_gib']<=16 and 0<c['max_disk_gib']<=2,'scope/budget')
 def guard():
  require(time.monotonic()-start<c['max_seconds'] and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<c['max_ram_gib']*2**30,'time/RAM')
  if out.exists():require(sum(p.stat().st_size for p in out.rglob('*') if p.is_file())<c['max_disk_gib']*2**30,'disk')
 require(sha(__file__)==c['scorer_sha256'] and sha(core.__file__)==c['core_sha256'] and sha(b1.__file__)==c['b1_scorer_sha256'],'source identity')
 require(sha(A4)==c['a4_manifest_sha256'] and sha(A4.parent/'extraction_seal.json')==c['a4_seal_sha256'] and read(A4.parent/'extraction_seal.json')['feature_manifest_sha256']==sha(A4) and sha(REF/'extraction_seal.json')==c['reference_seal_sha256'] and sha(RIA/'seal.json')==c['ria_seal_sha256'] and sha(B2/'prediction_seal.json')==c['b2_prediction_seal_sha256'],'input seal identity')
 a=read(A4)['records'];refseal=read(REF/'extraction_seal.json');require(refseal['status']=='REFERENCE_EXTRACTION_REQUIRES_INDEPENDENT_AUDIT' and refseal['forward_calls']==260 and sha(REF/'ledger.json')==refseal['ledger_sha256'] and sha(REF/'reference_feature_manifest.json')==refseal['manifest_sha256'] and sha(REF/'qualification_seal.json')==refseal['qualification_seal_sha256'],'reference seal')
 refs=read(REF/'reference_feature_manifest.json')['records'];require(len(refs)==256 and len({r['view']['key'] for r in refs})==256,'reference manifest')
 pre=read(ROOT/'research/outputs/cross_layer_seed_stability_v1/reference_preflight.json');require(sha(ROOT/'research/outputs/cross_layer_seed_stability_v1/reference_preflight.json')==c['preflight_sha256'],'preflight SHA');expected={r['key']:r for r in pre['views']}
 ledger=read(REF/'ledger.json');require(ledger['identity']==c['extraction_contract_sha256'] and len(ledger['rows'])==260 and all(r['status']=='COMMITTED' for r in ledger['rows']),'ledger')
 committed={r['key']:r['sha256'] for r in ledger['rows']};require({r['view']['key'] for r in refs}==set(expected),'reference key set')
 for r in refs:
  v=r['view'];require(v==expected[v['key']] and committed.get(v['key'])==r['feature_sha256'] and r['path']==str(REF/(v['key']+'.npz')),'reference binding')
 prior=read(RIA/'seal.json');require(prior['status']=='PREDICTIONS_SEALED','RIA seal')
 for n,h in prior['files'].items():require(sha(RIA/n)==h,'RIA bound file')
 old={(r['dataset'],r['image'],r['role']):r for r in read(RIA/'predictions.json')};classes=sorted({(r['view']['dataset'],r['view']['class_name']) for r in refs});require(len(classes)==4,'classes')
 # Four class seed0 normal-calibration checks against frozen B2 before new scoring.
 b2seal=read(B2/'prediction_seal.json');require(sha(B2/'calibration_seal.json')==b2seal['calibration_seal_sha256'],'B2 calibration seal');b2cs=read(B2/'calibration_seal.json');require(sha(B2/'calibration_predictions.json')==b2cs['predictions_sha256'],'B2 cal records');b2cal=read(B2/'calibration_predictions.json');seed0_parity=[]
 for ds,cl in classes:
  srefs=sorted((r for r in a if (r['view']['role'],r['view']['dataset'],r['view']['class_name'])==('reference',ds,cl)),key=lambda r:(r['view']['image'],r['view']['angle']));require(len(srefs)==32 and len({r['view']['image'] for r in srefs})==4,'seed0 ref')
  aa={9:[],12:[]}
  for r in srefs:
   guard();require(sha(r['path'])==r['feature_sha256'],'seed0 reference SHA')
   with np.load(r['path'],allow_pickle=False) as z:
    for l in (9,12):
     f=z['L'+str(l)].copy();check_features(f,r['view']['grid']);aa[l].append(f)
  si={l:core.bank(aa[l]) for l in (9,12)};del aa
  q=next(r for r in a if (r['view']['role'],r['view']['dataset'],r['view']['class_name'])==('calibration',ds,cl));v=q['view'];o=old[ds,v['image'],'calibration'];b=next(r for r in b2cal if (r['dataset'],r['image'])==(ds,v['image']));require(sha(q['path'])==q['feature_sha256'] and sha(RIA/o['map'])==o['map_sha256'] and sha(B2/b['map'])==b['map_sha256'],'seed0 cal identity')
  with np.load(RIA/o['map'],allow_pickle=False) as z:keep=z['keep'].copy()
  with np.load(q['path'],allow_pickle=False) as z,np.load(B2/b['map'],allow_pickle=False) as prior_map:
   for l in (9,12):
    f=z['L'+str(l)];check_features(f,v['grid'],keep);d=core.distances(si[l],f,tuple(v['grid']),keep);require(np.array_equal(d,prior_map['L'+str(l)]) and core.top1(d)==b['scores'][str(l)],'seed0 map/score parity')
  seed0_parity.append({'dataset':ds,'class_name':cl,'image':v['image'],'l9_l12_map_and_score_error':0.0});del si
 require(not out.exists(),'existing run');out.mkdir(parents=True);(out/'maps').mkdir();cal=[];thresholds={};indexes={}
 # Only normal calibration is scored before the seal; test features stay unopened.
 for seed in (1,2):
  for ds,cl in classes:
   rr=sorted((r for r in refs if (r['view']['seed'],r['view']['dataset'],r['view']['class_name'])==(seed,ds,cl)),key=lambda r:(r['view']['image'],r['view']['angle']))
   require(len(rr)==32 and len({r['view']['image'] for r in rr})==4,'reference bank coverage')
   for im in {r['view']['image'] for r in rr}:require(sorted(r['view']['angle'] for r in rr if r['view']['image']==im)==list(range(0,360,45)),'reference angles')
   arrays={9:[],12:[]}
   for r in rr:
    guard();require(sha(r['path'])==r['feature_sha256'],'reference hash')
    with np.load(r['path'],allow_pickle=False) as z:
     for l in (9,12):
      f=z['L'+str(l)].copy();check_features(f,r['view']['grid']);arrays[l].append(f)
   idx={l:core.bank(arrays[l]) for l in (9,12)};indexes[seed,ds,cl]=idx;del arrays
   queries=[r for r in a if (r['view']['role'],r['view']['dataset'],r['view']['class_name'])==('calibration',ds,cl)];require(len(queries)==20,'cal coverage')
   for r in queries:
    guard();v=r['view'];o=old[ds,v['image'],'calibration'];require(sha(r['path'])==r['feature_sha256'] and sha(RIA/o['map'])==o['map_sha256'],'cal input')
    with np.load(RIA/o['map'],allow_pickle=False) as z:keep=z['keep'].copy()
    with np.load(r['path'],allow_pickle=False) as z:
     d={}
     for l in (9,12):
      f=z['L'+str(l)];check_features(f,v['grid'],keep);d[str(l)]=core.distances(idx[l],f,tuple(v['grid']),keep)
    name=f'{seed}_{v["key"]}.npz';np.savez_compressed(out/'maps'/name,keep=keep,L9=d['9'],L12=d['12']);cal.append({'seed':seed,'dataset':ds,'class_name':cl,'image':v['image'],'key':v['key'],'map':'maps/'+name,'map_sha256':sha(out/'maps'/name),'scores':{str(l):core.top1(d[str(l)]) for l in (9,12)}})
   cc=[r for r in cal if (r['seed'],r['dataset'],r['class_name'])==(seed,ds,cl)];thresholds[f'{seed}/{ds}/{cl}']={str(l):float(np.quantile([r['scores'][str(l)] for r in cc],.95,method='linear')) for l in (9,12)};print('CAL',seed,ds,cl,flush=True)
 require(len(cal)==160,'cal total');dump(out/'seed0_parity.json',seed0_parity);dump(out/'calibration_predictions.json',cal);dump(out/'thresholds.json',thresholds);dump(out/'calibration_seal.json',{'status':'ALL_SEED_CALIBRATION_SEALED_BEFORE_TEST','contract_sha256':ch,'calibration_sha256':sha(out/'calibration_predictions.json'),'thresholds_sha256':sha(out/'thresholds.json'),'count':160,'seed0_parity_sha256':sha(out/'seed0_parity.json')})
 cs=read(out/'calibration_seal.json');require(cs['contract_sha256']==ch and sha(out/'thresholds.json')==cs['thresholds_sha256'] and sha(out/'calibration_predictions.json')==cs['calibration_sha256'],'cal seal')
 require(sha(out/'seed0_parity.json')==cs['seed0_parity_sha256'],'seed0 parity seal');cal_seal_hash=sha(out/'calibration_seal.json')
 for r in cal:guard();require(sha(out/r['map'])==r['map_sha256'],'cal map')
 rows=[]
 for seed in (1,2):
  for ds,cl in classes:
   idx=indexes[seed,ds,cl];queries=[r for r in a if (r['view']['role'],r['view']['dataset'],r['view']['class_name'])==('test',ds,cl)]
   for r in queries:
    guard();v=r['view'];o=old[ds,v['image'],'test'];require(sha(r['path'])==r['feature_sha256'] and sha(RIA/o['map'])==o['map_sha256'],'test input')
    with np.load(RIA/o['map'],allow_pickle=False) as z:keep=z['keep'].copy()
    with np.load(r['path'],allow_pickle=False) as z:
     d={}
     for l in (9,12):
      f=z['L'+str(l)];check_features(f,v['grid'],keep);d[str(l)]=core.distances(idx[l],f,tuple(v['grid']),keep)
    name=f'{seed}_{v["key"]}.npz';np.savez_compressed(out/'maps'/name,keep=keep,L9=d['9'],L12=d['12']);rows.append({'seed':seed,'dataset':ds,'class_name':cl,'image':v['image'],'key':v['key'],'grid':v['grid'],'size_wh':v['size_wh'],'map':'maps/'+name,'map_sha256':sha(out/'maps'/name),'scores':{str(l):core.top1(d[str(l)]) for l in (9,12)}})
    if len(rows)%50==0:print('TEST',len(rows),'/758',flush=True)
 require(len(rows)==758 and len({(r['seed'],r['dataset'],r['image']) for r in rows})==758,'test total')
 for r in cal:guard();require(sha(out/r['map'])==r['map_sha256'],'cal map changed')
 require(sha(out/'calibration_seal.json')==cal_seal_hash and sha(out/'calibration_predictions.json')==cs['calibration_sha256'] and sha(out/'thresholds.json')==cs['thresholds_sha256'] and sha(out/'seed0_parity.json')==cs['seed0_parity_sha256'],'cal seal changed')
 for r in rows:guard();require(sha(out/r['map'])==r['map_sha256'],'test map hash')
 dump(out/'test_predictions.json',rows);require(sha(contract)==ch and sha(__file__)==c['scorer_sha256'] and sha(REF/'extraction_seal.json')==c['reference_seal_sha256'] and sha(A4)==c['a4_manifest_sha256'] and sha(A4.parent/'extraction_seal.json')==c['a4_seal_sha256'] and sha(RIA/'seal.json')==c['ria_seal_sha256'] and sha(B2/'prediction_seal.json')==c['b2_prediction_seal_sha256'],'source changed')
 guard();dump(out/'prediction_seal.pending.json',{'status':'SEED_PREDICTIONS_SEALED_BEFORE_GT','contract_sha256':ch,'calibration_seal_sha256':sha(out/'calibration_seal.json'),'test_predictions_sha256':sha(out/'test_predictions.json'),'test_records':758,'encoder_calls':0,'gpu_calls':0,'gt_reads':0,'wall_seconds':time.monotonic()-start,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'runtime_versions':{'numpy':np.__version__,'faiss':faiss.__version__},'cpu_threads':6})
 try:guard();(out/'prediction_seal.pending.json').rename(out/'prediction_seal.json');guard()
 except BaseException:
  if (out/'prediction_seal.json').exists():os.rename(out/'prediction_seal.json',out/'prediction_seal.budget_failed.json')
  raise
 print('SEED_PREDICTIONS_SEALED',flush=True)
if __name__=='__main__':main(sys.argv[1],sys.argv[2])
