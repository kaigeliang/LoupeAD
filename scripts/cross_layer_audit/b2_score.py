"""B2 CPU-only calibration and immutable map digest sealing; never reads GT."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='6'
import hashlib,json,resource,sys,time
from pathlib import Path
import cv2,faiss,numpy as np,scipy
from scipy.ndimage import gaussian_filter
from scripts.crop_fusion import core
from scripts.cross_layer_audit import b1_score

A4=b1_score.MANIFEST; RIA=b1_score.RIA
B1=Path('/data/disk1/home/kgliang033/runs/cross_layer_b1_20261110/attempt01')
OLD=Path('/data/disk1/home/kgliang033/runs/crop_fusion_pilot_v1_20261104/attempt03')
LAYERS=(3,6,9,12)
sha=b1_score.sha; read=b1_score.read; dump=b1_score.dump

def require(ok,msg):
 if not ok:raise RuntimeError(msg)
def render(d,hw):return np.ascontiguousarray(gaussian_filter(core.whole_map(d,hw),4),dtype='<f8')
def map_hash(m):return hashlib.sha256(m.tobytes(order='C')).hexdigest()
def main(out,contract_path):
 out=Path(out);contract_path=Path(contract_path);ch=sha(contract_path);c=read(contract_path);start=time.monotonic();written=0
 require(c.get('status')=='B2_SCORE_CONTRACT_FROZEN' and c.get('execution_permitted') is True and str(out)==c.get('output_path'),'authorization/output')
 require(c.get('layers')==list(LAYERS),'layer scope')
 require(0<c['wall_seconds_max']<=7200 and 0<c['ram_bytes_max']<=17179869184 and 0<c['output_bytes_max']<=2147483648,'invalid budget')
 def guard():
  require(time.monotonic()-start<c['wall_seconds_max'] and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<c['ram_bytes_max'] and written<c['output_bytes_max'],'resource budget')
 guard()
 require(sha(__file__)==c['scorer_sha256'] and sha(core.__file__)==c['core_sha256'] and sha(b1_score.__file__)==c['b1_score_sha256'],'source hash')
 require(sha(A4)==c['manifest_sha256'] and sha(B1/'prediction_seal.json')==c['b1_prediction_seal_sha256'] and sha(B1/'b1_evaluation_seal.json')==c['b1_evaluation_seal_sha256'],'frozen B1 identity')
 a4seal=read(A4.parent/'extraction_seal.json');require(sha(A4.parent/'extraction_seal.json')==c['a4_seal_sha256'] and a4seal['feature_manifest_sha256']==sha(A4),'A4 extraction seal')
 bseal=read(B1/'prediction_seal.json');require(bseal['status']=='PREDICTIONS_SEALED_BEFORE_GT' and sha(B1/'predictions.json')==bseal['predictions_sha256'],'B1 seal')
 beval=read(B1/'b1_evaluation_seal.json');require(beval['status']=='B1_EVALUATION_COMPLETE_REQUIRES_REVIEW' and beval['prediction_seal_sha256']==sha(B1/'prediction_seal.json'),'B1 evaluation binding')
 for n,h in beval['files'].items():require(sha(B1/n)==h,'B1 evaluation seal')
 require(sha(RIA/'seal.json')==c['ria_seal_sha256'] and sha(OLD/'score_seal.json')==c['old_score_seal_sha256'],'baseline seal')
 for n,h in read(RIA/'seal.json')['files'].items():require(sha(RIA/n)==h,'RIA file')
 for n,h in read(OLD/'score_seal.json')['files'].items():require(sha(OLD/n)==h,'historical file')
 manifest=read(A4)['records'];require(len(manifest)==587 and len({x['view']['key'] for x in manifest})==587,'manifest coverage')
 old={(r['dataset'],r['image'],r['role']):r for r in read(RIA/'predictions.json')};test={(r['dataset'],r['image']):r for r in read(B1/'predictions.json')};om={(r['dataset'],r['image']):r for r in read(OLD/'maps.json')}
 require(len(test)==379 and len(om)>=379,'test coverage')
 require(not out.exists(),'output exists');out.mkdir(parents=True);(out/'calibration').mkdir()
 cal=[];thresholds={};classes=sorted({(x['view']['dataset'],x['view']['class_name']) for x in manifest})
 for ds,cl in classes:
  refs=sorted([x for x in manifest if x['view']['role']=='reference' and (x['view']['dataset'],x['view']['class_name'])==(ds,cl)],key=lambda x:(x['view']['image'],x['view']['angle']))
  require(len(refs)==32 and len({x['view']['image'] for x in refs})==4,'reference identity')
  for source in {x['view']['image'] for x in refs}:require(sorted(x['view']['angle'] for x in refs if x['view']['image']==source)==list(range(0,360,45)),'reference rotations')
  banks={l:[] for l in LAYERS}
  for x in refs:
   guard();require(sha(x['path'])==x['feature_sha256'],'reference sha')
   with np.load(x['path'],allow_pickle=False) as z:
    for l in LAYERS:
     a=z[f'L{l}'].copy();b1_score.check_features(a,x['view']['grid']);banks[l].append(a)
  indexes={l:core.bank(banks[l]) for l in LAYERS};del banks;guard()
  queries=[x for x in manifest if x['view']['role']=='calibration' and (x['view']['dataset'],x['view']['class_name'])==(ds,cl)];require(len(queries)==20,'calibration count')
  for x in queries:
   guard();v=x['view'];r=old[ds,v['image'],'calibration'];require(sha(x['path'])==x['feature_sha256'] and sha(RIA/r['map'])==r['map_sha256'],'calibration identity')
   with np.load(RIA/r['map'],allow_pickle=False) as z:keep=z['keep'].copy();baseline=z['full'].copy()
   with np.load(x['path'],allow_pickle=False) as z:
    require(list(z['grid'])==v['grid'] and str(z['input_sha256'])==v['input_sha256'],'calibration grid')
    d={}
    for l in LAYERS:
     a=z[f'L{l}'];b1_score.check_features(a,v['grid']);d[f'L{l}']=core.distances(indexes[l],a,tuple(v['grid']),keep)
   require(np.array_equal(d['L12'],baseline) and core.top1(d['L12'])==r['scores'][0],'calibration L12 parity')
   path=out/'calibration'/(v['key']+'.npz');np.savez_compressed(path,keep=keep,**d);written+=path.stat().st_size;guard()
   cal.append({'dataset':ds,'class_name':cl,'image':v['image'],'key':v['key'],'map':str(path.relative_to(out)),'map_sha256':sha(path),'scores':{str(l):core.top1(d[f'L{l}']) for l in LAYERS},'feature_sha256':x['feature_sha256']})
  cc=[r for r in cal if (r['dataset'],r['class_name'])==(ds,cl)]
  thresholds[ds+'/'+cl]={str(l):float(np.quantile([r['scores'][str(l)] for r in cc],.95,method='linear')) for l in LAYERS}
  oldth=read(RIA/'thresholds.json')[ds+'/'+cl]['thresholds'][0];require(thresholds[ds+'/'+cl]['12']==oldth,'L12 calibration threshold mismatch')
  del indexes;print('calibration sealed preparation',ds,cl,flush=True)
 require(len(cal)==80,'calibration total')
 dump(out/'calibration_predictions.json',cal);dump(out/'thresholds.json',thresholds)
 written+=sum((out/n).stat().st_size for n in ('calibration_predictions.json','thresholds.json'));guard()
 dump(out/'calibration_seal.json',{'status':'B2_CALIBRATION_SEALED_BEFORE_B2_TEST_MAPS','contract_sha256':ch,'predictions_sha256':sha(out/'calibration_predictions.json'),'thresholds_sha256':sha(out/'thresholds.json'),'count':80});written+=(out/'calibration_seal.json').stat().st_size;guard()
 cs=read(out/'calibration_seal.json');require(cs['status']=='B2_CALIBRATION_SEALED_BEFORE_B2_TEST_MAPS' and cs['contract_sha256']==ch and cs['count']==80 and sha(out/'calibration_predictions.json')==cs['predictions_sha256'] and sha(out/'thresholds.json')==cs['thresholds_sha256'],'calibration seal')
 for r in read(out/'calibration_predictions.json'):require(sha(out/r['map'])==r['map_sha256'],'calibration map hash')
 records=[]
 for x in (x for x in manifest if x['view']['role']=='test'):
  guard();v=x['view'];r=test[v['dataset'],v['image']];require(sha(B1/r['map'])==r['map_sha256'],'B1 map sha')
  baseline=om[v['dataset'],v['image']];require(sha(OLD/baseline['path'])==baseline['sha256'],'old pixel map sha')
  with np.load(B1/r['map'],allow_pickle=False) as z:
   scores={str(l):core.top1(z[f'L{l}']) for l in LAYERS}; hashes={};hw=v['size_wh'][::-1]
   for l in LAYERS:
    m=render(z[f'L{l}'],hw);hashes[str(l)]=map_hash(m)
    if l==12:
     with np.load(OLD/baseline['path'],allow_pickle=False) as orig:require(np.array_equal(m,orig['AD_official']),'L12 rendered map parity')
  records.append({'dataset':v['dataset'],'class_name':v['class_name'],'image':v['image'],'key':v['key'],'grid':v['grid'],'size_wh':v['size_wh'],'b1_map':r['map'],'b1_map_sha256':r['map_sha256'],'scores':scores,'rendered_map_sha256_le_float64':hashes})
  if len(records)%25==0:print('test maps hashed',len(records),flush=True)
 require(len(records)==379 and len({(r['dataset'],r['image']) for r in records})==379,'test count')
 dump(out/'test_predictions.json',records);written+=(out/'test_predictions.json').stat().st_size;guard()
 require(ch==sha(contract_path) and sha(__file__)==c['scorer_sha256'] and sha(A4)==c['manifest_sha256'] and sha(B1/'prediction_seal.json')==c['b1_prediction_seal_sha256'],'source changed')
 dump(out/'prediction_seal.pending.json',{'status':'B2_PREDICTIONS_SEALED_BEFORE_B2_GT_EVALUATION','contract_sha256':ch,'calibration_seal_sha256':sha(out/'calibration_seal.json'),'test_predictions_sha256':sha(out/'test_predictions.json'),'test_count':379,'wall_seconds':time.monotonic()-start,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'map_encoding':'Gaussian sigma 4 of cv2 linear upsample, little-endian float64 C bytes; shape from size_wh','runtime_versions':{'numpy':np.__version__,'opencv':cv2.__version__,'scipy':scipy.__version__,'faiss':faiss.__version__},'encoder_forwards':0,'gpu_calls':0,'gt_decodes':0})
 try:
  written+=(out/'prediction_seal.pending.json').stat().st_size;guard();(out/'prediction_seal.pending.json').rename(out/'prediction_seal.json');guard()
 except Exception:
  if (out/'prediction_seal.json').exists():(out/'prediction_seal.json').rename(out/'prediction_seal.budget_failed.json')
  raise
 print('B2_PREDICTIONS_SEALED',flush=True)
if __name__=='__main__':main(sys.argv[1],sys.argv[2])
