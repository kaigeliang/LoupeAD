"""B3 fixed calibration-ECDF equal-weight fusion; never reads GT masks."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='6'
import hashlib,json,resource,sys,time
from pathlib import Path
import numpy as np
from scripts.cross_layer_audit import b2_score as b2
B1=b2.B1
B2=Path('/data/disk1/home/kgliang033/runs/cross_layer_b2_20261110/attempt01')
A4=b2.A4;LAYERS=(3,6,9,12);ARMS=('L12_L9','L12_L6_L3')
sha=b2.sha;read=b2.read;dump=b2.dump;require=b2.require

def fuse(z,hw,banks):
 ranks={}
 for l in LAYERS:
  pixels=b2.render(z[f'L{l}'],hw)
  ranks[l]=np.searchsorted(banks[l],pixels,side='right')/len(banks[l])
 return {'L12_L9':np.asarray((ranks[12]+ranks[9])/2,dtype='<f4'), 'L12_L6_L3':np.asarray((ranks[12]+ranks[6]+ranks[3])/3,dtype='<f4')}

def main(out,contract_path):
 out=Path(out);contract_path=Path(contract_path);c=read(contract_path);ch=sha(contract_path);start=time.monotonic();written=0
 require(c.get('status')=='B3_SCORE_CONTRACT_FROZEN' and c.get('execution_permitted') is True and c.get('output_path')==str(out),'authorization')
 require(c.get('layers')==list(LAYERS) and c.get('arms')==list(ARMS),'frozen scope')
 require(c.get('semantics')=={'rank':'per-class layer empirical CDF over all normal calibration pixels, pixel-weighted','ties':'right-inclusive','calibration_self_included':True,'fusion':'equal weights after ECDF','storage':'little-endian float32 after float64 averaging','fusion_image_score':'mean top 1 percent of full-resolution fusion pixels','baseline':'original L12 native top1 percent with B2 L12 q95','threshold':'per-class arm linear q95 of same 20 calibration images'},'frozen scientific semantics')
 require(0<c['wall_seconds_max']<=7200 and 0<c['ram_bytes_max']<=17179869184 and 0<c['output_bytes_max']<=12884901888,'resource contract')
 def guard():require(time.monotonic()-start<c['wall_seconds_max'] and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<c['ram_bytes_max'] and written<c['output_bytes_max'],'resource budget')
 guard();require(sha(__file__)==c['scorer_sha256'] and sha(b2.__file__)==c['b2_score_sha256'] and sha(b2.core.__file__)==c['core_sha256'],'source hash')
 require(sha(A4)==c['manifest_sha256'] and sha(B1/'prediction_seal.json')==c['b1_prediction_seal_sha256'] and sha(B2/'prediction_seal.json')==c['b2_prediction_seal_sha256'] and sha(B2/'b2_evaluation_seal.json')==c['b2_evaluation_seal_sha256'],'sealed upstream')
 bs=read(B2/'prediction_seal.json');es=read(B2/'b2_evaluation_seal.json');require(es['status']=='B2_EVALUATION_COMPLETE_REQUIRES_REVIEW' and es['prediction_seal_sha256']==sha(B2/'prediction_seal.json') and bs['test_count']==379,'B2 seal')
 for n,h in es['files'].items():require(sha(B2/n)==h,'B2 evaluation file')
 require(sha(B2/'test_predictions.json')==bs['test_predictions_sha256'] and sha(B2/'calibration_seal.json')==bs['calibration_seal_sha256'],'B2 prediction file')
 cs=read(B2/'calibration_seal.json');require(sha(B2/'calibration_predictions.json')==cs['predictions_sha256'] and sha(B2/'thresholds.json')==cs['thresholds_sha256'] and cs['count']==80,'B2 calibration seal')
 manifest=read(A4)['records'];views={r['view']['key']:r['view'] for r in manifest};cal=read(B2/'calibration_predictions.json');tests=read(B2/'test_predictions.json');require(len(views)==587 and len(cal)==80 and len(tests)==379,'coverage')
 classes=sorted({(r['dataset'],r['class_name']) for r in cal});require(len(classes)==4,'classes')
 for role,rows in [('calibration',cal),('test',tests)]:
  expected={v['key'] for v in views.values() if v['role']==role};require(len(rows)==len(expected) and {r['key'] for r in rows}==expected,'role identity set')
  for r in rows:
   v=views[r['key']];require((r['dataset'],r['class_name'],r['image'])==(v['dataset'],v['class_name'],v['image']),'role metadata')
   if role=='test':require(r['size_wh']==v['size_wh'],'test geometry')
 require(not out.exists(),'output already exists');out.mkdir(parents=True);(out/'banks').mkdir();(out/'calibration').mkdir();(out/'maps').mkdir()
 bank_records=[];cal_records=[];thresholds={}
 for ds,cl in classes:
  rr=[r for r in cal if (r['dataset'],r['class_name'])==(ds,cl)];require(len(rr)==20 and len({r['image'] for r in rr})==20,'normal calibration scope')
  for l in LAYERS:
   pieces=[]
   for r in rr:
    guard();require(sha(B2/r['map'])==r['map_sha256'],'cal input hash');v=views[r['key']]
    with np.load(B2/r['map'],allow_pickle=False) as z:pieces.append(b2.render(z[f'L{l}'],v['size_wh'][::-1]).ravel())
   bank=np.concatenate(pieces);del pieces;bank.sort();require(np.isfinite(bank).all() and len(bank)>0,'CDF bank')
   name=f'{ds}_{cl}_L{l}.npy';np.save(out/'banks'/name,bank,allow_pickle=False);written+=(out/'banks'/name).stat().st_size;guard()
   bank_records.append({'dataset':ds,'class_name':cl,'layer':l,'path':'banks/'+name,'sha256':sha(out/'banks'/name),'pixels':int(len(bank)),'dtype':'float64'});del bank
  banks={l:np.load(out/next(x['path'] for x in bank_records if (x['dataset'],x['class_name'],x['layer'])==(ds,cl,l)),mmap_mode='r') for l in LAYERS}
  for r in rr:
   guard();v=views[r['key']];require(sha(B2/r['map'])==r['map_sha256'],'cal map changed')
   with np.load(B2/r['map'],allow_pickle=False) as z:maps=fuse(z,v['size_wh'][::-1],banks)
   name=r['key']+'.npz';p=out/'calibration'/name;np.savez_compressed(p,**maps);written+=p.stat().st_size;guard()
   cal_records.append({'dataset':ds,'class_name':cl,'image':r['image'],'key':r['key'],'map':'calibration/'+name,'map_sha256':sha(p),'scores':{a:b2.core.top1(maps[a]) for a in ARMS},'source_map_sha256':r['map_sha256']})
  q=[x for x in cal_records if (x['dataset'],x['class_name'])==(ds,cl)];thresholds[ds+'/'+cl]={a:float(np.quantile([r['scores'][a] for r in q],.95,method='linear')) for a in ARMS};del banks
  print('B3 calibration prepared',ds,cl,flush=True)
 require(len(cal_records)==80 and len(bank_records)==16,'calibration count')
 dump(out/'rank_banks.json',bank_records);dump(out/'calibration_predictions.json',cal_records);dump(out/'thresholds.json',thresholds)
 written+=sum((out/n).stat().st_size for n in ('rank_banks.json','calibration_predictions.json','thresholds.json'));guard()
 dump(out/'calibration_seal.json',{'status':'B3_CALIBRATION_SEALED_BEFORE_B3_TEST','contract_sha256':ch,'banks_sha256':sha(out/'rank_banks.json'),'calibration_predictions_sha256':sha(out/'calibration_predictions.json'),'thresholds_sha256':sha(out/'thresholds.json'),'calibration_count':80,'bank_count':16});written+=(out/'calibration_seal.json').stat().st_size;guard()
 cseal_hash=sha(out/'calibration_seal.json');cs=read(out/'calibration_seal.json');require(cs['contract_sha256']==ch and sha(out/'rank_banks.json')==cs['banks_sha256'] and sha(out/'calibration_predictions.json')==cs['calibration_predictions_sha256'] and sha(out/'thresholds.json')==cs['thresholds_sha256'],'calibration seal')
 for r in bank_records:guard();require(sha(out/r['path'])==r['sha256'],'bank SHA')
 for r in cal_records:guard();require(sha(out/r['map'])==r['map_sha256'],'calibration SHA')
 output=[]
 for ds,cl in classes:
  banks={l:np.load(out/next(x['path'] for x in bank_records if (x['dataset'],x['class_name'],x['layer'])==(ds,cl,l)),mmap_mode='r') for l in LAYERS}
  for r in (r for r in tests if (r['dataset'],r['class_name'])==(ds,cl)):
   guard();require(sha(B1/r['b1_map'])==r['b1_map_sha256'],'B1 native map')
   with np.load(B1/r['b1_map'],allow_pickle=False) as z:
    for l in LAYERS:require(b2.map_hash(b2.render(z[f'L{l}'],r['size_wh'][::-1]))==r['rendered_map_sha256_le_float64'][str(l)],'B2 map digest')
    maps=fuse(z,r['size_wh'][::-1],banks)
   name=r['key']+'.npz';p=out/'maps'/name;np.savez_compressed(p,**maps);written+=p.stat().st_size;guard()
   output.append({'dataset':ds,'class_name':cl,'image':r['image'],'key':r['key'],'size_wh':r['size_wh'],'map':'maps/'+name,'map_sha256':sha(p),'scores':{'L12':r['scores']['12'],**{a:b2.core.top1(maps[a]) for a in ARMS}},'source_b1_sha256':r['b1_map_sha256']})
   if len(output)%25==0:print('B3 test maps',len(output),flush=True)
  del banks
 require(len(output)==379 and len({(r['dataset'],r['image']) for r in output})==379,'test count')
 dump(out/'test_predictions.json',output);written+=(out/'test_predictions.json').stat().st_size;guard()
 require(ch==sha(contract_path) and sha(__file__)==c['scorer_sha256'] and sha(A4)==c['manifest_sha256'] and sha(B1/'prediction_seal.json')==c['b1_prediction_seal_sha256'] and sha(B2/'prediction_seal.json')==c['b2_prediction_seal_sha256'] and sha(B2/'b2_evaluation_seal.json')==c['b2_evaluation_seal_sha256'],'source changed')
 require(sha(out/'calibration_seal.json')==cseal_hash and sha(out/'rank_banks.json')==cs['banks_sha256'] and sha(out/'calibration_predictions.json')==cs['calibration_predictions_sha256'] and sha(out/'thresholds.json')==cs['thresholds_sha256'],'calibration changed')
 for r in bank_records+cal_records+output:guard();require(sha(out/r['path' if 'path' in r else 'map'])==r['sha256' if 'path' in r else 'map_sha256'],'output artifact changed')
 dump(out/'prediction_seal.pending.json',{'status':'B3_PREDICTIONS_SEALED_BEFORE_B3_GT_EVALUATION','contract_sha256':ch,'calibration_seal_sha256':sha(out/'calibration_seal.json'),'test_predictions_sha256':sha(out/'test_predictions.json'),'count':379,'wall_seconds':time.monotonic()-start,'parent_peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'output_bytes':written,'encoder_forwards':0,'gpu_calls':0,'gt_decodes':0})
 try:
  written+=(out/'prediction_seal.pending.json').stat().st_size;guard();(out/'prediction_seal.pending.json').rename(out/'prediction_seal.json');guard()
 except Exception:
  if (out/'prediction_seal.json').exists():(out/'prediction_seal.json').rename(out/'prediction_seal.budget_failed.json')
  raise
 print('B3_PREDICTIONS_SEALED',flush=True)
if __name__=='__main__':main(sys.argv[1],sys.argv[2])
