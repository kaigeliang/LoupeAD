"""M2 normal-only fixed-K4 calibration interaction; CPU-only, staged and sealed."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='6'
import csv,json,sys,time,resource,shutil,hashlib
from pathlib import Path
import numpy as np,faiss
from scripts.crop_fusion import core
from scripts.cross_layer_audit import b1_score as b1
ROOT=Path(__file__).resolve().parents[2]
RIA=b1.RIA
B2=Path('/data/disk1/home/kgliang033/runs/cross_layer_b2_20261110/attempt01')
A4=Path('/data/disk1/home/kgliang033/runs/cross_layer_evidence_audit_full_20261110/attempt01')
REF=Path('/data/disk1/home/kgliang033/runs/cross_layer_seed_stability_v1/attempt01')
Q=Path('/data/disk1/home/kgliang033/runs/file_level_replacement_v1/attempt02')
sha=b1.sha
CLASSES=[('visa','candle'),('visa','pcb1'),('mvtec_ad','capsule'),('mvtec_ad','carpet')]
LAYERS=(12,9)
def require(v,msg):
 if not v:raise RuntimeError(msg)
def write(path,obj):
 path=Path(path);tmp=path.with_name(path.name+'.pending');require(not path.exists() and not tmp.exists(),'output overwrite');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');os.replace(tmp,path)
def seal(path,obj,guard):
 path=Path(path);tmp=path.with_name(path.name+'.pending');require(not path.exists() and not tmp.exists(),'seal overwrite');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');guard();os.replace(tmp,path)
 try:guard()
 except BaseException:
  os.replace(path,path.with_name(path.name+'.budget_failed'));raise
def minmaps(d,ids):return np.min(np.stack([d[i] for i in ids]),axis=0)
def banks(names):return [(names[i],names[j]) for i in range(4) for j in range(4,12)]
def cross(s0,s1,t0,t1):
 m00=s0-t0;m10=s1-t0;m01=s0-t1;m11=s1-t1
 return {'m00':m00,'m10':m10,'m01':m01,'m11':m11,'d00':s0>t0,'d10':s1>t0,'d01':s0>t1,'d11':s1>t1,'signed_margin_interaction':m11-m10-m01+m00,'decision_interaction':int(s1>t1)-int(s1>t0)-int(s0>t1)+int(s0>t0)}
def selftest():
 a=[np.array([[i+.1,12-i],[4*i,20-i]],dtype=float) for i in range(12)]
 for d in range(4):
  for j in range(4,12):
   idx=[i for i in range(4) if i!=d]+[j];require(np.array_equal(minmaps(a,idx),np.minimum.reduce([a[k] for k in idx])),'min test')
 x=cross(.4,.6,.5,.7);require((x['d00'],x['d10'],x['d01'],x['d11'])==(False,True,False,False) and abs(x['signed_margin_interaction'])<1e-12 and x['decision_interaction']==-1,'cross test');require(float(np.quantile(list(range(20)),.95,method='linear'))==18.05,'q95 test');print('SYNTHETIC_M2_CONTRACT_TEST_PASS',flush=True)
def main(output,contract):
 start=time.monotonic();out=Path(output);cp=Path(contract);c=json.loads(cp.read_text());ch=sha(cp);stage=c['stage'];require(c['execution_permitted'] is True and c['scope']=='M2_NORMAL_ONLY_FILE_K4' and str(out)==c['output_path'] and stage in ('qualification','full'),'authorization');require(c['layers']==[12,9] and c['cpu_threads']==6 and 0<c['max_wall_seconds']<=7200 and c['max_ram_gib']<=16 and c['max_output_gib']<=2,'budget contract')
 def guard():
  require(time.monotonic()-start<c['max_wall_seconds'] and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<c['max_ram_gib']*2**30,'time or RAM budget');require(shutil.disk_usage(out.parent).free>=c['min_free_bytes_during_run'],'free disk stop');
  total=sum(p.stat().st_size for p in out.rglob('*') if p.is_file()) if out.exists() else 0
  if stage=='full':total+=sum(p.stat().st_size for p in Path(c['qualification_path']).rglob('*') if p.is_file())
  require(total<c['max_output_gib']*2**30,'combined output budget')
 require(not out.exists(),'output exists');require(shutil.disk_usage(out.parent).free>=c['min_free_bytes_start'],'insufficient disk headroom')
 for k,h in c['source_sha256'].items():require(sha(ROOT/k)==h,'source SHA '+k)
 require(sha(__file__)==c['script_sha256'] and sha(core.__file__)==c['core_sha256'] and sha(b1.__file__)==c['b1_sha256'],'code SHA')
 bs=b1.read(B2/'prediction_seal.json');require(sha(B2/'prediction_seal.json')==c['b2_seal_sha256'] and sha(B2/'calibration_seal.json')==bs['calibration_seal_sha256'],'B2 seal');cs=b1.read(B2/'calibration_seal.json');require(sha(B2/'calibration_predictions.json')==cs['predictions_sha256'] and sha(B2/'thresholds.json')==cs['thresholds_sha256'],'cal seal')
 a4=b1.read(A4/'extraction_seal.json');rf=b1.read(REF/'extraction_seal.json');require(sha(A4/'extraction_seal.json')==c['a4_seal_sha256'] and sha(A4/'layer_feature_manifest.json')==a4['feature_manifest_sha256'] and sha(REF/'extraction_seal.json')==c['ref_seal_sha256'] and sha(REF/'reference_feature_manifest.json')==rf['manifest_sha256'],'feature extraction seals')
 rs=b1.read(RIA/'seal.json');require(sha(RIA/'seal.json')==c['ria_seal_sha256'] and sha(RIA/'predictions.json')==rs['files']['predictions.json'],'RIA seal')
 if stage=='full':
  qroot=Path(c['qualification_path']);qseal=b1.read(qroot/'qualification_seal.json');qc=b1.read(Path(c['qualification_contract']));require(sha(qroot/'qualification_seal.json')==c['qualification_seal_sha256'] and sha(Path(c['qualification_contract']))==qseal['contract_sha256'] and qseal['status']=='M2_FOUR_CLASS_PARITY_PASS' and qseal['source_sha256']==c['source_sha256'] and qseal['script_sha256']==c['script_sha256'] and qseal['direct_replacement_checks']==16 and qseal['classes']==4 and qseal['queries']==4 and qseal['layers']==[12,9] and all(qc[k]==c[k] for k in ('script_sha256','core_sha256','b1_sha256','ria_seal_sha256','b2_seal_sha256','a4_seal_sha256','ref_seal_sha256','source_sha256')),'qualification identity');require(sha(qroot/'parity.json')==qseal['parity_sha256'],'qualification parity SHA')
  require(c['max_wall_seconds']+qseal['wall_seconds']<=7200,'combined wall budget')
 rows=list(csv.DictReader((ROOT/c['manifest']).open()));require(len(rows)==715 and len({r['view_key'] for r in rows})==715,'manifest');old={(x['dataset'],x['image']):x for x in b1.read(RIA/'predictions.json') if x['role']=='calibration'};bcal={(x['dataset'],x['image']):x for x in b1.read(B2/'calibration_predictions.json')};t0=b1.read(B2/'thresholds.json');require(len(old)==80 and len(bcal)==80,'old calibration')
 for ds,cl in CLASSES:
  subset=[r for r in rows if (r['dataset'],r['class'])==(ds,cl)];cal={r['image_path'] for r in subset if r['role_candidate']=='calibration'};refs={r['image_path'] for r in subset if r['role_candidate'] in ('base_reference','replacement_candidate')};queries={r['image_path'] for r in subset if r['role_candidate']=='normal_query'};require(len(cal)==20 and len(refs)==12 and cal.isdisjoint(refs) and cal.isdisjoint(queries) and refs.isdisjoint(queries),'file role overlap')
 out.mkdir(parents=True);parity=[];allcal=[];thresholds={};searches=0
 for ds,cl in CLASSES:
  guard();sub=[r for r in rows if (r['dataset'],r['class'])==(ds,cl)];refs=[r for r in sub if r['role_candidate'] in ('base_reference','replacement_candidate')];cal=sorted([r for r in sub if r['role_candidate']=='calibration'],key=lambda r:r['image_path']);names=sorted({r['image_path'] for r in refs if r['role_candidate']=='base_reference'})+sorted({r['image_path'] for r in refs if r['role_candidate']=='replacement_candidate'});require(len(refs)==96 and len(names)==12 and len(cal)==20,'class count');bankorder=banks(names);arrays={};idx={}
  for i,name in enumerate(names):
   vv=sorted([r for r in refs if r['image_path']==name],key=lambda r:int(r['angle']));require([int(r['angle']) for r in vv]==list(range(0,360,45)),'angle');arrays[i]={l:[] for l in LAYERS}
   for v in vv:
    guard();require(sha(v['feature_path'])==v['feature_sha256'],'reference SHA');grid=(int(v['grid_h']),int(v['grid_w']))
    with np.load(v['feature_path'],allow_pickle=False) as z:
     require(tuple(z['grid'])==grid,'reference grid')
     for l in LAYERS:
      a=z['L'+str(l)].copy();require(a.dtype==np.float32 and a.shape==(grid[0]*grid[1],384) and np.isfinite(a).all(),'reference tensor');arrays[i][l].append(a)
   idx[i]={l:core.bank(arrays[i][l]) for l in LAYERS}
  direct={}
  if stage=='qualification':
   for l in LAYERS:
    direct[(l,'base')]=core.bank([a for i in range(4) for a in arrays[i][l]])
    for drop,add in ((0,4),(3,11)):direct[(l,drop,add)]=core.bank([a for i in ([j for j in range(4) if j!=drop]+[add]) for a in arrays[i][l]])
  class_records=[]
  for qn,r in enumerate(cal):
   if stage=='qualification' and qn>0:break
   guard();key=(ds,r['image_path']);require(key in old and key in bcal,'cal identity');o=old[key];bp=bcal[key];require(sha(r['feature_path'])==r['feature_sha256'] and bp['feature_sha256']==r['feature_sha256'] and sha(RIA/o['map'])==o['map_sha256'] and sha(B2/bp['map'])==bp['map_sha256'],'cal SHA');grid=(int(r['grid_h']),int(r['grid_w']))
   with np.load(RIA/o['map'],allow_pickle=False) as z:keep=z['keep'].copy()
   with np.load(B2/bp['map'],allow_pickle=False) as z:require(np.array_equal(z['keep'],keep),'cal keep');original={l:z['L'+str(l)].copy() for l in LAYERS}
   with np.load(r['feature_path'],allow_pickle=False) as z:
    require(tuple(z['grid'])==grid and str(z['input_sha256'])==r['preprocessed_input_sha256'],'cal input identity');features={l:z['L'+str(l)].copy() for l in LAYERS}
   require(keep.dtype==np.bool_ and keep.shape==grid and keep.any(),'cal keep grid');record={'dataset':ds,'class_name':cl,'image':r['image_path'],'key':r['view_key'],'feature_sha256':r['feature_sha256'],'ria_map_sha256':o['map_sha256'],'b2_map_sha256':bp['map_sha256'],'layers':{}}
   for l in LAYERS:
    f=features[l];require(f.dtype==np.float32 and f.shape==(grid[0]*grid[1],384) and np.isfinite(f).all(),'cal tensor');d=[core.distances(idx[i][l],f,grid,keep) for i in range(12)];searches+=12;base=minmaps(d,range(4));s0=core.top1(base);e=float(np.max(np.abs(base-original[l])));require(e<=2e-5 and abs(s0-bp['scores'][str(l)])<=2e-5 and (s0>t0[ds+'/'+cl][str(l)])==(bp['scores'][str(l)]>t0[ds+'/'+cl][str(l)]),'baseline parity')
    if stage=='qualification':
     full=core.distances(direct[(l,'base')],f,grid,keep);searches+=1;directerr=float(np.max(np.abs(full-base)));require(directerr<=2e-5 and (core.top1(full)>t0[ds+'/'+cl][str(l)])==(s0>t0[ds+'/'+cl][str(l)]),'base direct')
     for drop,add in ((0,4),(3,11)):
      pred=minmaps(d,[i for i in range(4) if i!=drop]+[add]);exact=core.distances(direct[(l,drop,add)],f,grid,keep);searches+=1;err=float(np.max(np.abs(pred-exact)));scoreerr=abs(core.top1(pred)-core.top1(exact));require(err<=2e-5 and scoreerr<=2e-5 and (core.top1(pred)>t0[ds+'/'+cl][str(l)])==(core.top1(exact)>t0[ds+'/'+cl][str(l)]),'replacement direct');parity.append({'dataset':ds,'class_name':cl,'image':r['image_path'],'layer':l,'drop':names[drop],'add':names[add],'baseline_map_error':e,'baseline_score_error':abs(s0-bp['scores'][str(l)]),'direct_base_error':directerr,'replacement_map_error':err,'replacement_score_error':scoreerr})
    scores=[{'drop':names[drop],'add':names[add],'score':core.top1(minmaps(d,[j for j in range(4) if j!=drop]+[add]))} for drop in range(4) for add in range(4,12)];require([(v['drop'],v['add']) for v in scores]==bankorder,'bank order');record['layers'][str(l)]={'base_score':s0,'base_map_max_abs_error':e,'replacement_scores':scores}
   class_records.append(record);allcal.append(record);print('CAL',ds,cl,qn+1,'/',1 if stage=='qualification' else 20,'elapsed',round(time.monotonic()-start,1),flush=True)
  if stage=='full':
   require(len(class_records)==20,'class cal count');write(out/(ds+'_'+cl+'_calibration.json'),class_records)
   for l in LAYERS:
    key=ds+'/'+cl+'/'+str(l);baseq=float(np.quantile([r['layers'][str(l)]['base_score'] for r in class_records],.95,method='linear'));require(abs(baseq-t0[ds+'/'+cl][str(l)])<=2e-5,'base threshold');thresholds[key]={'base_threshold':float(t0[ds+'/'+cl][str(l)]),'replayed_base_threshold':baseq,'banks':[{'drop':drop,'add':add,'threshold':float(np.quantile([r['layers'][str(l)]['replacement_scores'][j]['score'] for r in class_records],.95,method='linear'))} for j,(drop,add) in enumerate(bankorder)]}
  del arrays,idx,direct
 guard();require(sha(cp)==ch and sha(__file__)==c['script_sha256'] and all(sha(ROOT/k)==h for k,h in c['source_sha256'].items()) and sha(RIA/'seal.json')==c['ria_seal_sha256'] and sha(B2/'prediction_seal.json')==c['b2_seal_sha256'] and sha(A4/'extraction_seal.json')==c['a4_seal_sha256'] and sha(REF/'extraction_seal.json')==c['ref_seal_sha256'],'identity changed')
 if stage=='qualification':
  require(len(allcal)==4 and len(parity)==16 and searches==120,'qualification count');write(out/'parity.json',parity);seal(out/'qualification_seal.json',{'status':'M2_FOUR_CLASS_PARITY_PASS','contract_sha256':ch,'script_sha256':sha(__file__),'source_sha256':c['source_sha256'],'classes':4,'queries':4,'layers':[12,9],'source_searches':96,'direct_searches':24,'direct_replacement_checks':16,'parity_sha256':sha(out/'parity.json'),'max_replacement_map_error':max(v['replacement_map_error'] for v in parity),'max_base_map_error':max(v['baseline_map_error'] for v in parity),'wall_seconds':time.monotonic()-start,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},guard);print('M2_FOUR_CLASS_PARITY_PASS',flush=True);return
 require(len(allcal)==80 and len(thresholds)==8 and searches==1920,'full cal count');write(out/'thresholds.json',thresholds);calfiles=[out/(ds+'_'+cl+'_calibration.json') for ds,cl in CLASSES];seal(out/'calibration_seal.json',{'status':'ALL_REPLACEMENT_CALIBRATION_THRESHOLDS_SEALED_BEFORE_QUERY_JOIN','contract_sha256':ch,'calibration_files':{p.name:sha(p) for p in calfiles},'thresholds_sha256':sha(out/'thresholds.json'),'calibration_images':80,'replacement_calibration_scores':5120,'replacement_thresholds':256,'source_searches':searches},guard);calhash=sha(out/'calibration_seal.json');guard()
 # The sealed historical query scores are first opened only after calibration seal.
 qseal=b1.read(Q/'execution_seal.json');require(sha(Q/'execution_seal.json')==c['query_seal_sha256'] and sha(Q/'file_replacement_records.json')==qseal['records_sha256'],'query seal');query=b1.read(Q/'file_replacement_records.json');expected_query={(r['dataset'],r['class'],r['image_path'],l) for r in rows if r['role_candidate']=='normal_query' for l in LAYERS};actual_query=[(r['dataset'],r['class_name'],r['image'],r['layer']) for r in query];require(len(query)==502 and len(expected_query)==502 and len(set(actual_query))==502 and set(actual_query)==expected_query,'normal query identity and coverage');results=[]
 for r in query:
  ds,cl,img,l=r['dataset'],r['class_name'],r['image'],r['layer'];th=thresholds[ds+'/'+cl+'/'+str(l)];require(r['threshold']==th['base_threshold'] and len(r['candidates'])==32,'query threshold/banks');td={(v['drop'],v['add']):v['threshold'] for v in th['banks']};require(len(td)==32 and set(td)=={(v['drop'],v['add']) for v in r['candidates']},'query bank coverage');vals=[]
  for v in r['candidates']:
   s0=r['baseline_score'];s1=v['score'];tb=td[(v['drop'],v['add'])];x=cross(s0,s1,r['threshold'],tb);require(x['d10']!=x['d00'] if v['flip'] else x['d10']==x['d00'],'old fixed threshold flip');require(abs(x['signed_margin_interaction'])<1e-12,'margin identity');vals.append({'drop':v['drop'],'add':v['add'],'s1':s1,'t1':tb,'delta_score':s1-s0,'delta_threshold':tb-r['threshold'],**x,'near_threshold_2e5':any(abs(a-b)<=2e-5 for a in (s0,s1) for b in (r['threshold'],tb))})
  results.append({'dataset':ds,'class_name':cl,'image':img,'layer':l,'s0':r['baseline_score'],'t0':r['threshold'],'cells':vals})
 require(len(results)==502 and sum(len(r['cells']) for r in results)==16064,'interaction count');guard();require(sha(out/'calibration_seal.json')==calhash and sha(out/'thresholds.json')==b1.read(out/'calibration_seal.json')['thresholds_sha256'] and all(sha(out/n)==h for n,h in b1.read(out/'calibration_seal.json')['calibration_files'].items()),'calibration seal changed');write(out/'interaction_records.json',results);guard();require(sha(cp)==ch and sha(__file__)==c['script_sha256'] and sha(core.__file__)==c['core_sha256'] and sha(b1.__file__)==c['b1_sha256'] and all(sha(ROOT/k)==h for k,h in c['source_sha256'].items()) and sha(RIA/'seal.json')==c['ria_seal_sha256'] and sha(RIA/'predictions.json')==rs['files']['predictions.json'] and sha(B2/'prediction_seal.json')==c['b2_seal_sha256'] and sha(B2/'calibration_seal.json')==bs['calibration_seal_sha256'] and sha(B2/'calibration_predictions.json')==cs['predictions_sha256'] and sha(B2/'thresholds.json')==cs['thresholds_sha256'] and sha(A4/'extraction_seal.json')==c['a4_seal_sha256'] and sha(REF/'extraction_seal.json')==c['ref_seal_sha256'] and sha(Q/'execution_seal.json')==c['query_seal_sha256'] and sha(Q/'file_replacement_records.json')==qseal['records_sha256'] and sha(out/'calibration_seal.json')==calhash and sha(out/'thresholds.json')==b1.read(out/'calibration_seal.json')['thresholds_sha256'] and all(sha(out/n)==h for n,h in b1.read(out/'calibration_seal.json')['calibration_files'].items()),'final identity');seal(out/'execution_seal.json',{'status':'M2_INTERACTION_COMPLETE_REQUIRES_REVIEW','contract_sha256':ch,'calibration_seal_sha256':calhash,'interaction_sha256':sha(out/'interaction_records.json'),'query_seal_sha256':sha(Q/'execution_seal.json'),'calibration_images':80,'query_images':251,'layer_records':502,'paired_replacement_cells':16064,'searches':searches,'wall_seconds':time.monotonic()-start,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'cpu_threads':6,'gpu_calls':0,'encoder_calls':0,'gt_reads':0,'versions':{'numpy':np.__version__,'faiss':faiss.__version__}},guard);print('M2_INTERACTION_COMPLETE',flush=True)
if __name__=='__main__':
 if len(sys.argv)==2 and sys.argv[1]=='--self-test':selftest()
 else:main(sys.argv[1],sys.argv[2])
