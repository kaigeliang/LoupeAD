"""Fixed-K4 file-level replacement on historical normal queries, CPU only."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='6'
import csv,hashlib,json,resource,sys,time,collections
from pathlib import Path
import numpy as np,faiss
from scripts.crop_fusion import core
from scripts.cross_layer_audit import b1_score as b1

ROOT=Path(__file__).resolve().parents[2]
RIA=b1.RIA
B1=Path('/data/disk1/home/kgliang033/runs/cross_layer_b1_20261110/attempt01')
B2=Path('/data/disk1/home/kgliang033/runs/cross_layer_b2_20261110/attempt01')
sha=b1.sha

def must(x,msg):
 if not x: raise RuntimeError(msg)
def save(path,obj):Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def combine(d,ids):return np.min(np.stack([d[i] for i in ids]),axis=0)
def selftest():
 rng=np.random.default_rng(7); src=[rng.random((7,11)) for _ in range(12)]
 for drop in range(4):
  for add in range(4,12):
   ids=[i for i in range(4) if i!=drop]+[add]
   assert np.array_equal(combine(src,ids),np.minimum.reduce([src[i] for i in ids]))
 print('SYNTHETIC_MIN_COMPOSITION_PASS')

def main(out_path,contract_path):
 start=time.monotonic();out=Path(out_path);cp=Path(contract_path);c=json.loads(cp.read_text());ch=sha(cp)
 must(c['execution_permitted'] is True and c['scope']=='FILE_IDENTITY_NORMAL_ONLY_FIXED_K4' and str(out)==c['output_path'],'authorization')
 must(c['stage'] in ('qualification','full'),'stage')
 if c['stage']=='full':
  qr=ROOT/c['qualification_receipt'];q=json.loads(qr.read_text());qc=ROOT/c['qualification_contract'];qcfg=json.loads(qc.read_text());must(sha(qr)==c['qualification_sha256'] and sha(qc)==c['qualification_contract_sha256'] and q['contract_sha256']==sha(qc) and q['status']=='FOUR_CLASS_QUALIFICATION_PASS' and q['script_sha256']==c['script_sha256'] and q['classes']==4 and q['queries']==4 and q['layers']==[12,9] and q['direct_replacement_checks']==16 and all(qcfg[k]==c[k] for k in ['script_sha256','b1_sha256','core_sha256','input_sha256','ria_seal_sha256','b2_seal_sha256']),'qualification required')
 must(c['max_seconds']<=7200 and c['max_ram_gib']<=16 and c['max_disk_gib']<=2 and c['layers']==[12,9],'budget/scope')
 def guard():
  must(time.monotonic()-start<c['max_seconds'] and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<c['max_ram_gib']*2**30,'time/ram limit')
  if out.exists():must(sum(p.stat().st_size for p in out.rglob('*') if p.is_file())<c['max_disk_gib']*2**30,'disk limit')
 for name,h in c['input_sha256'].items():must(sha(ROOT/name)==h,'input hash '+name)
 must(sha(__file__)==c['script_sha256'] and sha(core.__file__)==c['core_sha256'] and sha(b1.__file__)==c['b1_sha256'],'source identity')
 prior=json.loads((RIA/'seal.json').read_text());must(sha(RIA/'seal.json')==c['ria_seal_sha256'] and prior['status']=='PREDICTIONS_SEALED','RIA seal')
 for n,h in prior['files'].items():must(sha(RIA/n)==h,'RIA file '+n)
 must(sha(B2/'prediction_seal.json')==c['b2_seal_sha256'],'B2 seal');bs=json.loads((B2/'prediction_seal.json').read_text());must(sha(B2/'calibration_seal.json')==bs['calibration_seal_sha256'],'B2 calibration seal');bc=json.loads((B2/'calibration_seal.json').read_text());must(sha(B2/'thresholds.json')==bc['thresholds_sha256'] and sha(B2/'test_predictions.json')==bs['test_predictions_sha256'],'B2 data')
 thresholds=json.loads((B2/'thresholds.json').read_text());bp={(x['dataset'],x['image']):x for x in json.loads((B2/'test_predictions.json').read_text())};rp={(x['dataset'],x['image']):x for x in json.loads((RIA/'predictions.json').read_text()) if x['role']=='test'}
 rows=list(csv.DictReader((ROOT/c['manifest']).open()));must(len(rows)==715 and len({r['view_key'] for r in rows})==715,'manifest')
 must(not out.exists(),'output already exists');out.mkdir(parents=True);data=[];verifications=[];classes=[('visa','candle'),('visa','pcb1'),('mvtec_ad','capsule'),('mvtec_ad','carpet')]
 for ds,cl in classes:
  sub=[r for r in rows if (r['dataset'],r['class'])==(ds,cl)];refs=[r for r in sub if r['role_candidate'] in ('base_reference','replacement_candidate')];qs=[r for r in sub if r['role_candidate']=='normal_query'];expect={'candle':100,'pcb1':100,'capsule':23,'carpet':28}[cl];must(len(refs)==96 and len(qs)==expect,'counts')
  names=sorted({r['image_path'] for r in refs if r['role_candidate']=='base_reference'})+sorted({r['image_path'] for r in refs if r['role_candidate']=='replacement_candidate'});must(len(names)==12 and len(set(names))==12,'source identity')
  bank_arrays={};indices={}
  for i,n in enumerate(names):
   group=sorted([r for r in refs if r['image_path']==n],key=lambda r:int(r['angle']));must([int(r['angle']) for r in group]==list(range(0,360,45)),'angles');bank_arrays[i]={9:[],12:[]}
   for r in group:
    guard();must(sha(r['feature_path'])==r['feature_sha256'],'reference SHA')
    with np.load(r['feature_path'],allow_pickle=False) as z:
     for layer in c['layers']:
      a=z['L'+str(layer)].copy();must(a.dtype==np.float32 and a.shape==(int(r['grid_h'])*int(r['grid_w']),384) and np.isfinite(a).all(),'reference tensor');bank_arrays[i][layer].append(a)
   indices[i]={l:core.bank(bank_arrays[i][l]) for l in c['layers']}
  base_full={l:core.bank([a for i in range(4) for a in bank_arrays[i][l]]) for l in c['layers']};direct={(l,drop,add):core.bank([a for i in ([j for j in range(4) if j!=drop]+[add]) for a in bank_arrays[i][l]]) for l in c['layers'] for drop,add in [(0,4),(3,11)]}
  for qi,r in enumerate(qs):
   if c['stage']=='qualification' and qi>0:break
   guard();key=(ds,r['image_path']);must(key in bp and key in rp,'query identity');p=bp[key];old=rp[key];must(sha(r['feature_path'])==r['feature_sha256'] and sha(RIA/old['map'])==old['map_sha256'] and sha(B1/p['b1_map'])==p['b1_map_sha256'],'query bytes')
   with np.load(RIA/old['map'],allow_pickle=False) as z:keep=z['keep'].copy()
   with np.load(B1/p['b1_map'],allow_pickle=False) as z:orig={l:z['L'+str(l)].copy() for l in c['layers']}
   with np.load(r['feature_path'],allow_pickle=False) as z:q={l:z['L'+str(l)].copy() for l in c['layers']}
   grid=(int(r['grid_h']),int(r['grid_w']));must(keep.dtype==np.bool_ and keep.shape==grid and keep.any(),'keep');
   for l in c['layers']:
    x=q[l];must(x.dtype==np.float32 and x.shape==(grid[0]*grid[1],384) and np.isfinite(x).all(),'query tensor');dist=[core.distances(indices[i][l],x,grid,keep) for i in range(12)];base=combine(dist,range(4));err=float(np.max(np.abs(base-orig[l])));s0=core.top1(base);oldscore=float(p['scores'][str(l)]);t=float(thresholds[ds+'/'+cl][str(l)]);must(err<=2e-5 and abs(s0-oldscore)<=2e-5 and (s0>t)==(oldscore>t),'baseline parity')
    if qi==0:
     full=core.distances(base_full[l],x,grid,keep);fe=float(np.max(np.abs(full-base)));must(fe<=2e-5,'direct base parity');
     for drop,add in [(0,4),(3,11)]:
      composed=combine(dist,[j for j in range(4) if j!=drop]+[add]);exact=core.distances(direct[l,drop,add],x,grid,keep);e=float(np.max(np.abs(composed-exact)));must(e<=2e-5 and (core.top1(composed)>t)==(core.top1(exact)>t),'direct replacement parity');verifications.append({'dataset':ds,'class_name':cl,'image':r['image_path'],'layer':l,'drop':names[drop],'add':names[add],'map_max_abs_error':e,'score_abs_error':abs(core.top1(composed)-core.top1(exact)),'base_map_error':err,'direct_base_map_error':fe})
    lo=[core.top1(combine(dist,[j for j in range(4) if j!=i])) for i in range(4)]; vals=[];flip=0
    for drop in range(4):
     for add in range(4,12):
      sc=core.top1(combine(dist,[j for j in range(4) if j!=drop]+[add]));fl=(sc>t)!=(s0>t);flip+=fl;vals.append({'drop':names[drop],'add':names[add],'score':sc,'delta':sc-s0,'flip':fl,'within_2e5_of_threshold':abs(sc-t)<=2e-5})
    data.append({'dataset':ds,'class_name':cl,'image':r['image_path'],'layer':l,'baseline_score':s0,'baseline_reference_score':oldscore,'baseline_map_max_abs_error':err,'threshold':t,'baseline_alarm':s0>t,'base_margin':abs(s0-t),'loo_score_sd':float(np.std(lo)),'replacement_mean_abs_delta':float(np.mean([abs(v['delta']) for v in vals])),'replacement_min_delta':float(min(v['delta'] for v in vals)),'replacement_max_delta':float(max(v['delta'] for v in vals)),'flips':int(flip),'candidates':vals})
   if (qi+1)%20==0 or qi+1==len(qs):print('QUERY',ds,cl,qi+1,'/',len(qs),'elapsed',round(time.monotonic()-start,1),flush=True)
  del indices,bank_arrays,base_full,direct
 must(len(data)==(8 if c['stage']=='qualification' else 502) and len(verifications)==16,'completion counts');guard();save(out/'file_replacement_records.json',data);save(out/'parity_checks.json',verifications)
 must(sha(cp)==ch and sha(__file__)==c['script_sha256'] and sha(core.__file__)==c['core_sha256'] and sha(b1.__file__)==c['b1_sha256'] and all(sha(ROOT/n)==h for n,h in c['input_sha256'].items()) and sha(RIA/'seal.json')==c['ria_seal_sha256'] and sha(B2/'prediction_seal.json')==c['b2_seal_sha256'] and sha(B2/'thresholds.json')==bc['thresholds_sha256'] and sha(B2/'test_predictions.json')==bs['test_predictions_sha256'],'identity changed')
 guard()
 if c['stage']=='qualification':
  save(out/'qualification_receipt.pending.json',{'status':'FOUR_CLASS_QUALIFICATION_PASS','contract_sha256':ch,'script_sha256':sha(__file__),'parity_sha256':sha(out/'parity_checks.json'),'classes':4,'queries':4,'layers':[12,9],'direct_replacement_checks':16,'max_map_abs_error':max(v['map_max_abs_error'] for v in verifications),'max_base_map_abs_error':max(v['base_map_error'] for v in verifications),'wall_seconds':time.monotonic()-start});guard();(out/'qualification_receipt.pending.json').rename(out/'qualification_receipt.json');
  try:guard()
  except BaseException:
   (out/'qualification_receipt.json').rename(out/'qualification_receipt.budget_failed.json');raise
  print('FOUR_CLASS_QUALIFICATION_PASS',flush=True);return
 save(out/'execution_seal.pending.json',{'status':'FILE_LEVEL_DIAGNOSTIC_COMPLETE_REQUIRES_REVIEW','contract_sha256':ch,'records_sha256':sha(out/'file_replacement_records.json'),'parity_sha256':sha(out/'parity_checks.json'),'queries':251,'layer_records':502,'replacement_evaluations':16064,'sampled_direct_replacements':16,'wall_seconds':time.monotonic()-start,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'cpu_threads':6,'encoder_calls':0,'gpu_calls':0,'gt_reads':0,'physical_source_independence':'UNKNOWN','versions':{'numpy':np.__version__,'faiss':faiss.__version__}});guard();(out/'execution_seal.pending.json').rename(out/'execution_seal.json');
 try:guard()
 except BaseException:
  (out/'execution_seal.json').rename(out/'execution_seal.budget_failed.json');raise
 print('FILE_REPLACEMENT_COMPLETE',flush=True)
if __name__=='__main__':
 if len(sys.argv)==2 and sys.argv[1]=='--self-test':selftest()
 else:main(sys.argv[1],sys.argv[2])
