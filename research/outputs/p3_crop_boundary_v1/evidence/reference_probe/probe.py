import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import numpy as np,json,hashlib,time,gzip,sys,resource
ROOT=Path('/data/disk1/home/kgliang033/projects/aiaa3201')
OUT=Path(sys.argv[1]);OUT.mkdir(parents=True,exist_ok=True)
CLASSES=['candle','capsules','cashew','chewinggum','fryum','pipe_fryum']
def read(p):return json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def key(x):return hashlib.sha256(x.encode()).hexdigest()[:20]
def stats(x):
 x=np.asarray(x).ravel()
 return {'n':len(x),'mean':float(x.mean()),'min':float(x.min()),'median':float(np.median(x)),'q90':float(np.quantile(x,.9)),'q95':float(np.quantile(x,.95)),'max':float(x.max())} if len(x) else {'n':0}
def normalized(f):return f/np.maximum(np.linalg.norm(f,axis=1,keepdims=True),1e-12)
protocol=read(ROOT/'research/outputs/course_p3_rhpm_v1/execution_protocol.json')
manifest_path=ROOT/'research/outputs/course_p1p2/manifest.json';manifest=read(manifest_path)
assert sha(manifest_path)==protocol['source_sha256'][str(manifest_path.relative_to(ROOT))]
plan={'version':'normal-source-probe-v1','classes':CLASSES,'seed':17,'normal_fit_order':'lexicographic first 3 per class','patches':list(range(0,1024,16)),'conditions':['clean'],'limit':'18 normal images, 1152 sampled patches only for fresh NN; other statistics use existing identity distance cache','gpu':False,'test_labels':False,'metric':'original cosine, four independent original image source groups','parity_tolerance':2e-5,'created_unix':time.time()}
(OUT/'frozen_probe.json').write_text(json.dumps(plan,indent=2)+'\n')
source_hashes={};checks=[]
for rel in ['scripts/course/run_p3_rhpm.py','research/course/p3_rhpm_v1.py','scripts/course/run_p3_af.py','research/course/common.py']:
 digest=sha(ROOT/rel);assert digest==protocol['source_sha256'][rel],rel;source_hashes[rel]=digest
rows=[];class_rows=[];cached_seconds=[];fresh_seconds=[];bank_seconds=[];total=time.perf_counter()
for cls in CLASSES:
 refs=manifest['classes'][cls]['references']['17']['4'];fit=sorted(protocol['normal_groups'][cls]['normal_fit'])[:3]
 assert not set(refs)&set(fit)
 bp=ROOT/'runs/course_p3_af_v1/banks'/cls/'17.npz';bm=read(bp.with_suffix('.json'))
 t=time.perf_counter();digest=sha(bp);assert digest==bm['sha256'];assert bm['references']==refs
 with np.load(bp) as z:bank=z['bank'].copy()
 assert bank.shape==(32768,384)
 refchecks=[]
 for j,ref in enumerate(refs):
  p=ROOT/'runs/course_p3_rhpm_v1/references'/f'{key(ref+"|4")}.npy';meta=read(p.with_suffix('.json'))
  assert meta['image']==ref and meta['state']==4 and meta['new_forwards']==0
  h=sha(p);assert h==meta['sha256']
  arr=np.load(p,mmap_mode='r');err=float(np.max(np.abs(arr-bank[j*8192:(j+1)*8192])))
  assert err<=2e-6
  refchecks.append({'reference':ref,'path':str(p.relative_to(ROOT)),'sha256':h,'bank_block_max_abs':err})
 bank_seconds.append(time.perf_counter()-t)
 gaps=[];wins=np.zeros(4,int);losses=[];inc=[];count=0
 for im in fit:
  rp=ROOT/'runs/course_p3_rhpm_v1/raw/17'/cls/f'{key(im+"|clean")}.npz';rm=read(rp.with_suffix('.json'))
  assert rm['image']==im and rm['condition']=='clean' and rm['role']=='calibration'
  t=time.perf_counter();h=sha(rp);assert h==rm['sha256']
  with np.load(rp) as z:d=z['distance'][:,:,4].copy();keep=z['keep'].astype(bool).ravel();old=z['C0'].ravel().copy()
  ordered=np.sort(d,axis=1);base=ordered[:,0];gap=ordered[:,1]-base;candidate=ordered[:,:2].mean(1)
  parity=float(np.max(np.abs(np.where(keep,base,0)-old)));assert parity<=2e-5
  cached_seconds.append(time.perf_counter()-t)
  qp=ROOT/'runs/course_p3_af_v1/features'/f'{key("|".join(map(str,[im,"clean",448,0,None])))}.npz';qm=read(qp.with_suffix('.json'))
  qh=sha(qp);assert qh==qm['sha256'];assert qm['image']==im and qm['condition']=='clean'
  with np.load(qp) as z:q=normalized(z['features'][::16].astype(np.float32))
  t=time.perf_counter();sim=q@bank.T
  fresh=np.maximum(0,1-sim.reshape(64,4,8192).max(2));top=np.partition(sim,-2,axis=1)[:,-2:];pooled=np.maximum(0,1-top).mean(1)
  fresh_seconds.append(time.perf_counter()-t);fresherr=float(np.max(np.abs(fresh-d[::16])))
  assert fresherr<=2e-5,(cls,im,fresherr)
  # Leave-one-source-out inflation is exactly gap when that source wins, zero otherwise (ties have zero gap).
  winner=np.argmin(d,axis=1);loso=np.stack([np.min(np.delete(d,j,axis=1),axis=1)-base for j in range(4)],1)
  np.testing.assert_allclose(loso.sum(1),gap,atol=2e-7)
  valid_sample=keep[::16]
  rows.append({'class_name':cls,'image':im,'references':refs,'normal_fit':True,'cache_path':str(rp.relative_to(ROOT)),'cache_sha256':h,'query_sha256':qh,'keep_count':int(keep.sum()),'winner_counts':np.bincount(winner[keep],minlength=4).tolist(),'d1':stats(base[keep]),'d2_minus_d1':stats(gap[keep]),'distinct_source_top2_increase':stats((candidate-base)[keep]),'leave_source_out_mean_increase':loso[keep].mean(0).tolist(),'old_AD_parity_max_abs':parity,'sample_fresh_source_parity_max_abs':fresherr,'sampled_active_patches':int(valid_sample.sum()),'sample_source_top2_minus_pooled_top2':stats((candidate[::16]-pooled)[valid_sample]),'cache_hash_load_reduce_seconds':cached_seconds[-1],'sample_cpu_nn_top2_seconds':fresh_seconds[-1]})
  gaps.extend(gap[keep].tolist());wins+=np.bincount(winner[keep],minlength=4);losses.extend(loso[keep].tolist());inc.extend(((candidate-base)/np.maximum(base,1e-8))[keep].tolist());count+=keep.sum()
 class_rows.append({'class_name':cls,'bank_sha256':digest,'source_map_checks':refchecks,'normal_images':3,'valid_patches':int(count),'winner_share':(wins/count).tolist(),'d2_minus_d1':stats(gaps),'relative_source_top2_distance_increase':stats(inc),'leave_source_out_mean_increase':np.mean(losses,axis=0).tolist()})
 print(json.dumps({'class':cls,'parity_max':max(r['sample_fresh_source_parity_max_abs'] for r in rows if r['class_name']==cls),'cache_ms':1000*np.mean(cached_seconds[-3:]),'nn64_ms':1000*np.mean(fresh_seconds[-3:])}),flush=True)
 del bank,sim
result={'status':'PASS_BOUNDED_NORMAL_DIAGNOSTIC_NOT_METHOD_PERFORMANCE','protocol_sha256':sha(OUT/'frozen_probe.json'),'source_sha256':source_hashes,'rows':rows,'classes':class_rows,'cost':{'cpu_threads':1,'cuda_visible_devices':'','torch_imported':False,'normal_images':18,'fresh_patch_count':1152,'old_identity_cache_available_count':13320,'cache_hash_load_reduce_seconds_per_map':stats(cached_seconds),'cache_4680_maps_linear_seconds':4680*float(np.mean(cached_seconds)),'nn64_patch_seconds':stats(fresh_seconds),'fresh_full1024_4680_maps_linear_seconds':4680*16*float(np.mean(fresh_seconds)),'bank_hash_and_source_check_seconds':sum(bank_seconds),'wall_seconds':time.perf_counter()-total,'max_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'estimate_limit':'warm small normal sample, single thread and concurrent DPM; excludes rendered map metrics and extra controls; larger matmul throughput may differ'},'interpretation':['Source-distance cache reuse is feasible; no rerun of RHPM intervention or source state selection.','Normal gaps/source dominance show dependence, not false matching or any anomaly recall gain.','Distinct-source top2 always raises distances including valid normals; calibration required and rare normal structure risk remains.','No visual claim about rare legitimate structure: only normal-only numerical sensitivity measured; no test labels, GT, or images decoded.','No automatic push; files local only.']}
(OUT/'diagnostic.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result['cost']),flush=True)
