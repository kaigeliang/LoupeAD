"""Official AnomalyDINO DINOv2 agnostic components, fixed course references.

Reference-wise CPU FAISS distances are combined by exact min, equivalent to
one concatenated bank for 1NN. Score outputs preserve masked native grids so
full-resolution official maps can be reconstructed without giant caches.
Labels and GT are never read by this producer.
"""
import os,sys,json,hashlib,time,shutil
from pathlib import Path
os.environ.setdefault('XFORMERS_DISABLED','1');os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import numpy as np,cv2,torch,faiss
from PIL import Image
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parent.parent;mf=ROOT/'course_runtime/course_manifest.json';expected='b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def save(p,value):
 p=Path(p);q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');os.replace(q,p)
def main():
 assert sha(mf)==expected;spec=json.loads(mf.read_text());base=Path(os.path.expanduser('~/projects/aiaa3201'));oldroot=Path(os.path.expanduser('~/runs/visa12_shot_comparison_20261116'));rgb=(oldroot/'source/assets/rgb').resolve();full=oldroot/'inputs/full_manifest.json';assert sha(full)=='044eccf099784b82fe9cdf29f4a8ca13dd59896eddffbdf0c81f9bfa58e2228c'; rows=json.loads(full.read_text())['samples']; audit={r['image']:r['image_audit']['sha256'] for r in rows};del rows
 imgs=set()
 for c,v in spec['classes'].items():
  imgs.update(v['test'])
  for seed in spec['seeds']:
   for k in spec['shots']:
    cell=v['seeds'][str(seed)][str(k)];imgs.update(cell['references']);imgs.update(cell['calibration'])
 for im in sorted(imgs):assert sha(rgb/im)==audit[im],('INPUT_HASH',im)
 w=base/'weights/dinov2_vits14_pretrain.pth';assert sha(w)=='b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9'
 sys.path[:0]=[str(base/'scripts/p1'),str(base/'third_party/AnomalyDINO'),str(base/'third_party/dinov2')];from run_diagnostic import load_frozen_model
 from src.utils import augment_image
 from src.post_eval import mean_top1p
 torch.set_num_threads(2);cv2.setNumThreads(1);faiss.omp_set_num_threads(2);torch.manual_seed(17);np.random.seed(17);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
 assert torch.cuda.is_available();torch.cuda.set_per_process_memory_fraction(.10);model=load_frozen_model('cuda:0',{'smaller_edge':448})
 out=ROOT/'course_runtime/anomalydino_native';assert out.exists() and (out/'run.json').exists();start=time.monotonic();sourcefiles=[base/'scripts/p1/run_diagnostic.py',base/'third_party/AnomalyDINO/src/backbones.py',base/'third_party/AnomalyDINO/src/utils.py',base/'third_party/AnomalyDINO/src/post_eval.py',Path(__file__)]
 assert not (out/'gpu_resume_run.json').exists();save(out/'gpu_resume_run.json',{'status':'RUNNING_GPU_RESUME','manifest_sha256':expected,'input_verified':len(imgs),'weight_sha256':sha(w),'source_sha256':{str(p):sha(p) for p in sourcefiles},'method':'official DINOv2 wrapper, native short-edge 448, agnostic query mask, no reference mask, 8 rotation augmentations, 1NN FAISS CPU squared L2 / 2, top1% native-grid score','pca_random_seed':0,'output':'per-query masked native grids and scores; no GT used','training_updates':0,'reuse':'existing CPU-produced queries validated and preserved; remaining queries use GPU exact FAISS per reference; numeric tolerance <=5e-6, see ad_gpu_normal_parity.json'})
 for c,v in spec['classes'].items():
  assert time.monotonic()-start<72*3600,'TIME_CAP';assert shutil.disk_usage(out).free>20*1024**3,'DISK_GUARD';folder=out/c;folder.mkdir(exist_ok=True);refs=sorted({r for seed in spec['seeds'] for r in v['seeds'][str(seed)]['8']['references']});indices={};cpu_indices={};resource=faiss.StandardGpuResources();resource.setTempMemory(256*1024**2)
  for ref in refs:
   bgr=cv2.imread(str(rgb/ref),cv2.IMREAD_COLOR);assert bgr is not None,ref;a=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);feats=[]
   for rot in augment_image(a):
    tensor,grid=model.prepare_image(rot);f=model.extract_features(tensor).astype(np.float32);faiss.normalize_L2(f);feats.append(f)
   b=np.concatenate(feats);idx=faiss.IndexFlatL2(b.shape[1]);idx.add(b);cpu_indices[ref]=idx;indices[ref]=faiss.index_cpu_to_gpu(resource,0,idx)
  cal=v['seeds']['0']['1']['calibration'];assert all(v['seeds'][str(s)][str(k)]['calibration']==cal for s in spec['seeds'] for k in spec['shots']);queries=cal+v['test'];assert len(queries)==len(set(queries));indexfile=folder/'index.json';indexdata={'class':c,'query_images':queries,'calibration_count':20,'ref_ids':refs};
  if indexfile.exists():assert json.loads(indexfile.read_text())==indexdata
  else:save(indexfile,indexdata)
  parity_done=False
  for i,im in enumerate(queries):
   key=hashlib.sha256(im.encode()).hexdigest()[:20];existing=folder/(key+'.npz')
   if existing.exists():
    with np.load(existing,allow_pickle=False) as z:assert z['image'].item()==im and z['scores'].shape==(3,4) and z['native'].shape[:2]==(3,4) and np.isfinite(z['scores']).all() and np.isfinite(z['native']).all()
    continue
   bgr=cv2.imread(str(rgb/im),cv2.IMREAD_COLOR);assert bgr is not None,im;a=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);tensor,grid=model.prepare_image(a);features=model.extract_features(tensor).astype(np.float32);np.random.seed(0);keep=model.compute_background_mask(features,grid,threshold=10,masking_type=True);features=np.ascontiguousarray(features);faiss.normalize_L2(features)
   distances={ref:indices[ref].search(features,1)[0].reshape(grid)/2.0 for ref in refs};native=np.empty((3,4,*grid),np.float32);scores=np.empty((3,4),np.float64)
   if not parity_done:
    chosen=v['seeds']['0']['4']['references'];combined=np.concatenate([cpu_indices[x].reconstruct_n(0,cpu_indices[x].ntotal) for x in chosen]);exact=faiss.IndexFlatL2(combined.shape[1]);exact.add(combined);direct=exact.search(features,1)[0].reshape(grid)/2.0;error=float(np.max(np.abs(direct-np.minimum.reduce([distances[x] for x in chosen]))));assert error<5e-6,('FAISS_DECOMPOSITION_PARITY',c,error);print('AD_FAISS_PARITY',c,error,flush=True);parity_done=True;del combined,exact,direct
   for si,seed in enumerate(spec['seeds']):
    for ki,k in enumerate(spec['shots']):
     chosen=v['seeds'][str(seed)][str(k)]['references'];d=np.minimum.reduce([distances[x] for x in chosen]);d=np.where(keep.reshape(grid),d,0).astype(np.float32);native[si,ki]=d;scores[si,ki]=float(mean_top1p(d.flatten()))
    assert np.all(native[si,1:]<=native[si,:-1]+1e-6),'nested-bank monotonicity'
   assert np.isfinite(native).all() and np.isfinite(scores).all();tmp=folder/(key+'.tmp.npz');np.savez_compressed(tmp,native=native,scores=scores,original_hw=np.array(a.shape[:2]),image=np.array(im));os.replace(tmp,folder/(key+'.npz'))
   if i%20==0: print('AD_PROGRESS',c,i+1,len(queries),'elapsed',round(time.monotonic()-start,1),flush=True)
  if (folder/'complete.json').exists():assert json.loads((folder/'complete.json').read_text())['status']=='COMPLETE'
  else:save(folder/'complete.json',{'status':'COMPLETE','queries':len(queries),'references':refs,'manifest_sha256':expected,'output_count':len(list(folder.glob('*.npz')))})
  print('AD_CLASS_COMPLETE',c,flush=True)
 assert not (out/'complete.json').exists();save(out/'complete.json',{'status':'SCORES_COMPLETE','manifest_sha256':expected,'elapsed_seconds':time.monotonic()-start,'classes':len(spec['classes']),'peak_gpu_allocated':torch.cuda.max_memory_allocated(),'training_updates':0});print('AD_COMPLETE_ALL',flush=True)
if __name__=='__main__':main()
