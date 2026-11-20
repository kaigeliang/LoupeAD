"""Normal-only end-to-end AnomalyDINO GPU search check on all candle seed/K banks."""
import os,sys,json,hashlib,time
from pathlib import Path
os.environ.setdefault('XFORMERS_DISABLED','1')
import numpy as np,cv2,torch,faiss
root=Path(__file__).resolve().parent.parent;mf=root/'course_runtime/course_manifest.json';expected='b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c';assert hashlib.sha256(mf.read_bytes()).hexdigest()==expected;m=json.loads(mf.read_text());v=m['classes']['candle'];base=Path(os.path.expanduser('~/projects/aiaa3201'));rgb=Path(os.path.expanduser('~/runs/visa12_shot_comparison_20261116/source/assets/rgb')).resolve();sys.path[:0]=[str(base/'scripts/p1'),str(base/'third_party/AnomalyDINO'),str(base/'third_party/dinov2')];from run_diagnostic import load_frozen_model
from src.utils import augment_image
from src.post_eval import mean_top1p
faiss.omp_set_num_threads(2);torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.10);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;model=load_frozen_model('cuda:0',{'smaller_edge':448})
def image(im):return cv2.cvtColor(cv2.imread(str(rgb/im),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
def features(im):
 x,grid=model.prepare_image(im);f=np.ascontiguousarray(model.extract_features(x).astype(np.float32));return f,grid
refs=sorted({r for seed in m['seeds'] for r in v['seeds'][str(seed)]['8']['references']});res=faiss.StandardGpuResources();res.setTempMemory(256*1024**2);banks={}
for i,ref in enumerate(refs):
 ff=[]
 for im in augment_image(image(ref)):
  f,_=features(im);faiss.normalize_L2(f);ff.append(f)
 bank=np.concatenate(ff);cpu=faiss.IndexFlatL2(bank.shape[1]);cpu.add(bank);gpu=faiss.index_cpu_to_gpu(res,0,cpu);banks[ref]=(cpu,gpu)
 print('PARITY_BANK',i+1,len(refs),flush=True)
results=[]
for im in v['seeds']['0']['1']['calibration'][:3]:
 f,grid=features(image(im));np.random.seed(0);keep=model.compute_background_mask(f,grid,threshold=10,masking_type=True);faiss.normalize_L2(f);cd={};gd={};index_match=[];ts=[0.,0.]
 for ref,(c,g) in banks.items():
  t=time.perf_counter();d,ix=c.search(f,1);ts[0]+=time.perf_counter()-t;t=time.perf_counter();e,jx=g.search(f,1);ts[1]+=time.perf_counter()-t;cd[ref]=d.reshape(grid)/2;gd[ref]=e.reshape(grid)/2;index_match.append(float(np.mean(ix==jx)))
 p=root/'course_runtime/anomalydino_native/candle'/(hashlib.sha256(im.encode()).hexdigest()[:20]+'.npz');z=np.load(p,allow_pickle=False);assert z['image'].item()==im;native=np.empty_like(z['native']);scores=np.empty_like(z['scores']);cpunative=np.empty_like(native)
 for si,seed in enumerate(m['seeds']):
  for ki,k in enumerate(m['shots']):
   chosen=v['seeds'][str(seed)][str(k)]['references'];native[si,ki]=np.where(keep.reshape(grid),np.minimum.reduce([gd[x] for x in chosen]),0);cpunative[si,ki]=np.where(keep.reshape(grid),np.minimum.reduce([cd[x] for x in chosen]),0);scores[si,ki]=mean_top1p(native[si,ki].flatten())
 savederr=float(np.max(np.abs(cpunative-z['native'])));gpuerr=float(np.max(np.abs(native-z['native'])));scoreerr=float(np.max(np.abs(scores-z['scores'])));assert savederr<2e-6 and gpuerr<5e-6 and scoreerr<5e-6,(savederr,gpuerr,scoreerr)
 results.append({'image':im,'cpu_vs_saved_native_max':savederr,'gpu_vs_saved_native_max':gpuerr,'gpu_vs_saved_score_max':scoreerr,'min_neighbor_index_agreement':min(index_match),'cpu_search_s':ts[0],'gpu_search_s':ts[1]});print('PARITY_QUERY',json.dumps(results[-1]),flush=True)
out=root/'course_runtime/ad_gpu_normal_parity.json';assert not out.exists();out.write_text(json.dumps({'status':'PASS','scope':'3 candle normal calibration queries, all reference banks, 12 seed/K combinations; single class only','manifest_sha256':expected,'results':results},indent=2)+'\n');print('AD_GPU_PARITY_PASS',flush=True)
