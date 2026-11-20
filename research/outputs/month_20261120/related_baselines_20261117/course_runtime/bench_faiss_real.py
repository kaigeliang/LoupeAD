"""Compare exact CPU/GPU FAISS on one normal reference and normal query."""
import os,sys,json,time,hashlib
from pathlib import Path
os.environ.setdefault('XFORMERS_DISABLED','1')
import numpy as np,cv2,torch,faiss
root=Path(__file__).resolve().parent.parent;mf=root/'course_runtime/course_manifest.json';assert hashlib.sha256(mf.read_bytes()).hexdigest()=='b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c';m=json.loads(mf.read_text());cell=m['classes']['candle']['seeds']['0']['1'];ref=cell['references'][0];query=cell['calibration'][0];base=Path(os.path.expanduser('~/projects/aiaa3201'));rgb=Path(os.path.expanduser('~/runs/visa12_shot_comparison_20261116/source/assets/rgb')).resolve();sys.path[:0]=[str(base/'scripts/p1'),str(base/'third_party/AnomalyDINO'),str(base/'third_party/dinov2')];from run_diagnostic import load_frozen_model
from src.utils import augment_image
faiss.omp_set_num_threads(2);torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.08);model=load_frozen_model('cuda:0',{'smaller_edge':448})
def image(im):return cv2.cvtColor(cv2.imread(str(rgb/im),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
def features(im):
 x,grid=model.prepare_image(im);f=np.ascontiguousarray(model.extract_features(x).astype(np.float32));faiss.normalize_L2(f);return f
bank=np.concatenate([features(im) for im in augment_image(image(ref))]);q=features(image(query));cpu=faiss.IndexFlatL2(bank.shape[1]);cpu.add(bank);resource=faiss.StandardGpuResources();resource.setTempMemory(256*1024**2);gpu=faiss.index_cpu_to_gpu(resource,0,cpu);cpu.search(q[:2],1);gpu.search(q[:2],1)
t=time.perf_counter();dc,ic=cpu.search(q,1);ct=time.perf_counter()-t
t=time.perf_counter();dg,ig=gpu.search(q,1);gt=time.perf_counter()-t
out={'scope':'one normal reference with eight rotations, one normal calibration query, exact 1NN; shared GPU; not whole pipeline','reference':ref,'query':query,'bank_shape':bank.shape,'query_shape':q.shape,'cpu_s':ct,'gpu_s':gt,'speedup':ct/gt,'max_abs_distance_error':float(np.max(np.abs(dc-dg))),'index_equal_fraction':float(np.mean(ic==ig))}
p=root/'course_runtime/faiss_cpu_gpu_normal_benchmark.json';assert not p.exists();p.write_text(json.dumps(out,indent=2)+'\n');print('REAL_FAISS_BENCH',json.dumps(out),flush=True)
