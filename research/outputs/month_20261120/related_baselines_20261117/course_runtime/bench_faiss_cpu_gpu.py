"""Synthetic exact FAISS CPU/GPU 1NN timing and numerical agreement smoke."""
import time,json,hashlib
from pathlib import Path
import numpy as np,faiss
rng=np.random.default_rng(20261117);db=rng.normal(size=(8192,384)).astype('float32');q=rng.normal(size=(1024,384)).astype('float32');faiss.normalize_L2(db);faiss.normalize_L2(q);faiss.omp_set_num_threads(2)
cpu=faiss.IndexFlatL2(384);cpu.add(db);resources=faiss.StandardGpuResources();resources.setTempMemory(256*1024**2);gpu=faiss.index_cpu_to_gpu(resources,0,cpu)
cpu.search(q[:2],1);gpu.search(q[:2],1)
t=time.perf_counter();dc,ic=cpu.search(q,1);ct=time.perf_counter()-t
t=time.perf_counter();dg,ig=gpu.search(q,1);gt=time.perf_counter()-t
out={'scope':'synthetic normalized vectors, one exact index, shared GPU; not real model benchmark','database_shape':db.shape,'query_shape':q.shape,'cpu_threads':2,'cpu_s':ct,'gpu_s':gt,'speedup':ct/gt,'max_abs_distance_error':float(np.max(np.abs(dc-dg))),'index_equal_fraction':float(np.mean(ic==ig))}
p=Path(__file__).resolve().parent/'faiss_cpu_gpu_synthetic_benchmark.json';assert not p.exists();p.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)
