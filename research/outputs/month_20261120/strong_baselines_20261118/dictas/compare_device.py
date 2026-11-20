"""Verify same query CPU and GPU author-loop checks before full inference."""
import json,os
from pathlib import Path
import numpy as np
p=Path.home()/'projects/related_baselines_setup_20261117/strong_baselines_20261118'
r=[json.loads((p/x/'receipt.json').read_text()) for x in ('dictas_smoke_cpu_retry','dictas_smoke_cuda')];assert all(x['status']=='PASS' for x in r)
a=np.load(p/'dictas_smoke_cpu_retry/candle/raw_maps.npy',mmap_mode='r');b=np.load(p/'dictas_smoke_cuda/candle/raw_maps.npy',mmap_mode='r');x=np.load(p/'dictas_smoke_cpu_retry/candle/text_scores.npy');y=np.load(p/'dictas_smoke_cuda/candle/text_scores.npy');dm=float(np.max(np.abs(a-b)));ds=float(np.max(np.abs(x-y)));res={'status':'PASS' if max(dm,ds)<=2e-5 else 'REVIEW','scope':'same candle K4 seed0 normal query, identical official model weights and preprocessing','cpu_gpu_map_max_abs':dm,'cpu_gpu_text_score_max_abs':ds,'tolerance':2e-5};(p/'dictas_crossdevice_receipt.json').write_text(json.dumps(res,indent=2)+'\n');print(json.dumps(res));assert res['status']=='PASS',res
