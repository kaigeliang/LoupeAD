import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='6'
import json, time, resource, hashlib, sys
from pathlib import Path
import numpy as np
sys.path.insert(0,'/data/disk1/home/kgliang033/projects/reference-influence-audit-20261109')
from scripts.crop_fusion import core
run=Path('/data/disk1/home/kgliang033/runs/reference_influence_audit_v1_20261109/attempt02')
manifest=Path('/data/disk1/home/kgliang033/runs/cross_layer_evidence_audit_full_20261110/attempt01/layer_feature_manifest.json')
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
r=read(manifest)['records']; query=next(x for x in r if x['view']['role']=='test'); v=query['view']; refs=[x for x in r if x['view']['role']=='reference' and (x['view']['dataset'],x['view']['class_name'])==(v['dataset'],v['class_name'])]; refs.sort(key=lambda x:(x['view']['image'],x['view']['angle'])); assert len(refs)==32 and len(set(x['view']['image'] for x in refs))==4
rr=next(x for x in read(run/'predictions.json') if (x['dataset'],x['image'],x['role'])==(v['dataset'],v['image'],'test')); assert sha(run/rr['map'])==rr['map_sha256']
with np.load(run/rr['map']) as z: keep=z['keep'].copy(); original=z['full'].copy()
t0=time.time(); banks={i:[] for i in (3,6,9,12)}
for x in refs:
 assert sha(x['path'])==x['feature_sha256']
 with np.load(x['path']) as z:
  for i in banks:banks[i].append(z[f'L{i}'].copy())
indexes={i:core.bank(a) for i,a in banks.items()}; del banks
assert sha(query['path'])==query['feature_sha256']
with np.load(query['path']) as z:
 assert list(z['grid'])==v['grid']
 result={i:core.distances(indexes[i],z[f'L{i}'],tuple(v['grid']),keep) for i in indexes}
err=float(np.max(np.abs(result[12]-original))); assert err<=2e-5
print(json.dumps({'status':'PASS','dataset':v['dataset'],'class':v['class_name'],'image':v['image'],'reference_views':len(refs),'l12_native_max_error':err,'elapsed_seconds':time.time()-t0,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'cpu_threads':6,'encoder_forwards':0,'gpu_calls':0,'gt_decodes':0,'manifest_sha256':sha(manifest)},indent=2))
