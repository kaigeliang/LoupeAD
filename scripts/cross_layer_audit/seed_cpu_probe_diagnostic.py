import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='6'
import sys,time,json,hashlib,resource
from pathlib import Path
import numpy as np,cv2,torch
from unittest.mock import patch
ROOT=Path('/data/disk1/home/kgliang033/projects/cross-layer-full-a4-20261110');sys.path.insert(0,str(ROOT))
from scripts.cross_layer_audit.taps import extract_taps,compare_l12
S=Path('/data/disk1/home/kgliang033/projects/aiaa3201');sys.path[:0]=[str(S/'third_party/dinov2'),str(S/'third_party/AnomalyDINO')]
from dinov2.hub.backbones import dinov2_vits14
from src.backbones import DINOv2Wrapper
weight=S/'weights/dinov2_vits14_pretrain.pth';want='b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
if sha(weight)!=want:raise ValueError('weight')
manifest=json.load(open('/data/disk1/home/kgliang033/runs/cross_layer_evidence_audit_full_20261110/attempt01/layer_feature_manifest.json'))['records'];r=next(x for x in manifest if x['view']['role']=='calibration' and x['view']['dataset']=='visa' and x['view']['class_name']=='candle');v=r['view'];image=S/'data/visa_course/raw'/v['image']
if not image.exists():image=Path('/data/disk1/home/kgliang033/projects/aiaa3201-member-b-baselines/data/visa12/raw')/v['image']
if sha(image)!=v['image_sha256'] or sha(r['path'])!=r['feature_sha256']:raise ValueError('identity')
def load(repo,name,*args,**kw):
 if (repo,name)!=('facebookresearch/dinov2','dinov2_vits14'):raise ValueError('model')
 model=dinov2_vits14(pretrained=False);model.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True),strict=True);return model.eval().requires_grad_(False)
torch.set_num_threads(6);cv2.setNumThreads(1);start=time.monotonic()
with patch('torch.hub.load',load):wrapper=DINOv2Wrapper('dinov2_vits14','cpu',448,False)
bgr=cv2.imread(str(image));rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);tensor,grid=wrapper.prepare_image(rgb)
if list(grid)!=v['grid'] or hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()!=v['input_sha256']:raise ValueError('preprocessing')
t0=time.monotonic();out=extract_taps(wrapper.model,tensor.unsqueeze(0),grid,authorized=True);elapsed=time.monotonic()-t0
with np.load(r['path'],allow_pickle=False) as z:
 def report(i):
  d=np.abs(out[i].astype(np.float64)-z[f'L{i}'].astype(np.float64));return {'max_abs_error':float(d.max()),'mean_abs_error':float(d.mean()),'p99_abs_error':float(np.quantile(d,.99)),'fraction_over_2e-5':float(np.mean(d>2e-5)),'shape':list(d.shape)}
 p=report(12);p9=report(9)
print(json.dumps({'status':'CPU_SINGLE_IMAGE_PARITY_DIAGNOSTIC','source':'previously qualified normal calibration','forward_calls':1,'gt_reads':0,'gpu_calls':0,'cpu_threads':6,'forward_seconds':elapsed,'wall_seconds':time.monotonic()-start,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'L12':p,'L9':p9,'grid':grid}))
