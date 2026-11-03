"""CPU shape-only audit; run with isolated timm 0.6.13 on PYTHONPATH."""
import hashlib
import json
import time
from pathlib import Path
import timm
import torch
import torchvision

root = Path(__file__).resolve().parents[2]
base = root / 'cache/resad_qualification'
files = ['resnet.py', 'features.py']
parity = {}
for name in files:
    paths = [base / d / 'timm/models' / name for d in ['python_deps', 'python_deps613']]
    hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
    assert hashes[0] == hashes[1], (name, hashes)
    parity[name] = hashes[0]
start = time.monotonic()
torch.set_num_threads(2)
torch.manual_seed(42)
model = timm.create_model('wide_resnet50_2', features_only=True,
                          out_indices=(1, 2, 3), pretrained=False).eval()
with torch.inference_mode():
    outputs = model(torch.zeros(1, 3, 224, 224))
shapes = [list(x.shape) for x in outputs]
assert shapes == [[1, 256, 56, 56], [1, 512, 28, 28], [1, 1024, 14, 14]]
result = dict(status='VERIFIED_BACKBONE_SHAPES_CPU', timm=timm.__version__,
              torch=torch.__version__, torchvision=torchvision.__version__,
              source_parity_0612_0613=parity, pretrained=False,
              input_shape=[1, 3, 224, 224], output_shapes=shapes,
              default_batch32_flow_chunks=[32*x.shape[-1]*x.shape[-2]//8192 for x in outputs],
              forward_count=1, device='cpu', seconds=time.monotonic()-start,
              dependency_failures=['venv lacks pip; uv cache-target installation succeeded',
                                   'timm0.6.12 import fails on Python3.11: mutable MaxxVitConvCfg dataclass default'],
              limitations=['Random weights and zero input, not pretrained inference or accuracy',
                           'timm0.6.13 runtime; resnet.py and features.py byte-identical to pinned 0.6.12, not all dependency paths checked',
                           'No full VQ/constraintor/flow runtime or performance evaluation'],
              decision='Default coarse flow receives zero chunks with these shapes; do not silently treat repaired variant as author default')
(root/'research/outputs/crossworktree_direction_audit_v1/resad_backbone_shape_audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
