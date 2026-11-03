"""Frozen bounded feature recovery for supervised diagnostic only.

Usage: python encode_readout_probe.py PROTOCOL PROJECT NEW_OUTPUT
All inputs verified before loading encoder. Never modifies baseline artifacts.
"""
import os
os.environ['XFORMERS_DISABLED'] = '1'
os.environ['OMP_NUM_THREADS'] = '6'
import sys
import json
import hashlib
import time
from pathlib import Path

protocol, root, out = map(Path, sys.argv[1:])
p = json.loads(protocol.read_text())
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
for path, digest in p['source_code_sha256'].items():
    assert sha(root/path) == digest, path
assert sha(root/'weights/dinov2_vits14_pretrain.pth') == p['weights_sha256']
raw = root/'data/visa12/raw'
for r in p['cases']:
    assert sha(raw/r['image']) == r['image_sha256'], r['image']
    if r['mask']:
        assert sha(raw/r['mask']) == r['mask_sha256'], r['mask']
print('ALL_INPUT_HASHES_PASS', flush=True)
out.mkdir(parents=True, exist_ok=False)
sys.path.insert(0, str(root))
import numpy as np
import cv2
import torch
from PIL import Image
from torchvision.transforms import functional as TF
from research.course.visa12_baselines.models import load_dino
torch.set_num_threads(6)
torch.manual_seed(17)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
start = time.monotonic()
model = load_dino()
records = []
total_bytes = 0
with torch.inference_mode():
    for i, r in enumerate(p['cases']):
        assert i < p['budget']['max_forward']
        assert time.monotonic()-start < p['budget']['max_seconds']
        rgb = np.asarray(Image.open(raw/r['image']).convert('RGB').resize((448,448), Image.Resampling.BILINEAR)).copy()
        tensor = TF.normalize(TF.to_tensor(rgb), (.485,.456,.406), (.229,.224,.225))
        features = model.extract_features(tensor).astype(np.float32)
        assert features.shape == (1024,384) and np.isfinite(features).all()
        frac = np.zeros((32,32), dtype=np.float32)
        if r['mask']:
            mask = (np.asarray(Image.open(raw/r['mask']).convert('L')) > 0).astype(np.float32)
            frac = cv2.resize(mask, (32,32), interpolation=cv2.INTER_AREA)
        name = hashlib.sha256(r['image'].encode()).hexdigest()[:20]+'.npz'
        dest = out/name
        np.savez(dest, features=features, gt_fraction=frac)
        total_bytes += dest.stat().st_size
        assert total_bytes <= p['budget']['max_output_bytes']
        assert torch.cuda.max_memory_allocated() <= p['budget']['max_allocated_bytes']
        records.append(dict(image=r['image'],file=name,sha256=sha(dest),positive_tokens=int((frac>0).sum())))
        if (i+1)%100 == 0:
            print(json.dumps(dict(completed=i+1,elapsed=time.monotonic()-start)),flush=True)
result = dict(status='ENCODED_NOT_PROBED',forward_count=len(records),elapsed_seconds=time.monotonic()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated(),output_bytes=total_bytes,protocol_sha256=sha(protocol),script_sha256=sha(__file__),device=torch.cuda.get_device_name(),records=records)
(out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k!='records'}),flush=True)
