"""CPU normal-only control. Usage: script OLD_JSON PROTOCOL RAW_ROOT OUT_DIR."""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

old_path, protocol_path, raw, out = map(Path, sys.argv[1:])
old = json.loads(old_path.read_text())
protocol = json.loads(protocol_path.read_text())
assert hashlib.sha256(old_path.read_bytes()).hexdigest() == protocol['source_sha256']
out.mkdir(parents=True, exist_ok=False)
started = time.monotonic()
keys = sorted(old['image_sha256'])
features = []
for key in keys:
    path = raw / key
    assert hashlib.sha256(path.read_bytes()).hexdigest() == old['image_sha256'][key]
    im = Image.open(path).convert('RGB')
    w, h = im.size
    im = im.resize((round(w*448/min(w,h)), round(h*448/min(w,h))), Image.Resampling.BICUBIC)
    gray = np.asarray(im.convert('L'))
    labels, n = ndi.label(gray > 100)
    sizes = np.bincount(labels.ravel())
    ids = [i for i in range(1,n+1) if sizes[i] >= .01*gray.size]
    assert len(ids) == 4, key
    items = []
    for idx in ids:
        yy, xx = np.where(labels == idx)
        crop = im.crop((int(xx.min()),int(yy.min()),int(xx.max())+1,int(yy.max())+1))
        vec = np.asarray(crop.resize((32,32), Image.Resampling.BICUBIC),dtype=float).reshape(-1)/255
        items.append(((float(yy.mean()),float(xx.mean())),vec))
    items.sort(key=lambda x:x[0][0])
    items = sorted(items[:2],key=lambda x:x[0][1])+sorted(items[2:],key=lambda x:x[0][1])
    features.append(np.stack([v for _,v in items]))
f = np.stack(features)
np.savez_compressed(out/'descriptors.npz',features=f,keys=np.array(keys))
old_rows = {r['image']:r for r in old['rows']}
rows, errors, slot_rows = [], [], []
for i,key in enumerate(keys):
    within, same, crossed = [], [], []
    other = np.arange(len(keys)) != i
    for a in range(4):
        same.append(float(np.mean((f[i,a]-f[other,a])**2)))
        for b in range(4):
            if a == b:
                continue
            w = float(np.mean((f[i,a]-f[i,b])**2))
            c = float(np.mean((f[i,a]-f[other,b])**2))
            within.append(w)
            crossed.append(c)
            slot_rows.append(dict(image=key,a=a,b=b,within=w,crossed=c))
    w, s, c = map(lambda x:float(np.mean(x)),(within,same,crossed))
    errors.extend([abs(w-old_rows[key]['within_image_mean_mse']),abs(s-old_rows[key]['between_image_same_position_mean_mse'])])
    rows.append(dict(image=key,within=w,cross_same_slot=s,cross_matched_slot=c))
parity = max(errors)
assert parity <= 1e-12, parity
w = float(np.mean([r['within'] for r in rows]))
c = float(np.mean([r['cross_matched_slot'] for r in rows]))
wins = sum(r['within'] < r['cross_matched_slot'] for r in rows)
result = dict(status='NORMAL_ONLY_MATCHED_SLOT_DIAGNOSTIC',n=len(rows),historical_parity_max_error=parity,within_mean=w,cross_matched_mean=c,reduction=1-w/c,within_lower_sources=wins,gate_pass=(1-w/c>=.1 and wins>=70),rows=rows,slot_rows=slot_rows,elapsed_seconds=time.monotonic()-started,protocol_sha256=hashlib.sha256(protocol_path.read_bytes()).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),descriptor_sha256=hashlib.sha256((out/'descriptors.npz').read_bytes()).hexdigest())
(out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
print({k:v for k,v in result.items() if k not in ('rows','slot_rows')})
