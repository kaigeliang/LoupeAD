"""Describe GT geometry of changed detections after score evaluation."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, distance_transform_edt

here = Path(__file__).resolve().parent
base = here.parent / 'visa12_shot_comparison_20261116'
fg_root = here.parent / 'hifusion_rgb_foreground_20261117/production'
manifest = base / 'inputs/full_manifest.json'
protocol = json.loads((here/'protocol.json').read_text())
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
assert digest(manifest) == protocol['manifest_sha256']
assert digest(fg_root/'receipt.json') == protocol['foreground_receipt_sha256']
seal = json.loads((fg_root/'receipt.json').read_text())
samples = {r['image']:r for r in json.loads(manifest.read_text())['samples']}
with (here/'changed.csv').open() as stream:
    changed = [r for r in csv.DictReader(stream) if r['event'] == 'TP']
geometry = {}
for name in sorted({r['class'] for r in changed}):
    paths = [fg_root/'masks'/(name+ext) for ext in ('.json','.npz')]
    for path in paths:
        assert digest(path) == seal['files']['masks/'+path.name]
    ids = json.loads(paths[0].read_text())['images']
    with np.load(paths[1]) as data:
        masks = np.unpackbits(data['shadow'],axis=1,count=112**2).reshape(-1,112,112)
    for image in sorted({r['image'] for r in changed if r['class']==name}):
        s = samples[image]
        path = base/'source/assets/rgb'/s['mask']
        assert digest(path)==s['mask_audit']['sha256']
        with Image.open(path) as im:
            gt = np.asarray(im.convert('L').resize((448,448),Image.Resampling.NEAREST))>0
        fg = masks[ids.index(image)].repeat(4,axis=0).repeat(4,axis=1).astype(bool)
        if gt.any():
            edge = fg ^ binary_erosion(fg)
            geometry[image] = dict(gt_pixels=int(gt.sum()),
                gt_inradius_px=float(distance_transform_edt(gt).max()),
                fraction_gt_inside_foreground=float(fg[gt].mean()),
                fraction_gt_within_4px_of_mask_edge=float((distance_transform_edt(~edge)[gt]<=4).mean()) if edge.any() else None)
        else:
            geometry[image] = dict(gt_pixels=0)
(here/'changed_gt.json').write_text(json.dumps(geometry,indent=2)+'\n')
