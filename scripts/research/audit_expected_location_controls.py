"""Separate ROI selection from aggregation in the frozen GT-only diagnostic.

Usage: python audit_expected_location_controls.py CONTROL BASE MANIFEST PROJECT BASE_OUTPUT OUTPUT
The frozen base script is expected alongside this script. It writes a new replay receipt.
"""
import hashlib
import json
import runpy
import sys
from pathlib import Path

control, base, manifest, project, base_output, output = map(Path, sys.argv[1:])
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
p = json.loads(control.read_text())
script = Path(__file__).with_name('probe_expected_location.py')
assert sha(script) == p['base_script_sha256']
assert sha(base) == p['base_protocol_sha256']
sys.argv = [str(script), str(base), str(manifest), str(project), str(base_output)]
state = runpy.run_path(str(script), run_name='__main__')
np, cv2, Image = state['np'], state['cv2'], state['Image']
maps, predictions, warp = state['maps'], state['predictions'], state['warp']
rows = []
for r in state['rows']:
    name = r['image']
    pred = predictions[name]
    gt = np.asarray(Image.open(project/'data/visa12/raw'/pred['mask']).convert('L').resize(
        (448,448), Image.Resampling.NEAREST)) > 0
    rolled = np.roll(gt, (224,224), axis=(0,1))
    global_max = float(maps[name].max())
    rolled_max = float(maps[name][rolled].max())
    controls = []
    for match in r['matched_normals']:
        normal = predictions[match['image']]
        transform = np.linalg.inv(warp(normal)) @ warp(pred)
        roi = cv2.warpAffine(gt.astype(np.uint8), transform[:2], (448,448),
            flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
        assert float(maps[normal['image']][roi].max()) == match['peak']
        shifted = np.roll(roi, (224,224), axis=(0,1))
        assert shifted.sum() == roi.sum()
        controls.append(dict(image=normal['image'], global_max=float(maps[normal['image']].max()),
            rolled_max=float(maps[normal['image']][shifted].max())))
    rows.append(dict(image=name, gt_local_normal_cost=r['local_normal_cost'],
        original_top_normal_cost=r['whole_normal_cost'], global_max=global_max, rolled_max=rolled_max,
        global_max_normal_cost=sum(v['global_max']>=global_max for v in controls)/len(controls),
        rolled_max_normal_cost=sum(v['rolled_max']>=rolled_max for v in controls)/len(controls),
        normals=controls))
result = dict(status='DIAGNOSTIC_CONTROLS_COMPLETE_NOT_METHOD', rows=rows,
    control_sha256=sha(control), base_result_sha256=sha(base_output), script_sha256=sha(Path(__file__)))
output.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:sum(r[k] for r in rows)/len(rows) for k in [
    'gt_local_normal_cost','original_top_normal_cost','global_max_normal_cost','rolled_max_normal_cost']}))
