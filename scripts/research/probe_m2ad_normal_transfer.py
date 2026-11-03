"""Normal-only, identity-held-out illumination transfer. PROTOCOL RECEIPT CACHE OUTPUT."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image

pp, rp, cache, output = map(Path, sys.argv[1:])
p, receipt = json.loads(pp.read_text()), json.loads(rp.read_text())
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
assert receipt['protocol_sha256'] == sha(pp)
assert receipt['status'] == 'RANGE_CRC_VERIFIED_PIXELS_PENDING'
images = {}
for row in receipt['members']:
    f = cache / row['path']
    assert sha(f) == row['sha256']
    im = Image.open(f)
    assert im.size == (1024, 1024) and im.mode == 'RGB'
    key = (f.parent.name, f.stem[-2:])
    images[key] = np.asarray(im.resize((128, 128), Image.Resampling.BOX), dtype=np.float64) / 255
a = p['analysis']
fit, held = a['fit_ids'], a['heldout_ids']
mask = np.mean([images[(i, '01')] for i in fit], axis=(0, 3)) > 0.1
assert mask.sum() > 0
rows = []
for illumination in [f'{j:02d}' for j in range(2, 11)]:
    bases = np.stack([images[(i, '01')] for i in fit])
    targets = np.stack([images[(i, illumination)] for i in fit])
    delta = (targets - bases).mean(axis=0)
    coefficients = []
    for c in range(3):
        x, y = bases[:, :, :, c][:, mask].ravel(), targets[:, :, :, c][:, mask].ravel()
        coefficients.append(np.linalg.lstsq(np.column_stack([x, np.ones_like(x)]), y, rcond=None)[0])
    for specimen in held:
        base, target = images[(specimen, '01')], images[(specimen, illumination)]
        affine = np.stack([base[:, :, c] * coefficients[c][0] + coefficients[c][1] for c in range(3)], axis=-1)
        predictions = {'identity': base, 'global_channel_affine': affine, 'spatial_additive_mean_delta': base + delta}
        metrics = {}
        for name, pred in predictions.items():
            # All arms receive identical physical range clipping.
            error = (np.clip(pred, 0, 1) - target) ** 2
            metrics[name] = {'foreground_mse': float(error[mask].mean()), 'full_frame_mse': float(error.mean())}
        rows.append({'specimen': specimen, 'illumination': illumination, 'metrics': metrics})
summary = {}
for specimen in held:
    summary[specimen] = {arm: float(np.mean([r['metrics'][arm]['foreground_mse'] for r in rows if r['specimen'] == specimen])) for arm in predictions}
wins = sum(r['metrics']['spatial_additive_mean_delta']['foreground_mse'] < r['metrics']['global_channel_affine']['foreground_mse'] for r in rows)
passes = all(s['spatial_additive_mean_delta'] <= .9 * min(s['identity'], s['global_channel_affine']) for s in summary.values()) and wins >= 12
result = {'status': 'NORMAL_TRANSFER_GATE_PASS_NOT_METHOD_GO' if passes else 'RAW_RGB_TRANSFER_RECIPE_STOP', 'protocol_sha256': sha(pp), 'script_sha256': sha(Path(__file__)), 'download_receipt_sha256': sha(rp), 'foreground_pixels': int(mask.sum()), 'summary': summary, 'spatial_vs_affine_pair_wins': wins, 'rows': rows, 'limits': p['limits'], 'alignment': a['alignment']}
output.write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps({k: v for k, v in result.items() if k != 'rows'}, indent=2))
