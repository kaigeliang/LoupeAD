"""Audit whether additive illumination correction adds evidence to matched references.

Usage: python audit_m2ad_transfer_equivalence.py REPO_ROOT OUTPUT
No fitting, thresholds, new downloads, model inference, or GT use.
"""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image

root, output = map(Path, sys.argv[1:])
evidence = root / 'research/outputs/crossworktree_direction_audit_v1'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
protocol = json.loads((evidence / 'm2ad_normal_transfer_protocol.json').read_text())
arrays = {}
input_receipts = {}
for receipt_name, cache_name in [('m2ad_normal_transfer_download.json', 'm2ad_normal_transfer'), ('m2ad_content_receipt.json', 'm2ad_content')]:
    rp = evidence / receipt_name
    receipt = json.loads(rp.read_text())
    input_receipts[receipt_name] = sha(rp)
    assert receipt['status'] == 'RANGE_CRC_VERIFIED_PIXELS_PENDING'
    for member in receipt['members']:
        if '/GT/' in member['path']:
            continue
        path = root / 'cache/extended_failure_screen' / cache_name / member['path']
        assert sha(path) == member['sha256']
        im = Image.open(path)
        assert im.mode == 'RGB' and im.size == (1024, 1024)
        arrays[(path.parent.name, path.stem[-2:])] = np.asarray(im.resize((128, 128), Image.Resampling.BOX), dtype=np.float64) / 255
fit = protocol['analysis']['fit_ids']
queries = protocol['analysis']['heldout_ids'] + ['bending_1_036']
baseline = np.stack([arrays[i, '01'] for i in fit])
mu0 = baseline.mean(0)
rows = []
for illumination in [f'{j:02d}' for j in range(1, 11)]:
    refs = np.stack([arrays[i, illumination] for i in fit])
    mul = refs.mean(0)
    delta = (refs - baseline).mean(0)
    for specimen in queries:
        q = arrays[specimen, illumination]
        # Proposed single-query extension: transport q to base illumination.
        corrected = q - delta
        direct = q - mul
        corrected_residual = corrected - mu0
        # Clipping is a separate nonlinear operation, not additional evidence.
        clipped_residual = np.clip(corrected, 0, 1) - mu0
        transported_reference = mu0 + delta
        clipped_ref_residual = q - np.clip(transported_reference, 0, 1)
        rows.append({'specimen': specimen, 'illumination': illumination,
                     'signed_residual_max_error': float(np.max(np.abs(corrected_residual-direct))),
                     'mean_abs_map_max_error': float(np.max(np.abs(np.abs(corrected_residual).mean(2)-np.abs(direct).mean(2)))),
                     'clipped_reference_max_error': float(np.max(np.abs(clipped_ref_residual-direct))),
                     'query_clip_changed_values': int(np.sum(corrected != np.clip(corrected, 0, 1))),
                     'query_clip_residual_max_change': float(np.max(np.abs(clipped_residual-direct)))})
worst = max(r['signed_residual_max_error'] for r in rows)
assert worst < 1e-12
result = {'status': 'ADDITIVE_SINGLE_QUERY_EXTENSION_EQUIVALENT_STOP',
          'script_sha256': sha(Path(__file__)), 'input_receipts': input_receipts,
          'identity': '(q - (mean_R_light - mean_R_base)) - mean_R_base = q - mean_R_light',
          'query_count': len(rows), 'normal_queries': 20, 'anomalous_queries': 10,
          'max_signed_residual_error': worst, 'rows': rows,
          'scope': 'Only proposed linear mean-template single-query extension; earlier paired normal reconstruction result remains valid. No inference about arbitrary nonlinear encoders or illumination-aware models.',
          'decision': 'Do not advance this additive extension to defect detection as a new method. Exact matched-illumination mean reference already uses the same donor RGB. Query clipping changes the operation and is not defect-preservation evidence.',
          'unresolved': ['Whether a distinct normal-only signal can protect illumination-dependent defects.', 'Single-image VisA benefit and novelty remain unproven.']}
output.write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k != 'rows'}, indent=2))
