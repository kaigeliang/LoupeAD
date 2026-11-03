"""Independent arithmetic audit of saved same-image matching development screen."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from common import OUT, save_json, sha256
from audit_depth_screen import ap_binary, auc_binary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    selection = json.loads((OUT / 'selection_manifest.json').read_text())
    labels = {r['image']: r['label'] == 'anomaly' for r in selection['samples']}
    rows = json.loads((run / 'scores.json').read_text())
    metrics = json.loads((run / 'analysis/metrics.json').read_text())
    patches = json.loads((run / 'analysis/patch_metrics.json').read_text())
    ret = json.loads((run / 'candidates.json').read_text())
    if len(rows) != 3360 or len(metrics) != 60 or len(patches) != 144 or len(ret) != 224:
        raise ValueError('COUNT_MISMATCH')
    if any(r['min_candidates'] < 8 or r['min_candidates'] > r['mean_candidates'] or r['mean_candidates'] > r['max_candidates'] or r['max_candidates'] >= r['kept_cells'] for r in ret):
        raise ValueError('INVALID_CANDIDATE_RECORD')
    image_errors, patch_errors = [], []
    for m in metrics:
        group = [r for r in rows if r['class_name'] == m['class'] and r['seed'] == m['seed'] and r['k'] == m['k'] and r['arm'] == m['arm']]
        dev = [r for r in group if r['role'] == 'development_query']
        cal = sorted(r['score'] for r in group if r['role'] == 'calibration')
        if len(dev) != 24 or len(cal) != 32:
            raise ValueError('GROUP_MISMATCH')
        y = np.array([labels[r['image']] for r in dev], dtype=bool)
        s = np.array([r['score'] for r in dev])
        threshold = cal[31]
        image_errors.extend([abs(auc_binary(y, s) - m['auroc']), abs(ap_binary(y, s) - m['ap']),
                             abs(float(np.mean(s[~y] > threshold)) - m['fpr']),
                             abs(float(np.mean(s[y] <= threshold)) - m['fnr'])])
    for p in patches:
        if p['status'] != 'OK':
            raise ValueError('UNIDENTIFIABLE_PATCH_GROUP')
        token = hashlib.sha256(p['image'].encode()).hexdigest()[:16]
        gt = np.load(run / f'gt_{token}.npz')['occupancy'].ravel() > 0
        maps = np.load(run / p['class'] / f"seed{p['seed']}" / f"k{p['k']}" / f'{token}.npz')
        for arm in ('global_1nn', 'self_nonlocal', 'self_random', 'max_nonlocal', 'max_random'):
            patch_errors.append(abs(ap_binary(gt, maps[arm]) - p[f'{arm}_ap']))
    max_image, max_patch = max(image_errors), max(patch_errors)
    if max_image > 1e-12 or max_patch > 1e-12:
        raise ValueError('INDEPENDENT_ARITHMETIC_MISMATCH')
    result = {'status': 'PASS', 'score_rows': len(rows), 'metric_groups': len(metrics),
              'patch_groups': len(patches), 'candidate_groups': len(ret),
              'max_image_metric_abs_error': max_image, 'max_patch_ap_abs_error': max_patch,
              'scope': 'Independent arithmetic over saved scores/maps and saved GT-grid occupancy. Does not independently reconstruct same-image self-match maps, preprocessing, GT occupancy, or encoder outputs.',
              'auditor_sha256': sha256(__file__), 'arithmetic_functions_sha256': sha256(Path(__file__).with_name('audit_depth_screen.py'))}
    save_json(run / 'analysis/independent_audit.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
