"""Independent arithmetic audit of saved development depth-screen summaries."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from common import OUT, save_json, sha256


def ap_binary(labels, scores):
    order = np.argsort(-scores, kind='stable')
    labels, scores = labels[order], scores[order]
    positives = int(labels.sum())
    if positives == 0:
        raise ValueError('AP_REQUIRES_POSITIVES')
    ends = np.r_[np.flatnonzero(scores[:-1] != scores[1:]), len(scores) - 1]
    cumulative = np.cumsum(labels)[ends]
    return float(np.sum(np.diff(np.r_[0, cumulative]) / positives * cumulative / (ends + 1)))


def auc_binary(labels, scores):
    pos, neg = scores[labels], scores[~labels]
    if not len(pos) or not len(neg):
        raise ValueError('AUC_REQUIRES_BOTH_CLASSES')
    return float(((pos[:, None] > neg[None, :]).sum() + .5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))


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
    if len(rows) != 2688 or len(metrics) != 48 or len(patches) != 288:
        raise ValueError('COUNT_MISMATCH')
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
        for arm in ('L6', 'L12'):
            patch_errors.append(abs(ap_binary(gt, maps[arm]) - p[f'{arm}_ap']))
    max_image, max_patch = max(image_errors), max(patch_errors)
    if max_image > 1e-12 or max_patch > 1e-12:
        raise ValueError('INDEPENDENT_ARITHMETIC_MISMATCH')
    result = {'status': 'PASS', 'score_rows': len(rows), 'metric_groups': len(metrics),
              'patch_groups': len(patches), 'max_image_metric_abs_error': max_image,
              'max_patch_ap_abs_error': max_patch,
              'scope': 'Independent arithmetic over saved scores/maps and saved GT-grid occupancy; does not independently reconstruct image preprocessing, masks or feature extraction.',
              'auditor_sha256': sha256(__file__)}
    save_json(run / 'analysis/independent_audit.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
