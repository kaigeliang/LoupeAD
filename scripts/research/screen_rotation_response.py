"""Read-only CPU screen of joint rotation responses; no encoder or GT masks.

Run with --protocol FILE --output NEW_FILE. Inputs are immutable crosslayer
distance caches. This is an image-level development screen, not a new method.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def auc(labels, scores):
    a = scores[labels == 1][:, None]
    n = scores[labels == 0][None, :]
    return float(((a > n) + .5 * (a == n)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--protocol', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    assert not args.output.exists()
    p = json.loads(args.protocol.read_text())
    root = Path(p['cache'])
    assert sha(root/'manifest.json') == p['manifest_sha256']
    rows = json.loads((root/'manifest.json').read_text())
    features = []
    for row in rows:
        f = root/row['file']
        assert sha(f) == row['sha256']
        with np.load(f) as z:
            v = z['deep_min'].astype(np.float64) / z['scales'][:, 0, None, None, None]
            # Same keep and top-1% cardinality for each view and averaged map.
            v = np.where(z['keep'][None, None], v, 0).reshape(3, 4, -1)
            k = max(1, int(np.ceil(v.shape[-1] * .01)))
            x = np.sort(v, axis=-1)[..., -k:].mean(-1)
            mean_map = np.sort(v.mean(1), axis=-1)[:, -k:].mean(-1)
        assert x.shape == (3, 4) and np.isfinite(x).all()
        features.append((row, x, mean_map))
    results, observations, fits = [], [], []
    for cls in sorted({r['class_name'] for r in rows}):
        group = [f for f in features if f[0]['class_name'] == cls]
        for si, seed in enumerate(p['seeds']):
            x = np.array([f[1][si] for f in group])
            roles = np.array([f[0]['role'] for f in group])
            fit, cal, query = roles == 'fit', roles == 'cal', roles == 'query'
            assert fit.sum() == cal.sum() == 16 and query.sum() == 48
            assert all(f[0]['label'] == 0 for f in group if f[0]['role'] != 'query')
            scores = dict(score_mean=x.mean(1), score_max=x.max(1), score_std=x.std(1),
                          map_mean=np.array([f[2][si] for f in group]))
            for name, xx in [('joint', x), ('contrast', x-x.mean(1, keepdims=True))]:
                center = xx[fit].mean(0)
                cov = np.cov(xx[fit], rowvar=False)
                diag = np.diag(np.diag(cov))
                ridge = max(float(np.trace(cov)/4)*1e-6, 1e-12)
                regularized = .5*cov + .5*diag + ridge*np.eye(4)
                delta = xx-center
                scores[name] = np.einsum('ni,ij,nj->n', delta, np.linalg.inv(regularized), delta)
                scores[name+'_diag'] = (delta**2/(np.diag(diag)+ridge)).sum(1)
                fits.append(dict(class_name=cls, seed=seed, kind=name, center=center.tolist(),
                                 covariance=cov.tolist(), ridge=ridge))
            # Labels are used only after all scores and normal parameters exist.
            y = np.array([f[0]['label'] for f in group])[query]
            assert (y == 0).sum() == (y == 1).sum() == 24
            for arm, s in scores.items():
                assert np.isfinite(s).all()
                threshold = float(s[cal].max())
                pred = s[query] > threshold
                results.append(dict(class_name=cls, seed=seed, arm=arm, auroc=auc(y, s[query]),
                                    FP=int(pred[y == 0].sum()), FN=int((~pred[y == 1]).sum()), threshold=threshold))
                for f, value in zip([f for f in group if f[0]['role'] == 'query'], s[query]):
                    observations.append(dict(image=f[0]['image'], class_name=cls, seed=seed,
                                             label=f[0]['label'], arm=arm, score=float(value)))
    args.output.write_text(json.dumps(dict(status='COMPLETED_IMAGE_LEVEL_DEVELOPMENT_SCREEN',
        protocol_sha256=sha(args.protocol), source_sha256=sha(__file__), cache_files_checked=len(rows),
        new_forwards=0, results=results, fits=fits, observations=observations,
        limits=p['limits']), indent=2)+'\n')


if __name__ == '__main__':
    main()
