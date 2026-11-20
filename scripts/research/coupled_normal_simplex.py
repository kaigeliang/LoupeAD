#!/usr/bin/env python3
"""Frozen normal-simplex screen. Prediction has no RGB/GT reader or training.

K normal source images provide one paired middle/deep vertex each. The two
layers share convex weights. Calibration is used only for image thresholds.
"""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import time
import traceback

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '2'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np

ARMS = ['raw_two_layer', 'joint_nearest', 'independent_simplex',
        'coupled_simplex', 'mismatched_simplex']


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(path, obj):
    with Path(path).open('x') as f:
        json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def residual_gram(q, vertices):
    q = np.asarray(q, dtype=np.float64)
    v = np.asarray(vertices, dtype=np.float64) - q[:, None, :]
    return np.einsum('nkd,nld->nkl', v, v, optimize=True)


def simplex(gram):
    """Enumerate all nonempty faces; solve equality KKT in FP64 on each.

    No ridge, normalization or fitted parameter. Singular faces use a fixed
    1e-12 SVD cutoff; vertices remain feasible even with duplicate candidates.
    """
    g = np.asarray(gram, dtype=np.float64)
    require(g.ndim == 3 and g.shape[1] == g.shape[2] and 1 <= g.shape[1] <= 4,
            'simplex gram shape')
    require(np.isfinite(g).all() and np.max(np.abs(g-g.transpose(0, 2, 1))) < 1e-9,
            'simplex gram finite/symmetric')
    n, k, _ = g.shape
    best = np.full(n, np.inf)
    weights = np.zeros((n, k))
    for size in range(1, k+1):
        for face in itertools.combinations(range(k), size):
            ix = np.asarray(face)
            sub = g[:, ix[:, None], ix]
            lhs = np.zeros((n, size+1, size+1))
            lhs[:, :size, :size] = sub
            lhs[:, :size, size] = 1
            lhs[:, size, :size] = 1
            rhs = np.zeros((n, size+1)); rhs[:, size] = 1
            sol = np.einsum('nij,nj->ni', np.linalg.pinv(lhs, rcond=1e-12), rhs)
            w = sol[:, :size]
            valid = (w.min(1) >= -1e-10) & (np.abs(w.sum(1)-1) <= 1e-8)
            w = np.maximum(w, 0)
            w /= np.maximum(w.sum(1, keepdims=True), 1e-300)
            value = np.einsum('ni,nij,nj->n', w, sub, w)
            take = valid & (value < best)
            best[take] = value[take]
            weights[take] = 0
            weights[np.ix_(take, ix)] = w[take]
    require(np.isfinite(best).all(), 'no feasible simplex face')
    gradient = np.einsum('nij,nj->ni', g, weights)
    violation = np.maximum(best - gradient.min(1), 0)
    require(float(violation.max()) <= 1e-8, 'simplex global KKT violation')
    require(best.min() >= -1e-9, 'negative residual')
    return np.maximum(best, 0), weights, violation


def reconstruction(qm, qd, pm, pd):
    gm, gd = residual_gram(qm, pm), residual_gram(qd, pd)
    shared, w, err = simplex((gm+gd)/4)
    m, wm, em = simplex(gm/2)
    d, wd, ed = simplex(gd/2)
    independent = (m+d)/2
    wrong_gm = residual_gram(qm, np.roll(pm, 1, axis=1))
    wrong, ww, ew = simplex((wrong_gm+gd)/4)
    vertex = np.diagonal((gm+gd)/4, axis1=1, axis2=2).min(1)
    require(np.max(independent-shared) <= 1e-8, 'independent bound')
    require(np.max(shared-vertex) <= 1e-8, 'vertex bound')
    return dict(coupled_simplex=shared, independent_simplex=independent,
                mismatched_simplex=wrong, vertex=vertex, weights=w,
                mid_weights=wm, deep_weights=wd, wrong_weights=ww,
                max_kkt=float(max(err.max(), em.max(), ed.max(), ew.max())))


def nearest_per_source(q, bank, intervals, torch):
    result = []
    for begin, end in intervals:
        rows = []
        for off in range(0, len(q), 256):
            x = q[off:off+256]
            xx = (x*x).sum(1, keepdim=True)
            best = torch.full((len(x),), float('inf'), device=x.device)
            index = torch.zeros(len(x), dtype=torch.int64, device=x.device)
            for start in range(begin, end, 4096):
                b = bank[start:min(start+4096, end)]
                dist = (xx+(b*b).sum(1)[None, :]-2*x@b.T)/4
                val, ind = dist.min(1)
                take = val < best
                index[take] = start+ind[take]
                best = torch.minimum(best, val)
            rows.append(index.cpu().numpy())
        result.append(np.concatenate(rows))
    return np.stack(result, 1)


def predict(protocol, output):
    p = read(protocol)
    require(p['status'] == 'FROZEN' and p['arms'] == ARMS, 'protocol state/arms')
    require(sha(__file__) == p['runner_sha256'], 'runner identity')
    require(not output.exists(), 'new output required')
    output.mkdir(parents=True); (output/'maps').mkdir()
    start = time.monotonic()
    parent = Path(p['source_run'])
    for name, h in p['parent_sha256'].items():
        require(sha(parent/name) == h, 'parent '+name)
    manifest = read(parent/'predictions/manifest.json')
    require(len(manifest) == 504, '504 calibration/query records')
    feature_rows = {r['file']: r for r in read(parent/'feature_manifest.json')}
    bank_rows = read(parent/'bank_manifest.json')
    import torch
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    require(torch.cuda.is_available(), 'GPU matching expected')
    torch.cuda.reset_peak_memory_stats()
    bindings = {}; checked = set(); rows = []; match_s = 0.; solve_s = 0.; max_kkt = 0.

    def verify(path, h):
        if str(path) not in checked:
            require(sha(path) == h, 'asset '+str(path))
            bindings[str(path)] = h; checked.add(str(path))

    def guard():
        require(time.monotonic()-start < p['wall_seconds'], 'wall cap')
        require(torch.cuda.max_memory_allocated() <= p['gpu_bytes'], 'GPU cap')

    for cls in p['classes']:
        for seed in p['seeds']:
            br = next(x for x in bank_rows if x['class_name'] == cls and x['seed'] == seed)
            verify(parent/br['file'], br['sha256'])
            with np.load(parent/br['file']) as z:
                bm, bd = z['mid'], z['deep']
            require(bm.shape == bd.shape and bm.shape[1] == 384, 'bank shape')
            intervals = []; source_names = []; offset = 0
            for block in br['blocks']:
                name = block['image']
                f = block['feature_file']; verify(parent/f, feature_rows[f]['sha256'])
                with np.load(parent/f) as z:
                    v = z['mid']; n = len(v)
                    require(np.array_equal(bm[offset:offset+n], v) and
                            np.array_equal(bd[offset:offset+n], z['deep']), 'bank block identity')
                if not source_names or source_names[-1] != name:
                    require(name not in source_names, 'noncontiguous reference source')
                    source_names.append(name); intervals.append([offset, offset])
                offset += n; intervals[-1][1] = offset
            require(len(intervals) == 4 and offset == len(bm), 'four original reference sources')
            bank = torch.from_numpy(np.concatenate([bm, bd], axis=1)).cuda()
            records = sorted((r for r in manifest if r['class_name'] == cls and r['seed'] == seed),
                             key=lambda r: (r['role'] != 'cal', r['id']))
            for r in records:
                guard(); pf = parent/'predictions'/r['file']; verify(pf, r['sha256'])
                ff = parent/r['feature_file']; verify(ff, feature_rows[r['feature_file']]['sha256'])
                with np.load(pf) as z:
                    keep = z['keep'].astype(bool); grids = z['grid_scores']; hw = z['grid_hw']
                    official = float(z['image_scores'][0])
                    require(abs(np.sort(grids[0].ravel())[-int(grids[0].size*.01):].mean()-official) < 1e-12,
                            'official readout parity')
                with np.load(ff) as z:
                    qm, qd = z['mid'][keep], z['deep'][keep]
                require(len(qm) > 0 and qm.shape == qd.shape, 'query shape')
                for a in (qm, qd):
                    require(np.isfinite(a).all() and np.max(np.abs(np.linalg.norm(a, axis=1)-1)) < 2e-5,
                            'unit query features')
                query = torch.from_numpy(np.concatenate([qm, qd], axis=1)).cuda()
                torch.cuda.synchronize(); t0 = time.monotonic()
                indices = nearest_per_source(query, bank, intervals, torch)
                torch.cuda.synchronize(); match_s += time.monotonic()-t0
                t0 = time.monotonic(); got = reconstruction(qm, qd, bm[indices], bd[indices])
                solve_s += time.monotonic()-t0; max_kkt = max(max_kkt, got['max_kkt'])
                require(np.max(np.abs(got['vertex']-grids[3].ravel()[keep])) <= 2e-5,
                        'joint nearest replay')
                deep = grids[0].astype(np.float64)
                mid = np.maximum(2*grids[1].astype(np.float64)-deep, 0)
                maps = np.zeros((len(ARMS), keep.size), dtype=np.float64)
                maps[0] = np.sqrt(deep*mid).ravel(); maps[1] = grids[3].ravel()
                for j, arm in enumerate(ARMS[2:], 2):
                    maps[j, keep] = got[arm]
                name = r['file']; dest = output/'maps'/name
                np.savez_compressed(dest, maps=maps.reshape((len(ARMS), *hw)), keep=keep,
                    indices=indices, intervals=np.asarray(intervals), weights=got['weights'],
                    mid_weights=got['mid_weights'], deep_weights=got['deep_weights'],
                    wrong_weights=got['wrong_weights'])
                rows.append(dict(id=r['id'], image=r['image'], class_name=cls, seed=seed,
                    role=r['role'], official_score=official,
                    scores=maps.max(1).tolist(), witnesses=maps.argmax(1).tolist(),
                    file='maps/'+name, sha256=sha(dest), parent_prediction=r['file'],
                    feature_file=r['feature_file'], bank_file=br['file'], grid_hw=hw.tolist(),
                    source_names=source_names))
                del query
            del bank
            guard()
            print(json.dumps(dict(class_name=cls, seed=seed, records=len(rows),
                                  seconds=time.monotonic()-start)), flush=True)
    require(len(rows) == 504, 'output count')
    thresholds = []
    for cls in p['classes']:
        for seed in p['seeds']:
            cal = [r for r in rows if r['class_name'] == cls and r['seed'] == seed and r['role'] == 'cal']
            require(len(cal) == 20, 'cal20')
            thresholds.append(dict(class_name=cls, seed=seed, cal_ids=[r['id'] for r in cal],
                official=float(np.quantile([r['official_score'] for r in cal], .95, method='linear')),
                rescue=dict(zip(ARMS, np.max([r['scores'] for r in cal], axis=0).tolist()))))
    save(output/'predictions.json', rows); save(output/'thresholds.json', thresholds)
    for path, h in bindings.items():
        require(sha(path) == h, 'asset mutated '+path)
    guard()
    save(output/'prediction_seal.json', dict(status='SEALED_BEFORE_LABEL_EVALUATION',
        protocol_sha256=sha(protocol), runner_sha256=sha(__file__),
        predictions_sha256=sha(output/'predictions.json'), thresholds_sha256=sha(output/'thresholds.json'),
        input_sha256=bindings, records=len(rows), encoder_forwards=0, training_updates=0,
        GT_decodes=0, fit_images=0, nearest_source_searches=504*4,
        elapsed_seconds=time.monotonic()-start, matching_seconds=match_s,
        reconstruction_seconds=solve_s, max_kkt_violation=max_kkt,
        peak_gpu_bytes=torch.cuda.max_memory_allocated(), gpu=torch.cuda.get_device_name(),
        timing_scope='shared GPU matching plus CPU solver and IO; excludes cached encoder, not standalone end-to-end'))


def selftest():
    from scipy.optimize import minimize
    rng = np.random.default_rng(20261103)
    checks = 0
    for k in range(1, 5):
        for case in range(12):
            v = rng.normal(size=(k, 7)); q = rng.normal(size=7)
            if case == 0 and k > 1:
                v[1] = v[0]
            if case == 1:
                q = v.mean(0)
            g = residual_gram(q[None], v[None])
            val, w, _ = simplex(g)
            ref = minimize(lambda x: np.linalg.norm(x@v-q)**2, np.full(k, 1/k),
                jac=lambda x: 2*(x@v-q)@v.T, bounds=[(0, 1)]*k,
                constraints={'type':'eq', 'fun':lambda x:x.sum()-1,
                             'jac':lambda x:np.ones(k)},
                method='SLSQP', options={'ftol':1e-12, 'maxiter':300})
            require(abs(val[0]-ref.fun) < 2e-7 and abs(w.sum()-1) < 1e-9, 'synthetic SLSQP parity')
            checks += 1
    qm, qd = rng.normal(size=(9, 8)), rng.normal(size=(9, 8))
    pm, pd = rng.normal(size=(9, 4, 8)), rng.normal(size=(9, 4, 8))
    r = reconstruction(qm, qd, pm, pd)
    for key in ('coupled_simplex', 'independent_simplex'):
        require(np.isfinite(r[key]).all(), 'finite reconstruction')
    # Same middle and deep geometry: shared/independent objectives coincide.
    r = reconstruction(qm, qm, pm, pm)
    require(np.max(np.abs(r['coupled_simplex']-r['independent_simplex'])) < 1e-9, 'identical layers')
    print(json.dumps(dict(status='PASS', optimizer_cases=checks, degeneracy_and_bounds='PASS')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['selftest', 'predict'])
    parser.add_argument('--protocol', type=Path)
    parser.add_argument('--output', type=Path)
    a = parser.parse_args()
    if a.mode == 'selftest':
        selftest()
    else:
        try:
            predict(a.protocol, a.output)
        except Exception as exc:
            if a.output and a.output.exists() and not (a.output/'failure.json').exists():
                save(a.output/'failure.json', dict(status='FAILED', error=repr(exc), traceback=traceback.format_exc()))
            raise
