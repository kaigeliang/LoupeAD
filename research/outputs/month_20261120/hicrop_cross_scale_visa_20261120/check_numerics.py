"""Independent small CPU checks for crop geometry, ridge fits and tied ROC endpoints."""

from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
import torch
import torch.nn.functional as F

from evaluate import ARMS, matched, roc_counts, verify_matched, write_json
from pairing import aligned_features, fit_predictors, reference_statistics, target_permutation


def geometry_check(rng):
    w, h = 1284, 1167
    cw, ch = round(4*w/7), round(4*h/7)
    boxes = [(i, j, i+cw, j+ch) for j in (0,h-ch) for i in (0,w-cw)]
    tokens = F.normalize(torch.from_numpy(rng.normal(size=(5,1024,768)).astype("float32")), dim=-1)
    x, y = aligned_features(tokens, (w,h), boxes)
    assert torch.equal(y, tokens[1:].reshape(-1,768))
    whole = tokens[0].numpy().reshape(32,32,768)

    def neighborhood(iy, ix):
        neighbors = [whole[a,b] for a in range(max(0,iy-1),min(32,iy+2))
                     for b in range(max(0,ix-1),min(32,ix+2)) if (a,b) != (iy,ix)]
        return np.mean(neighbors, axis=0, dtype=np.float64)

    errors = []
    for v, (left, top, right, bottom) in enumerate(boxes):
        for row, col in [(0,0),(0,31),(31,0),(31,31),(10,5),(17,23)]:
            gx = np.clip((left+(col+.5)*(right-left)/32)*32/w-.5,0,31)
            gy = np.clip((top+(row+.5)*(bottom-top)/32)*32/h-.5,0,31)
            ix, iy = int(gx), int(gy)
            dx, dy = gx-ix, gy-iy
            z = sum(wx*wy*neighborhood(a,b)
                    for b,wx in [(ix,1-dx),(min(31,ix+1),dx)]
                    for a,wy in [(iy,1-dy),(min(31,iy+1),dy)])
            expected = z / np.linalg.norm(z)
            errors.append(float(np.max(np.abs(x[v*1024+row*32+col].numpy()-expected))))
    assert max(errors) < 1e-6
    return max(errors)


def regression_check(rng):
    xs, ys, shuffled, statistics = [], [], [], []
    for name in ["normal_a","normal_b"]:
        x, y = [rng.normal(size=(4096,12)).astype("float32") for _ in range(2)]
        p = target_permutation(name)
        assert np.array_equal(np.sort(p), np.arange(4096))
        assert (p != np.arange(4096)).all() and (p//1024 == np.arange(4096)//1024).all()
        xs.append(x)
        ys.append(y)
        shuffled.append(y[p])
        statistics.append(reference_statistics(torch.from_numpy(x), torch.from_numpy(y), name))
    weights, bias, alpha = fit_predictors(statistics)
    design = np.concatenate(xs).astype("float64")
    ref_alpha = np.square(design-design.mean(0)).sum()/design.shape[1]
    assert abs(alpha-ref_alpha) < 1e-8
    q = rng.normal(size=(31,12))
    errors = []
    for i, target in enumerate([ys, shuffled]):
        other = Ridge(alpha=ref_alpha, solver="svd").fit(design, np.concatenate(target).astype("float64"))
        errors.append(float(np.max(np.abs((q @ weights[i].numpy()+bias[i].numpy())-other.predict(q)))))
    assert max(errors) < 1e-6
    return max(errors)


def ties_check(rng):
    count = 0
    for n in (20,50,101):
        y = np.arange(n+40) >= n
        for rep in range(10):
            scores = {a: rng.integers(0, 7+rep, len(y)) for a in ARMS}
            curves = {a: roc_counts(y, v) for a,v in scores.items()}
            for cap in (0,n//20,n//3,n):
                fp, tps = matched(curves, cap)
                for a in ARMS:
                    verify_matched(y, scores[a], fp, tps[a])
                count += 1
    return count


if __name__ == "__main__":
    torch.set_num_threads(2)
    random = np.random.default_rng(20261120)
    results = dict(max_geometry_error=geometry_check(random), max_ridge_prediction_error=regression_check(random),
                   tied_roc_budget_examples=ties_check(random))
    write_json(Path(__file__).resolve().parent/"numeric_checks.json", results)
    print(results)
