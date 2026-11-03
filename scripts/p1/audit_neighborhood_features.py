"""Synthetic edge, association and normalization invariants for feature construction."""
import json
import numpy as np
from neighborhood_features import describe
from common import sha256

rng = np.random.default_rng(1027)
h, w, d = 5, 7, 13
x = rng.normal(size=(h*w, d)).astype(np.float32)
a = describe(x, (h, w))
scale = np.sqrt(2.0)
center, pair, shifted = a['global_1nn'], a['paired'], a['shifted_pair']
np.testing.assert_allclose(pair[:, :d]*scale, center, atol=3e-7)
np.testing.assert_allclose(shifted[:, :d]*scale, center, atol=3e-7)
expected = np.roll((pair[:, d:]*scale).reshape(h,w,d), (h//2,w//2), (0,1)).reshape(h*w,d)
np.testing.assert_allclose(shifted[:, d:]*scale, expected, atol=3e-7)
grid = center.reshape(h,w,d)
manual = np.mean([grid[max(0,min(h-1,dy)),max(0,min(w-1,dx))] for dy in (-1,0,1)
                  for dx in (-1,0,1) if (dy,dx)!=(0,0)], axis=0)
manual /= np.linalg.norm(manual)
np.testing.assert_allclose(pair[0, d:]*scale, manual, atol=3e-7)
for feature in a.values():
    np.testing.assert_allclose(np.linalg.norm(feature,axis=1), 1, atol=4e-7)
print(json.dumps({'status':'PASS','checks':['edge-replication','unchanged-centers','exact-shift-permutation','unit-norm'],
                  'grid':[h,w,d], 'seed':1027, 'feature_sha256':sha256(__import__('neighborhood_features').__file__),
                  'audit_sha256':sha256(__file__)},indent=2))
