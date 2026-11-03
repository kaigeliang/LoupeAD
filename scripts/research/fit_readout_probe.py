"""Five-fold supervised feature diagnosis, not an anomaly detection method.

python fit_readout_probe.py PROTOCOL ENCODED_DIR NEW_OUTPUT_JSON
"""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name] = '6'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import sys
import time
import json
import hashlib
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

protocol, data, output = map(Path, sys.argv[1:])
assert not output.exists()
p = json.loads(protocol.read_text())
receipt = json.loads((data/'receipt.json').read_text())
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
assert sha(protocol) == receipt['protocol_sha256']
assert receipt['forward_count'] == len(p['cases']) == 1202
files = {r['image']:r for r in receipt['records']}
start = time.monotonic()
rows = []
yy,xx = np.mgrid[-1:1:32j,-1:1:32j]
coords = np.stack([xx,yy,xx*xx,yy*yy,xx*yy],axis=-1).reshape(1024,5)
checks = []
for category in sorted({r['category'] for r in p['cases']}):
    cases = [r for r in p['cases'] if r['category']==category]
    features = []; targets = []
    for r in cases:
        path = data/files[r['image']]['file']
        assert sha(path) == files[r['image']]['sha256']
        with np.load(path) as z:
            x = z['features'].astype(np.float64)
            y = (z['gt_fraction'].reshape(-1)>0).astype(np.float64)
        assert int(y.sum()) == files[r['image']]['positive_tokens']
        assert (0 < y.sum() < 1024) if r['label'] else y.sum()==0
        x /= np.linalg.norm(x,axis=1,keepdims=True)
        features.append(x.astype(np.float32)); targets.append(y)
    for arm in p['probe']['arms']:
        xs = []
        for x in features:
            if arm == 'unit_local_feature':
                xs.append(x)
            elif arm == 'unit_global_mean_feature_repeated':
                v = x.astype(np.float64).mean(0)
                v /= np.linalg.norm(v)
                xs.append(np.broadcast_to(v,(1024,384)))
            else:
                xs.append(coords)
        # Sufficient statistics per image: no held-out information enters fit.
        stats = []
        for x,y in zip(xs,targets):
            x = x.astype(np.float64)
            w = np.full(1024,1/1024)
            if y.any():
                w[y>0] = .5/y.sum(); w[y==0] = .5/(1024-y.sum())
            assert abs(w.sum()-1)<1e-12
            stats.append((x.T@(w[:,None]*x),w@x,x.T@(w*y),float(w@y)))
        for fold in range(5):
            train = [i for i,r in enumerate(cases) if r['fold']!=fold]
            test = [i for i,r in enumerate(cases) if r['fold']==fold]
            assert not set(train)&set(test)
            n = len(train)
            second = sum(stats[i][0] for i in train)/n
            mean = sum(stats[i][1] for i in train)/n
            cross = sum(stats[i][2] for i in train)/n
            ym = sum(stats[i][3] for i in train)/n
            variance = np.maximum(np.diag(second)-mean*mean,0)
            scale = np.sqrt(variance)
            scale[scale<1e-12] = 1
            covariance = (second-np.outer(mean,mean))/np.outer(scale,scale)
            rhs = (cross-mean*ym)/scale
            matrix = covariance+.01*np.eye(len(mean))
            coef = np.linalg.solve(matrix,rhs)
            residual = float(np.max(np.abs(matrix@coef-rhs)))
            assert residual<1e-8
            checks.append(dict(category=category,arm=arm,fold=fold,train_images=n,test_images=len(test),normal_equation_residual=residual))
            current = []
            for i in test:
                r = cases[i]; y = targets[i]
                score = ((xs[i]-mean)/scale)@coef+ym
                assert np.isfinite(score).all()
                auc = float(roc_auc_score(y,score)) if y.any() else None
                ap = float(average_precision_score(y,score)) if y.any() else None
                if arm == 'unit_global_mean_feature_repeated':
                    assert float(np.ptp(score))<1e-12
                    # Explicitly constant to avoid numerical ties being treated as evidence.
                    score[:] = score[0]
                    auc = .5 if y.any() else None
                    ap = float(y.mean()) if y.any() else None
                current.append(dict(image=r['image'],category=category,label=r['label'],fold=fold,persistent_miss=r['persistent_miss'],arm=arm,positive_tokens=int(y.sum()),token_auc=auc,token_ap=ap,score=float(np.sort(score)[-10:].mean()),maximum=float(score.max()),gt_maximum=float(score[y>0].max()) if y.any() else None))
            normals = [r for r in current if r['label']==0]
            for r in current:
                if r['label']:
                    r['normal_count'] = len(normals)
                    r['normal_at_or_above_score'] = sum(n['score']>=r['score'] for n in normals)
                    r['normal_max_at_or_above_gt_max'] = sum(n['maximum']>=r['gt_maximum'] for n in normals)
            rows.extend(current)
            assert time.monotonic()-start<1800, 'CPU diagnostic wall cap'
        print(json.dumps(dict(category=category,arm=arm,elapsed=time.monotonic()-start)),flush=True)
    del xs,features,stats
summaries = []
for category in sorted({r['category'] for r in rows}):
    for arm in p['probe']['arms']:
        for subset in ('all_anomalies','persistent_misses'):
            rs = [r for r in rows if r['category']==category and r['arm']==arm and r['label'] and (subset=='all_anomalies' or r['persistent_miss'])]
            summaries.append(dict(category=category,arm=arm,subset=subset,n=len(rs),median_token_auc=float(np.median([r['token_auc'] for r in rs])),mean_token_ap=float(np.mean([r['token_ap'] for r in rs])),image_cost_at_most_10pct=sum(r['normal_at_or_above_score']*10<=r['normal_count'] for r in rs),gt_max_cost_at_most_10pct=sum(r['normal_max_at_or_above_gt_max']*10<=r['normal_count'] for r in rs)))
result = dict(status='SUPERVISED_DEVELOPMENT_DIAGNOSIS_ONLY',protocol_sha256=sha(protocol),encoding_receipt_sha256=sha(data/'receipt.json'),script_sha256=sha(__file__),elapsed_seconds=time.monotonic()-start,checks=checks,summaries=summaries,rows=rows,limits=['Uses anomaly GT for fitting; not normal-only or a deployable proposal.','Image-disjoint folds are not verified independent source groups.','All data previously exposed development; no independent confirmation.','No hyperparameter selection, no baseline threshold change, no method GO.','GT max and token metrics are oracle diagnostic; low normal rank cost is not a calibrated deployment guarantee.'])
with output.open('x') as f:
    json.dump(result,f,indent=2);f.write('\n')
print(json.dumps(summaries),flush=True)
