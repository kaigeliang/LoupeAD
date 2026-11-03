"""Independently refit saved RGB descriptors with sklearn Ridge.

Usage: script RESULT PROTOCOL SOURCE_PROTOCOL PRODUCER_SCRIPT NEW_AUDIT
Does not reread RGB or independently verify their descriptor extraction.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '4'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import sys
import json
import hashlib
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score, average_precision_score

result, protocol, source, producer, out = map(Path, sys.argv[1:])
assert not out.exists()
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
r = json.loads(result.read_text())
for key,path in [('protocol_sha256',protocol),('source_sha256',source),('script_sha256',producer)]:
    assert r[key] == sha(path)
p = json.loads(protocol.read_text())
cases = json.loads(source.read_text())['cases']
assert [c['image'] for c in cases] == r['feature_image_order']
assert len(r['rows']) == 2404 and len(r['models']) == 60
by_image = {c['image']:c for c in cases}
errors = []
for m in r['models']:
    ids = [i for i,c in enumerate(cases) if c['category']==m['category']]
    x = np.array(r['features'][m['arm']])[ids]
    y = np.array([cases[i]['label'] for i in ids])
    tr = np.array([cases[i]['fold']!=m['fold'] for i in ids])
    mean, scale = x[tr].mean(0), x[tr].std(0)
    scale[scale<1e-12] = 1
    # Independent sklearn SVD solver; mean-loss lambda translates to n*lambda.
    fit = Ridge(alpha=.01*tr.sum(),solver='svd').fit((x[tr]-mean)/scale,y[tr])
    saved = {v['image']:v for v in r['rows'] if v['category']==m['category'] and v['arm']==m['arm'] and v['fold']==m['fold']}
    pred = fit.predict((x[~tr]-mean)/scale)
    for i,score in zip(np.array(ids)[~tr],pred):
        errors.append(abs(float(score)-saved[cases[i]['image']]['score']))
assert max(errors)<1e-8
rank_checks = 0
for v in r['rows']:
    c = by_image[v['image']]
    assert all(v[k]==c[k] for k in ('category','label','fold','persistent_miss'))
    if v['label']:
        normal = [n for n in r['rows'] if n['category']==v['category'] and n['arm']==v['arm'] and n['fold']==v['fold'] and not n['label']]
        assert len(normal)==v['normal_count']
        assert sum(n['score']>=v['score'] for n in normal)==v['normal_at_or_above']
        rank_checks += 1
eligible = []
for s in r['summaries']:
    vs = [v for v in r['rows'] if v['category']==s['category'] and v['arm']==s['arm']]
    for field,fn in [('auc',roc_auc_score),('ap',average_precision_score)]:
        assert abs(fn([v['label'] for v in vs],[v['score'] for v in vs])-s[field])<1e-12
    if s['arm']=='pooled_four_corners' and s['auc']>=.8 and s['mean_fold_auc']>=.75 and s['corner_gt_overlap_images']==0:
        eligible.append(s['category'])
assert eligible==r['eligible_categories']
assert (len(eligible)>=3)==(r['status']=='DIAGNOSTIC_FOLLOWUP')
receipt=dict(status='PASS',result_sha256=sha(result),audit_script_sha256=sha(__file__),models_refit=60,predictions_checked=len(errors),max_prediction_difference=max(errors),rank_checks=rank_checks,summary_auc_ap_checks=24,eligible_categories=eligible,limits=['Saved-descriptor independent SVD fit; raw RGB descriptors and mask overlap not independently re-extracted.','Not source-group validation or causal dependence test.'])
out.write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
