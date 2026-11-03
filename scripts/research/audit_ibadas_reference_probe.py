"""CPU double-precision distance spot-check and aggregate gate replay.

Usage: python audit_ibadas_reference_probe.py RUN_ROOT OUTPUT.json
"""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

root=Path(sys.argv[1]); out=Path(sys.argv[2])
receipt=json.loads((root/'scores/score_complete.json').read_text())
manifest=json.loads((root/'source/manifest.json').read_text())
result=json.loads((root/'result.json').read_text())
checks=[]
for g in receipt['score_groups']:
    scene=next(s for s in manifest['scenes'] if s['scene']==g['scene'])
    banks=next(b for b in scene['banks'] if b['seed']==g['seed'])
    def feature(path):
        rec=receipt['feature_files'][path]; p=root/'scores'/rec['path']
        assert hashlib.sha256(p.read_bytes()).hexdigest()==rec['sha256']
        return np.load(p).astype(np.float64)
    bank=np.concatenate([feature(p) for p in banks[g['arm']]])
    distances=np.load(root/'scores'/g['path'])
    worst=0.
    for index in [0,g['calibration_n'],len(g['images'])-1]:
        q=feature(g['images'][index])
        for token in [0,146,292,438,584,730,876,1023]:
            expected=1-np.clip((bank*q[token]).sum(axis=1).max(),-1,1)
            worst=max(worst,abs(expected-float(distances[index,token])))
    assert worst<2e-6,(g['path'],worst)
    checks.append(dict(path=g['path'],max_abs_error=worst,token_checks=24))
rows=result['rows']; totals={}
for arm in ['A','B','D']:
    rs=[r for r in rows if r['arm']==arm]
    totals[arm]=dict(normal_fp=sum(bool(r['alert']) and not r['label'] for r in rs),
        residual_tp=sum(bool(r['alert']) and bool(r['label']) for r in rs),
        residual_localized=sum(bool(r['residual_hit']) for r in rs),
        normal_n=sum(not r['label'] for r in rs),residual_n=sum(r['label'] for r in rs))
assert totals==result['totals']
assert len(rows)==92*3*3 and len(checks)==54
secondary=all(totals['D']['normal_fp']<=totals[c]['normal_fp'] and
              totals['D']['residual_tp']>=totals[c]['residual_tp'] for c in ['A','B'])
assert secondary==result['secondary_pass']
evidence=dict(status='PASS',distance_checks=checks,token_checks=sum(x['token_checks'] for x in checks),
    decision_rows=len(rows),totals=totals,secondary_pass=secondary,
    result_sha256=hashlib.sha256((root/'result.json').read_bytes()).hexdigest(),
    scope='CPU float64 spot-check of all54 banks; aggregate decisions replay. Not independent model/GT reconstruction.')
with out.open('x') as f:json.dump(evidence,f,indent=2);f.write('\n')
print('PASS',evidence['token_checks'],evidence['decision_rows'])
