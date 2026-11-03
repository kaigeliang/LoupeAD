"""Recompute saved transfer predictions with folded affine coefficients.

RESULT BASE_PROTOCOL CACHE NEW_AUDIT; checks all rows, not a refit.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
import sys,json,hashlib
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
rp,bp,data,out=map(Path,sys.argv[1:]);assert not out.exists()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
r=json.loads(rp.read_text());p=json.loads(bp.read_text())
cases={x['image']:x for x in p['cases']}
files={x['image']:x for x in json.loads((data/'receipt.json').read_text())['records']}
models={(x['group'],x['arm']):x for x in r['models']}
checks=0;maxerr=0.
for image,c in cases.items():
    path=data/files[image]['file'];assert sha(path)==files[image]['sha256']
    with np.load(path) as z:
        x=z['features'].astype(np.float64);y=z['gt_fraction'].ravel()>0
    x=x/np.sqrt(np.einsum('ij,ij->i',x,x))[:,None]
    for row in [a for a in r['rows'] if a['image']==image]:
        m=models[row['group'],row['arm']];assert c['category'] not in m['source']
        beta=np.array(m['coef'])/np.array(m['scale'])
        bias=m['intercept']-np.dot(np.array(m['mean']),beta)
        v=x@beta+bias
        if row['arm']=='unit_local_minus_image_mean':v-=np.dot(x.mean(0),beta)
        expected={'score':np.mean(np.sort(v)[-10:]),'maximum':np.max(v)}
        if y.any():expected.update(gt_maximum=np.max(v[y]),token_auc=roc_auc_score(y,v),token_ap=average_precision_score(y,v))
        for k,value in expected.items():
            err=abs(value-row[k]);maxerr=max(maxerr,err);assert err<1e-8,(image,k,err)
        checks+=1
assert checks==len(r['rows'])==4808
audit=dict(status='ALL_SAVED_MODEL_PREDICTIONS_RECOMPUTED',rows=checks,max_absolute_error=maxerr,result_sha256=sha(rp),script_sha256=sha(__file__),limits=['Affine coefficient folding and metrics recomputed; no independent ridge refit or encoder run.','Same public development data; does not establish novelty or independent generalization.'])
with out.open('x') as f:json.dump(audit,f,indent=2);f.write('\n')
print(json.dumps(audit),flush=True)
