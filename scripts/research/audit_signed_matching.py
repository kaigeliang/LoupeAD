"""CPU full-bank nearest-neighbor audit at fixed token positions.

BASE REFS QUERY_CACHE REF_CACHE MATCH_CACHE NEW_AUDIT
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='6'
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,json,hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import normalize
bp,rp,qroot,rroot,mroot,out=map(Path,sys.argv[1:]);assert not out.exists()
torch.set_num_threads(6)
def sha(x):return hashlib.sha256(Path(x).read_bytes()).hexdigest()
b=json.loads(bp.read_text());refs=json.loads(rp.read_text())
qfiles={r['image']:r for r in json.loads((qroot/'receipt.json').read_text())['records']}
mfiles={r['image']:r for r in json.loads((mroot/'receipt.json').read_text())['records']}
checks=[]
for cat in sorted({r['category'] for r in b['cases']}):
    parts=[]
    for r in refs['records']:
        if r['category']!=cat:continue
        path=rroot/(r['stem']+'.npz');assert sha(path)==r['sha256']
        with np.load(path) as z:parts.append(z['features'])
    bank=normalize(torch.from_numpy(np.concatenate(parts)),dim=1).numpy().astype(np.float64)
    for label in (0,1):
        r=min((r for r in b['cases'] if r['category']==cat and r['label']==label),key=lambda r:r['image'])
        image=r['image'];qpath=qroot/qfiles[image]['file'];mpath=mroot/mfiles[image]['file']
        assert sha(qpath)==qfiles[image]['sha256'] and sha(mpath)==mfiles[image]['sha256']
        with np.load(qpath) as z:q=normalize(torch.from_numpy(z['features']),dim=1).numpy().astype(np.float64)
        with np.load(mpath) as z:idx=z['index'];res=z['residual'];d=z['distance']
        for token in (0,511,1023):
            scores=bank@q[token];gap=float(scores.max()-scores[idx[token]])
            distance_error=abs(float(d[token])-(1-scores[idx[token]]))
            residual_error=float(np.abs(res[token]-(q[token]-bank[idx[token]])).max())
            assert gap<=2e-6 and distance_error<=2e-6 and residual_error<=1e-7
            checks.append(dict(image=image,token=token,nearest_gap=gap,distance_error=distance_error,residual_error=residual_error))
result=dict(status='FIXED_36_TOKEN_CPU_FULL_BANK_AUDIT_PASS',checks=checks,script_sha256=sha(__file__),matching_receipt_sha256=sha(mroot/'receipt.json'),limits=['12 fixed images,3 tokens each; does not independently recompute every nearest-neighbor assignment.','Float64 CPU dot checks saved float32 selection within original2e-6 numerical tolerance.'])
with out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
print(result['status'],len(checks),flush=True)
