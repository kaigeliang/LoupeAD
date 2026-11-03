"""CPU-only exact-support qualification, not a detector or novel nullspace claim.

Usage: python audit_stem_nullspace.py PROTOCOL GEOMETRY WEIGHTS OUTPUT
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

start=time.monotonic()
protocol,geometry,weights,out=map(Path,sys.argv[1:])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
p=json.loads(protocol.read_text());g=json.loads(geometry.read_text())
assert sha(geometry)==p['geometry_sha256'] and sha(weights)==p['weight_sha256']
torch.set_num_threads(1)
w=torch.load(weights,map_location='cpu',weights_only=True)['patch_embed.proj.weight'].numpy()
assert w.shape==(384,3,14,14)
w=w.reshape(384,588).astype(np.float64)
s=np.linalg.svd(w,compute_uv=False);tol=s[0]*1e-6
rows=[]
for case in g['cases']:
    geo=case['geometry'];y0,x0,_,_=geo['patch_yx_yx']
    supports=[('D',geo['D_coordinates_yx'])]+[(f'N{i+1}',x['coordinates_yx']) for i,x in enumerate(geo['selected_sites'])]
    for kind,coords in supports:
        columns=[c*196+(y-y0)*14+(x-x0) for c in range(3) for y,x in coords]
        assert len(set(columns))==len(columns) and min(columns)>=0 and max(columns)<588
        a=w[:,columns];values=np.linalg.svd(a,compute_uv=False)
        gram=np.linalg.eigvalsh(a.T@a)
        error=float(np.max(np.abs(np.sort(values**2)-gram)))
        assert error<1e-8*max(1.,float(values[0]**2))
        rank=int((values>tol).sum())
        rows.append(dict(key=case['key'],image=case['image'],support=kind,pixels=len(coords),
            columns=len(columns),rank=rank,nullity=len(columns)-rank,
            minimum_singular=float(values[-1]),maximum_singular=float(values[0]),
            condition=float(values[0]/values[-1]),spectrum=values.tolist(),gram_error=error))
assert len(rows)==17 and time.monotonic()-start<p['budget']['wall_seconds']
result=dict(status='CPU_QUALIFICATION_COMPLETE',protocol_sha256=sha(protocol),geometry_sha256=sha(geometry),
    weight_sha256=sha(weights),script_sha256=sha(Path(__file__)),seconds=time.monotonic()-start,
    full_shape=list(w.shape),full_rank=int((s>tol).sum()),full_nullity=588-int((s>tol).sum()),
    rank_tolerance=float(tol),full_spectrum=s.tolist(),rows=rows,
    full_column_rank_supports=sum(x['nullity']==0 for x in rows),gpu=False,forwards=0,
    boundary=p['interpretation'])
with out.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
print({k:v for k,v in result.items() if k not in ['rows','full_spectrum']})
