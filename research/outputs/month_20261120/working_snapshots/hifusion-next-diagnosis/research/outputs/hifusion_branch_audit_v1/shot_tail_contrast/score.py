"""Compare global top-tail readout with foreground-relative defect contrast."""
import json
import hashlib
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter
root=Path.home()/'projects/related_baselines_setup_20261117/course_runtime'
src=Path.home()/'runs/visa12_shot_comparison_20261116/source'
sys.path.insert(0,str(src))
import pilot_core as core
grid=root/'hifusion_native_grids'
manifest=json.loads((root/'course_manifest.json').read_text())
assert hashlib.sha256((root/'course_manifest.json').read_bytes()).hexdigest()=='b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c'
for c,group in manifest['classes'].items():
    dest=Path(c+'.npz')
    if dest.exists():
        continue
    ids=group['seeds']['0']['1']['calibration']+group['test']
    scores=np.empty((len(ids),3,4,4))
    for i,name in enumerate(ids):
        path=grid/c/(hashlib.sha256(name.encode()).hexdigest()[:20]+'.npz')
        with np.load(path) as data:
            assert str(data['image'])==name
            w,h,wh,keep=[data[key] for key in ('W','H','wh','keep')]
        for si in range(3):
            for ki in range(4):
                whole=core.render_whole(w[si,ki])
                detail=core.stitch(h[si,ki],tuple(wh),keep)
                m=(whole+detail)*.5
                # One map statistic per image: typical positive foreground response.
                # Use a stride of four for the median; retain native map for peaks.
                sample=m[::4,::4]
                values=sample[sample>0]
                background=float(np.median(values)) if len(values) else 0.
                base=core.top(m)
                local=uniform_filter(m,size=57,mode='reflect')
                residual=core.top(np.maximum(m-local,0))
                scores[i,si,ki]=[base,base-.5*background,(base+residual)/2,(base+residual-background*.5)/2]
    for si,s in enumerate(manifest['seeds']):
        for ki,k in enumerate(manifest['shots']):
            with np.load(root/'hifusion_matched_budget'/f'{c}_s{s}_k{k}.npz') as old:
                assert old['ids'].tolist()==ids
                assert np.max(abs(old['scores']-scores[:,si,ki,0]))<1e-6
    np.savez_compressed(dest,ids=ids,scores=scores)
    print(c,flush=True)
