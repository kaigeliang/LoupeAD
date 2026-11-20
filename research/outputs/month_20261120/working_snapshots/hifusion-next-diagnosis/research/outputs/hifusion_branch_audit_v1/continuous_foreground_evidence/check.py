"""Paired bootstrap of clean AUROC, resampling original images within class/label."""
from evaluate import here, sealed, labels
import numpy as np
import json

rng=np.random.default_rng(20261118)
replicates=3000
delta=np.zeros(replicates)
for category in sorted({r['class_name'] for r,_ in sealed}):
    kernels=[]
    for row,arms in sealed:
        if row['class_name']!=category:
            continue
        ids=sorted(row['images'][100:])
        index={im:i for i,im in enumerate(row['images'])}
        if kernels:
            assert ids==prev_ids
        prev_ids=ids
        positive=[index[i] for i in ids if labels[i,row['seed']]]
        negative=[index[i] for i in ids if not labels[i,row['seed']]]
        def kernel(scores):
            dif=scores[positive,None]-scores[negative]
            return (dif>0)+0.5*(dif==0)
        kernels.append(kernel(arms['mean'])-kernel(arms['HN015']))
    mat=np.mean(kernels,axis=0)
    m,n=mat.shape
    pos=rng.multinomial(m,np.full(m,1/m),size=replicates)
    neg=rng.multinomial(n,np.full(n,1/n),size=replicates)
    delta+=np.sum((pos@mat)*neg,axis=1)/(m*n*12)
report=dict(replicates=replicates,delta_auroc_pp_percentile_95=(100*np.quantile(delta,[.025,.975])).tolist(),
            sampling='fixed 12 classes and 3 seeds, paired by original image within class/label; conditional on fitted detector and selected candidate')
(here/'bootstrap.json').write_text(json.dumps(report,indent=2)+'\n')
print(report)
