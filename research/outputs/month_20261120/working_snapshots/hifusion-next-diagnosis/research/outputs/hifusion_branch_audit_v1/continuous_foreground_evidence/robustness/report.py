"""Report paired clean/stressed rankings and clean-calibrated decisions."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[4]/'scripts/cross_layer_audit'))
from hifusion_foreground_score import rankings
root=here.parents[1]/'foreground_response'
read=lambda p: json.loads(p.read_text())
examples=read(root/'evaluation/per_image.json')
labels={(r['image'],r['seed']):r['label'] for r in examples}
classes=['candle','capsules','cashew','chewinggum','fryum','pipe_fryum']
features=read(root/'feature_summary/features.json')
conditions=['clean','dim_070','bright_130','shift_12_m8']
cells=[]
for c in classes:
    result=read(here/'scores'/(c+'.json'))
    scores={(im,s,k):(h,e) for im,s,k,h,e in result['rows']}
    assert len(scores)==len(result['rows'])
    for row in [r for r in features if r['class_name']==c]:
        s=row['seed']
        def z(a):
            a=np.array(a,float)
            lo,m,hi=np.nanquantile(a[:50],[.25,.5,.75])
            return (a-m)/(hi-lo)
        h=np.array(row['old_HF_scores'])
        q=row['arms']['QueryOnly']
        mean=(z(h)+np.where(np.array(q['valid']),z(q['q']),z(h)))/2
        thresholds=[row['old_HF_threshold'],np.sort(mean[50:100])[48]]
        assert np.allclose(thresholds,result['thresholds'][str(s)],atol=1e-10,rtol=0)
        ims=row['images'][100:]
        y=np.array([labels[im,s] for im in ims],bool)
        for k in conditions:
            pair=np.stack([h[100:],mean[100:]],axis=1) if k=='clean' else np.array([scores[im,s,k] for im in ims])
            for col,method in enumerate(['HiFusion','Equal']):
                a=pair[:,col]
                hit=a>thresholds[col]
                cells.append(dict(category=c,seed=s,condition=k,method=method,**rankings(y,a),
                                  recall=float(hit[y].mean()),fpr=float(hit[~y].mean()),
                                  TP=int(hit[y].sum()),FP=int(hit[~y].sum())))
    assert len(scores)==len(ims)*9
assert len(cells)==144
with (here/'cells.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(cells[0])); w.writeheader(); w.writerows(cells)
for k in conditions:
    for method in ['HiFusion','Equal']:
        r=[v for v in cells if v['condition']==k and v['method']==method]
        print(k,method,*[round(100*np.mean([v[t] for v in r]),3) for t in ['auroc','recall','fpr']])
historical=read(here.parents[2]/'shift_calibration_v1/results.json')['cells']
hist={(r['class'],r['seed'],r['condition']):r['old'] for r in historical}
differences=[]
for r in cells:
    if r['method']=='HiFusion':
        old=hist[r['category'],r['seed'],r['condition']]
        if (old['TP'],old['FP'])!=(r['TP'],r['FP']):
            differences.append(dict(current=r,historical=old))
(here/'baseline_check.json').write_text(json.dumps(dict(cells=len(hist),differences=differences),indent=2)+'\n')
print('historical baseline cell discrepancies',len(differences))
by={(r['category'],r['seed'],r['method'],r['condition']):r for r in cells}
paired=[]
for cls in classes:
    for seed in [17,29,43]:
        for cond in conditions[1:]:
            r=dict(category=cls,seed=seed,condition=cond)
            for metric in ['auroc','recall','fpr']:
                def difference(k):
                    return by[cls,seed,'Equal',k][metric]-by[cls,seed,'HiFusion',k][metric]
                r[metric+'_equal_minus_baseline_pp']=100*difference(cond)
                r[metric+'_change_from_clean_difference_pp']=100*(difference(cond)-difference('clean'))
            paired.append(r)
with (here/'paired_changes.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(paired[0]));w.writeheader();w.writerows(paired)
