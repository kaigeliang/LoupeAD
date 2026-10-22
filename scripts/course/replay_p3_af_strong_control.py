"""Complete predeclared AD-B2 control from frozen local maxima; no new candidate/GPU."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
import csv
import gzip
import json
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from research.course.common import read,save,sha,MANIFEST
from research.course.p3_readout import paired_weights,weighted_metrics
from research.course.p3_af import SEEDS,CONDITIONS
from scripts.course.run_p3_af import OUT,PARAM
from scripts.course.evaluate_p3_af import csvwrite

def main():
    protocol=read(OUT/'execution_protocol.json');assert read(OUT/'independent_verification.json')['status']=='PASS'
    design=ROOT/'docs/P3_AF_SCREENING_PLAN.md'
    assert sha(design)==protocol['source_sha256']['docs/P3_AF_SCREENING_PLAN.md']
    assert 'AD_B2/AD_P/AC_P/E_mean' in design.read_text()
    with gzip.open(OUT/'scores.json.gz','rt') as f:records=json.load(f)
    m=read(MANIFEST);labels={r['image']:r['label'] for r in m['samples'] if r['role']=='test'}
    index={(r['class_name'],r['seed'],r['condition'],r['image']):r for r in records}
    thresholds={};old=read(PARAM);max_error=0
    with gzip.open(ROOT/'research/outputs/course_p3_crossmodel_v1/scores/primary.json.gz','rt') as f:prior=json.load(f)
    before={(r['configuration'],r['image']):r for r in prior}
    for cls in m['classes']:
        thresholds[cls]={}
        for seed in SEEDS:
            ids=protocol['normal_groups'][cls]['normal_threshold']
            threshold=sorted(index[cls,seed,'clean',x]['ad_map_max'] for x in ids)[48]
            assert threshold==old[f'ad_common448_k4_s{seed}'][cls]['thresholds']['AD_B2']
            thresholds[cls][str(seed)]=threshold
    for r in records:
        if r['condition']=='clean':
            max_error=max(max_error,abs(r['ad_map_max']-before[f'ad_common448_k4_s{r["seed"]}',r['image']]['scores']['AD_B2']))
    assert max_error<1e-12
    with (OUT/'per_class.csv').open() as f:base={(r['class_name'],int(r['seed']),r['condition']):r for r in csv.DictReader(f) if r['arm']=='AD'}
    hits={}
    with gzip.open(OUT/'components.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            if r['arm']=='AD':hits[r['class_name'],int(r['seed']),r['condition'],r['image']]=bool(int(r['gt_any_hit']))
    rows=[];boot={};rng=np.random.default_rng(20261022)
    weights={cls:paired_weights([labels[x] for x in spec['test']],2000,rng) for cls,spec in m['classes'].items()}
    oldtau=read(OUT/'thresholds.json')
    for c in CONDITIONS:
        boot[c]={a:np.zeros((2000,4)) for a in ['AD_B2','AD_P','Amulti']}
        for cls,spec in m['classes'].items():
            y=np.array([labels[x] for x in spec['test']],bool)
            for seed in SEEDS:
                rr=[index[cls,seed,c,x] for x in spec['test']];v=np.array([r['ad_map_max'] for r in rr])
                t=thresholds[cls][str(seed)];pred=v>t
                row=dict(base[cls,seed,c]);row.update(arm='AD_B2',threshold=t,image_auroc=float(roc_auc_score(y,v)),
                    image_ap=float(average_precision_score(y,v)),recall=float(pred[y].mean()),fpr=float(pred[~y].mean()),
                    FP=int(pred[~y].sum()),FN=int((~pred[y]).sum()),TP=int(pred[y].sum()),TN=int((~pred[~y]).sum()),
                    joint_tp=sum(int(pred[i] and hits.get((cls,seed,c,x),False)) for i,x in enumerate(spec['test'])))
                rows.append(row)
                boot[c]['AD_B2']+=weighted_metrics(y,v,t,weights[cls])/18
                for a in ['AD_P','Amulti']:
                    boot[c][a]+=weighted_metrics(y,[r['scores'][a] for r in rr],oldtau[cls][str(seed)][a],weights[cls])/18
    csvwrite(OUT/'ad_b2_control.csv',rows)
    summary={};intervals=[]
    main=read(OUT/'macro.json')
    for c in CONDITIONS:
        rr=[r for r in rows if r['condition']==c]
        summary[c]={k:float(np.mean([float(r[k]) for r in rr])) for k in ['image_auroc','image_ap','recall','fpr']}
        summary[c].update(FP=sum(int(r['FP']) for r in rr),FN=sum(int(r['FN']) for r in rr),joint_tp=sum(int(r['joint_tp']) for r in rr))
        for anchor in ['AD_B2','AD_P']:
            delta=boot[c]['Amulti']-boot[c][anchor];row=dict(condition=c,candidate='Amulti',anchor=anchor)
            for j,k in enumerate(['image_auroc','image_ap','fpr','recall']):
                point=main[c]['Amulti'][k]['mean']-(summary[c][k] if anchor=='AD_B2' else main[c][anchor][k]['mean'])
                row[k+'_delta']=point
                row[k+'_ci95_low'],row[k+'_ci95_high']=map(float,np.quantile(delta[:,j],[.025,.975]))
            intervals.append(row)
    csvwrite(OUT/'strong_control_paired_deltas.csv',intervals)
    save(OUT/'strong_control_replay.json',dict(status='PASS',control='AD_B2',classes=6,seeds=list(SEEDS),conditions=list(CONDITIONS),rows=len(rows),
        source_sha256=sha(Path(__file__)),frozen_scores_sha256=sha(OUT/'scores.json.gz'),design_sha256=sha(design),
        prior_clean_max_abs=max_error,normal_thresholds=thresholds,macro=summary,
        scope='predeclared strong control completed from already-frozen ad_map_max; primary21arm scores/thresholds unchanged; not a new candidate or tuning',
        new_model_forwards=0,new_training=0))
    print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
