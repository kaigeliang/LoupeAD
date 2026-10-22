"""Separate visible-GT stress diagnostic; does not alter official-label metrics."""
from pathlib import Path
import csv
import gzip
import json
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from research.course.common import read,save,sha,MANIFEST
from research.course.p3_af import SEEDS,CONDITIONS,ARMS
from scripts.course.run_p3_af import OUT
from scripts.course.evaluate_p3_af import csvwrite

def main():
    assert read(OUT/'evaluation_receipt.json')['status']=='COMPLETE'
    m=read(MANIFEST);tau=read(OUT/'thresholds.json')
    with gzip.open(OUT/'scores.json.gz','rt') as f:records=json.load(f)
    by={(r['class_name'],r['seed'],r['condition'],r['image']):r for r in records if r['role']=='test'}
    visible={}
    for path in (OUT/'evaluation_parts').glob('*_components.csv'):
        with path.open() as f:
            for r in csv.DictReader(f):
                if r['arm']=='AD':visible[r['class_name'],int(r['seed']),r['condition'],r['image']]=int(r['regions'])>0
    labels={r['image']:r['label'] for r in m['samples'] if r['role']=='test'}
    rows=[];allinvisible=[]
    for cls,spec in m['classes'].items():
        for seed in SEEDS:
            for c in CONDITIONS:
                anomalies=[x for x in spec['test'] if labels[x]]
                seen=[x for x in anomalies if visible[cls,seed,c,x]]
                unseen=sorted(set(anomalies)-set(seen))
                allinvisible.extend(dict(class_name=cls,seed=seed,condition=c,image=x) for x in unseen)
                for arm in ARMS:
                    threshold=tau[cls][str(seed)][arm]
                    tp=sum(by[cls,seed,c,x]['scores'][arm]>threshold for x in seen)
                    inv=sum(by[cls,seed,c,x]['scores'][arm]>threshold for x in unseen)
                    rows.append(dict(class_name=cls,seed=seed,condition=c,arm=arm,
                        visible_anomalies=len(seen),visible_TP=int(tp),visible_FN=len(seen)-int(tp),
                        visible_recall=float(tp/len(seen)) if seen else None,
                        invisible_anomalies=len(unseen),invisible_image_TP=int(inv),
                        caution='official label TP on invisible GT is not visible defect recovery'))
    csvwrite(OUT/'visible_anomaly_metrics.csv',rows)
    result={}
    for c in CONDITIONS:
        result[c]={}
        for arm in ARMS:
            rr=[r for r in rows if r['condition']==c and r['arm']==arm]
            ss=[np.mean([r['visible_recall'] for r in rr if r['seed']==seed]) for seed in SEEDS]
            result[c][arm]=dict(mean=float(np.mean(ss)),sd=float(np.std(ss,ddof=1)),
                               invisible_anomaly_decisions=sum(r['invisible_anomalies'] for r in rr),
                               invisible_image_TP=sum(r['invisible_image_TP'] for r in rr))
    save(OUT/'visibility_audit.json',dict(status='COMPLETE',source_sha256=sha(Path(__file__)),
        invisible_cases=allinvisible,visible_recall_macro=result,
        primary_metrics='unchanged official image labels; supplemental visible-GT recall to separate cropping from detection',
        scores_sha256=sha(OUT/'scores.json.gz')))
    print('VISIBILITY',len(allinvisible),flush=True)

if __name__=='__main__':main()
