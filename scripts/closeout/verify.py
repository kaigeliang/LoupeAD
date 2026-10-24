"""Independent CPU closeout: existing map hashes, metrics and nested banks."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys, json, math, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from research.course.visa12_baselines.common import ROOT,RUN,OUT,protocol,read,save,sha,configurations
from scripts.visa12.evaluate import load_map

def main():
    dest=OUT/'closeout/verification.json'
    assert not dest.exists()
    start=time.time(); p,m=protocol(); metric=read(OUT/'metrics_by_class.json')
    receipt=read(OUT/'evaluation_receipt.json')
    assert receipt['status']=='TWELVE_CLASSES_EVALUATED'
    assert not receipt['missing_class_configurations'] and not receipt['binning_review_required']
    for rel,digest in receipt['output_sha256'].items(): assert sha(OUT/rel)==digest,rel
    for rel,digest in receipt['metric_row_sha256'].items(): assert sha(ROOT/rel)==digest,rel
    assert read(OUT/'reuse_audit/reuse_receipt.json')['status']=='PASS'
    counts=0; checks=0; maxerr=0.; violation=0.
    for cls,spec in m['classes'].items():
        samples=[s for s in m['samples'] if s['class_name']==cls and s['role'] in ('test','calibration')]
        for seed in p['seeds']:
            for k in p['shots'][1:]:
                assert spec['references'][str(seed)][str(k)][:k//2]==spec['references'][str(seed)][str(k//2)]
        scores={cid:[] for cid in configurations(p)}
        for s in samples:
            for method in ['template_common448','template_noalign_common448','ae_common448','ac_common448','ac_native_ac518']:
                a,meta=load_map(method,s,True);scores[method].append(meta['score']);counts+=1
            for track in ['common448','native_ad448']:
                for seed in p['seeds']:
                    previous=None
                    for k in p['shots']:
                        cid=f'ad_{track}_k{k}_s{seed}'
                        a,meta=load_map(cid,s,True);scores[cid].append(meta['score']);counts+=1
                        if previous is not None:
                            delta=max(float(np.max(a-previous[0])),meta['score']-previous[1]);violation=max(violation,delta)
                            assert delta<2e-5,(s['image'],cid,delta);checks+=1
                        previous=(a,meta['score'])
        labels=np.array([s['label'] for s in samples if s['role']=='test'],bool)
        test=np.array([s['role']=='test' for s in samples]);cal=~test
        assert sum(cal)==100
        for cid,values in scores.items():
            a=np.array(values);tau=np.sort(a[cal])[math.ceil(101*.95)-1];v=metric[cid][cls]
            assert tau==v['threshold']
            pred=a[test]>tau
            measured={'image_auroc':roc_auc_score(labels,a[test]),'image_ap':average_precision_score(labels,a[test]),'fpr':pred[~labels].mean(),'recall':pred[labels].mean()}
            for key,value in measured.items():
                err=abs(v[key]-value);maxerr=max(maxerr,err);assert err<1e-12,(cid,cls,key)
        print(cls,counts,checks,flush=True)
    summary=read(OUT/'summary.json')
    # The aggregate stores cohorts; independently check each equal-class mean.
    for cohort,classes in [('new6',list(m['classes'])),('old6',[c for c in next(iter(metric.values())) if c not in m['classes']]),('all12',list(next(iter(metric.values()))))]:
        for cid in configurations(p):
            for key in ['image_auroc','image_ap','pixel_auroc','pixel_ap','aupro_005','aupro_030','fpr','recall']:
                assert abs(summary[cohort][cid][key]-np.mean([metric[cid][c][key] for c in classes]))<1e-12
    assert counts==52258
    save(dest,dict(status='PASS',source_sha256=sha(__file__),new6_prediction_records=counts,nested_map_score_checks=checks,max_monotonic_violation=violation,image_metric_max_abs_error=maxerr,aggregate_classes=12,aggregate_class_configurations=348,elapsed_seconds=time.time()-start,old6_scope='Inherited current full pixel/image reuse audit; historical byte continuity remains UNKNOWN',report_scope='Efficiency, exact pixel subsets and visual case review have separate receipts'))
if __name__=='__main__': main()
