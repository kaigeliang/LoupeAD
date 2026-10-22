"""Independent scalar/quantile audit of portable P3 outputs, without cache mutation."""
from pathlib import Path
import csv,gzip,hashlib,json,math,sys
ROOT=Path(__file__).resolve().parents[2]
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
OUT=ROOT/'research/outputs/course_p3_readout_v1'

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def gz(p):
    with gzip.open(p,'rt') as f:return json.load(f)
def quantile(a,q):
    a=sorted(a);pos=(len(a)-1)*q;i=int(pos);j=min(i+1,len(a)-1)
    return a[i]+(a[j]-a[i])*(pos-i)

def main():
    frozen=read(OUT/'execution_protocol.json')
    for p,h in frozen['source_sha256'].items():assert sha(ROOT/p)==h,p
    feats=gz(OUT/'scalar_features.json.gz');scored=gz(OUT/'scores.json.gz');params=read(OUT/'parameters.json')
    assert len(feats)==len(scored)==6240
    extracted={(r['configuration'],r['image']):r for r in feats}
    bykey={(r['configuration'],r['image']):r for r in scored};assert len(bykey)==6240
    split=read(ROOT/'research/outputs/p3_design_20261022/normal_split_design.json')
    manifest=read(ROOT/'research/outputs/course_p1p2/manifest.json');labels={s['image']:s['label'] for s in manifest['samples']}
    checked=0;max_error=0.;recomputed={}
    for cid in frozen['configs']:
        recomputed[cid]={}
        for cls,g in split['classes'].items():
            fit=g['normal_fit'];threshold_ids=g['normal_threshold']
            assert len(fit)==len(threshold_ids)==50 and not set(fit)&set(threshold_ids)
            expected_ids=sorted(manifest['classes'][cls]['calibration'],key=lambda x:hashlib.sha256(('p3-readout-v1|'+x).encode()).hexdigest())
            assert fit==expected_ids[:50] and threshold_ids==expected_ids[50:]
            assert all(labels[x]==0 and bykey[cid,x]['role']=='calibration' for x in fit+threshold_ids)
            independent_fit={}
            for branch,field in [('global','global_score'),('local','local_max')]:
                a=[extracted[cid,x][field] for x in fit]
                med=quantile(a,.5);scale=max(quantile(a,.75)-quantile(a,.25),1e-6*max(1,max(abs(v) for v in a)))
                expected=params[cid][cls]['fit'][branch]
                assert abs(expected['median']-med)<1e-12 and abs(expected['scale']-scale)<1e-12
                independent_fit[branch]=(med,scale)
            block=[r for r in scored if r['configuration']==cid and r['class_name']==cls]
            calculated={}
            for r in block:
                e=extracted[cid,r['image']]
                for field in ('global_score','local_max','top1','map_sha256'):assert r[field]==e[field]
                med,scale=independent_fit['global'];zg=(e['global_score']-med)/scale
                med,scale=independent_fit['local'];zl=(e['local_max']-med)/scale
                v={'B0':e['global_score'],'B1':e['global_score'],'B2':e['local_max'],'B3':e['top1'],'B4':(zg+zl)/2,'P':max(zg,zl)}
                for arm in frozen['arms']:
                    error=abs(v[arm]-r['scores'][arm]);max_error=max(max_error,error);assert error<1e-10
                    assert r['decisions'][arm]==int(v[arm]>params[cid][cls]['thresholds'][arm]);checked+=1
                calculated[r['image']]=v
            recomputed[cid][cls]={}
            for arm in frozen['arms']:
                ids=fit+threshold_ids if arm=='B0' else threshold_ids
                rank=math.ceil((len(ids)+1)*.95)
                tau=sorted(calculated[x][arm] for x in ids)[rank-1]
                assert abs(tau-params[cid][cls]['thresholds'][arm])<1e-10
                tests=[r for r in block if r['role']=='test'];y=np.array([labels[r['image']] for r in tests]);s=np.array([calculated[r['image']][arm] for r in tests]);pred=s>tau
                recomputed[cid][cls][arm]={'image_auroc':roc_auc_score(y,s),'image_ap':average_precision_score(y,s),'fpr':float(pred[y==0].mean()),'recall':float(pred[y==1].mean()),
                    'FP':int(pred[y==0].sum()),'TP':int(pred[y==1].sum()),'FN':int((~pred[y==1]).sum()),'TN':int((~pred[y==0]).sum())}
    with (OUT/'per_class.csv').open() as f:table=list(csv.DictReader(f))
    assert len(table)==144
    for r in table:
        for name,value in recomputed[r['configuration']][r['class_name']][r['arm']].items():assert abs(float(r[name])-value)<1e-12
    for receipt,file,field in [('extraction_receipt.json','scalar_features.json.gz','scalar_features_sha256'),('score_receipt.json','scores.json.gz','scores_sha256'),('score_receipt.json','parameters.json','parameters_sha256')]:
        assert sha(OUT/file)==read(OUT/receipt)[field]
    result=dict(status='PASS',independent_scalar_and_decision_checks=checked,class_arm_metrics_checked=len(table),max_scalar_abs_error=max_error,
        normal_split_and_rank='PASS',metric_oracle='sklearn AUROC/AP, direct confusion counts',
        source_score_sha256=sha(OUT/'scores.json.gz'),verifier_sha256=sha(Path(__file__)),
        scope='Portable independent formula/quantile/scoring and point-metric audit; raw maps verified separately on server')
    (OUT/'independent_verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))

if __name__=='__main__':main()
