"""Independent pooled replay and image-clustered uncertainty for EA_split."""
import sys,json,gzip,csv,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from scripts.normal_subspace.decoupled import ROOT,AF,OUT,read,save,sha,table

def main():
    receipt=read(OUT/'receipt.json')
    for n,h in receipt['artifacts'].items():assert sha(OUT/n)==h
    with gzip.open(AF/'scores.json.gz','rt') as f:scores=json.load(f)
    with gzip.open(AF/'components.csv.gz','rt') as f:comp=list(csv.DictReader(f))
    truth={r['image']:int(r['label']) for r in read(ROOT/'research/outputs/p3_crop_boundary_v1/evidence/crop6_v1/evaluation/index.json')}
    tau=read(AF/'thresholds.json');cidx={(r['class_name'],int(r['seed']),r['condition'],r['arm'],r['image']):r for r in comp};sidx={(r['class_name'],r['seed'],r['condition'],r['image']):r for r in scores if r['role']=='test'}
    with (OUT/'metrics.csv').open() as f:reported=list(csv.DictReader(f))
    with (OUT/'macro.csv').open() as f:macro=list(csv.DictReader(f))
    classes=sorted(tau);conditions=['clean','dim_070','bright_130','shift_12_m8'];pairs=[];boot={c:{k:np.zeros(2000) for k in ['recall','fpr','joint_TP_rate']} for c in conditions};point={c:{k:0. for k in boot[c]} for c in conditions};metric_checks=0;maxerr=0.
    for cls in classes:
        ids=sorted({k[3] for k in sidx if k[0]==cls});y=np.array([truth[i] for i in ids],bool);rng=np.random.default_rng(int(hashlib.sha256(('ea-cluster20261024|'+cls).encode()).hexdigest()[:8],16));inorm=np.flatnonzero(~y);ianom=np.flatnonzero(y);draws={False:rng.choice(inorm,(2000,len(inorm)),replace=True),True:rng.choice(ianom,(2000,len(ianom)),replace=True)}
        for c in conditions:
            deltas={k:[] for k in boot[c]}
            for seed in [17,29,43]:
                ss=[sidx[cls,seed,c,i] for i in ids];ve=np.array([r['scores']['E_mean'] for r in ss]);vb=np.array([r['scores']['AD_P'] for r in ss]);pe=ve>tau[cls][str(seed)]['E_mean'];pb=vb>tau[cls][str(seed)]['AD_P'];hits_a=np.array([int(cidx[cls,seed,c,'Amulti',i]['gt_any_hit']) if truth[i] else 0 for i in ids]);hits_b=np.array([int(cidx[cls,seed,c,'AD',i]['gt_any_hit']) if truth[i] else 0 for i in ids]);je=pe&hits_a.astype(bool);jb=pb&hits_b.astype(bool)
                r=next(x for x in reported if x['class_name']==cls and int(x['seed'])==seed and x['condition']==c);calc=dict(image_auroc=roc_auc_score(y,ve),image_ap=average_precision_score(y,ve),recall=pe[y].mean(),fpr=pe[~y].mean(),FP=int(pe[~y].sum()),FN=int((~pe[y]).sum()),TP=int(pe[y].sum()),TN=int((~pe[~y]).sum()),joint_tp=int(je.sum()))
                for k,val in calc.items():e=abs(float(r[k])-val);assert e<1e-12,(cls,seed,c,k,e);maxerr=max(maxerr,e);metric_checks+=1
                d=pe.astype(float)-pb;dj=je.astype(float)-jb;deltas['recall'].append(d);deltas['fpr'].append(d);deltas['joint_TP_rate'].append(dj)
                for i,image in enumerate(ids):
                    change=('rescued_FN' if pe[i] and not pb[i] else 'lost_TP' if pb[i] and not pe[i] else 'unchanged') if y[i] else ('introduced_FP' if pe[i] and not pb[i] else 'corrected_FP' if pb[i] and not pe[i] else 'unchanged')
                    pairs.append(dict(class_name=cls,seed=seed,condition=c,image=image,label=int(y[i]),change=change,candidate_joint=int(je[i]),baseline_joint=int(jb[i]),joint_delta=int(je[i])-int(jb[i])))
            for k,values in deltas.items():
                positive=k!='fpr';v=np.mean(values,axis=0);boot[c][k]+=v[draws[positive]].mean(1)/len(classes);point[c][k]+=float(v[ianom if positive else inorm].mean())/len(classes)
    intervals=[]
    for c,values in boot.items():
        for k,x in values.items():lo,hi=np.quantile(x,[.025,.975]);intervals.append(dict(condition=c,metric=k,delta=point[c][k],low95=float(lo),high95=float(hi),draws=2000))
    table(OUT/'paired_images.csv',pairs);table(OUT/'paired_intervals.csv',intervals)
    totals=[]
    for c in conditions:
        rr=[r for r in pairs if r['condition']==c];t=dict(condition=c)
        for change in ['rescued_FN','lost_TP','corrected_FP','introduced_FP']:t[change]=sum(r['change']==change for r in rr)
        t['joint_rescued']=sum(r['joint_delta']==1 for r in rr);t['joint_lost']=sum(r['joint_delta']==-1 for r in rr);totals.append(t)
    table(OUT/'paired_totals.csv',totals)
    save(OUT/'audit_receipt.json',dict(status='PASS',independent_score_metric_checks=metric_checks,max_error=maxerr,paired_rows=len(pairs),unique_images=len({r['image'] for r in pairs}),bootstrap_draws=2000,bootstrap_unit='Within-class image ID, stratifiednormal/anomaly; same draws acrossreference seeds/conditions. Source groups UNKNOWN; conditional intervals do not cover model selection or unseen classes.',source_sha256=sha(Path(__file__)),receipt_sha256=sha(OUT/'receipt.json'),joint_independent_pixel_warning='JointTP is image detection plus any GT-region hit, not complete segmentation. Pixel AP/AUPRO inherited independent maps; no end-to-end AP claim.'))
    print(json.dumps(read(OUT/'audit_receipt.json'),indent=2));print(json.dumps(intervals,indent=2))
if __name__=='__main__':main()
