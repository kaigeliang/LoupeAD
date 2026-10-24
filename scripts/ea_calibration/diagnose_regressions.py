"""Descriptive attribution only: no model, threshold or candidate selection."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.ea_calibration.common import *

def main():
    check()
    out=OUT/'regression_diagnosis01';assert not out.exists();out.mkdir()
    params=read(CM/'parameters/primary.json');old=gz(CM/'scores/primary.json.gz')
    oldidx={(r['configuration'],r['image']):r for r in old}
    new=read(OUT/'scores02/scores.json');tau=read(OUT/'thresholds02/thresholds.json')
    af=gz(AF/'scores.json.gz');idx={(r['class_name'],r['seed'],r['condition'],r['image']):r for r in af if r['role']=='test'}
    truth={r['image']:int(r['label']) for r in read(ROOT/'research/outputs/course_p1p2/manifest.json')['samples'] if r['role']=='test'}
    rng=np.random.default_rng(20261025);tails=[];summaries=[];drifts=[];flips=[];counts=[];checks=0
    def aligned(r,p):
        return {e:(r['scores'][e+'_P']-p['experts'][e]['alignment']['median'])/p['experts'][e]['alignment']['scale'] for e in ('AC','AD')}
    for cid,classes in params.items():
        seed=int(cid.split('_s')[-1])
        for cls,p in classes.items():
            t=tau[f'{cls}_{seed}']['E_mean'];t50=t['n50_rank49'];t203=t['n203_rank196']
            base=[oldidx[cid,i] for i in p['normal_threshold']]
            extra=[r for r in new if r['class_name']==cls and r['seed']==seed and r['role']=='additional_threshold']
            allrows=[(r,'old50') for r in base]+[(r,'extra153') for r in extra]
            vals=np.array([r['scores']['E_mean'] for r,_ in allrows]);assert len(vals)==203
            assert rank_threshold(vals,196)==t203
            fit=np.array([oldidx[cid,i]['scores']['E_mean'] for i in p['normal_fit']]);iqr=float(np.diff(np.quantile(fit,[.25,.75]))[0])
            # Matched bootstrap nested samples: resample each original group, preserving 50+153 membership.
            a=np.array([r['scores']['E_mean'] for r in base]);b=np.array([r['scores']['E_mean'] for r in extra])
            ba=a[rng.integers(0,50,(2000,50))];bb=b[rng.integers(0,153,(2000,153))]
            d=np.sort(np.concatenate([ba,bb],axis=1),axis=1)[:,195]-np.sort(ba,axis=1)[:,48]
            q=np.quantile(d,[.025,.5,.975])
            summaries.append(dict(class_name=cls,seed=seed,tau50=t50,tau203=t203,delta=t203-t50,delta_fit_IQR=(t203-t50)/iqr,old_above_tau50=int((a>t50).sum()),extra_above_tau50=int((b>t50).sum()),old_above_tau203=int((a>t203).sum()),extra_above_tau203=int((b>t203).sum()),bootstrap_delta_low=q[0],bootstrap_delta_median=q[1],bootstrap_delta_high=q[2],old_median=float(np.median(a)),extra_median=float(np.median(b))))
            for rank,j in enumerate(np.argsort(vals),1):
                r,source=allrows[j];u=aligned(r,p);assert abs((u['AC']+u['AD'])/2-vals[j])<1e-8;checks+=1
                if rank>=190 or r['scores']['E_mean']==t50:
                    tails.append(dict(class_name=cls,seed=seed,rank203=rank,image=r['image'],source=source,score=vals[j],AC_aligned=u['AC'],AD_aligned=u['AD'],is_tau203=bool(vals[j]==t203),above_old=bool(vals[j]>t50)))
            ids=sorted({k[3] for k in idx if k[:2]==(cls,seed)})
            for cond in CONDITIONS:
                for label in (0,1):
                    rows=[idx[cls,seed,cond,i] for i in ids if truth[i]==label];delta=[];da=[];dd=[];added=removed=0
                    for r in rows:
                        clean=idx[cls,seed,'clean',r['image']];u=aligned(r,p);v=aligned(clean,p)
                        ds=r['scores']['E_mean']-clean['scores']['E_mean'];ac=(u['AC']-v['AC'])/2;ad=(u['AD']-v['AD'])/2
                        assert abs(ds-ac-ad)<1e-8;checks+=1
                        delta.append(ds);da.append(ac);dd.append(ad)
                        before=r['scores']['E_mean']>t50;after=r['scores']['E_mean']>t203
                        added+=int(after and not before);removed+=int(before and not after)
                        if before!=after:
                            flips.append(dict(class_name=cls,seed=seed,condition=cond,image=r['image'],label=label,old_prediction=int(before),new_prediction=int(after),score=r['scores']['E_mean'],clean_score=clean['scores']['E_mean'],tau50=t50,tau203=t203,AC_shift_contribution=ac,AD_shift_contribution=ad))
                    drifts.append(dict(class_name=cls,seed=seed,condition=cond,label=label,n=len(rows),mean_score_delta=float(np.mean(delta)),median_score_delta=float(np.median(delta)),p95_score_delta=float(np.quantile(delta,.95)),AC_mean_contribution=float(np.mean(da)),AD_mean_contribution=float(np.mean(dd)),positive_shift=int((np.array(delta)>0).sum())))
                    counts.append(dict(class_name=cls,seed=seed,condition=cond,label=label,added_positive=added,removed_positive=removed,net_positive=added-removed))
    # Independent pairing count check against the already sealed evaluation (no new candidate).
    import csv
    paired=list(csv.DictReader((OUT/'evaluation03/paired_images.csv').open()))
    for r in counts:
        q=[p for p in paired if p['baseline']=='EA50' and all(str(r[k])==p[k] for k in ('class_name','seed','condition','label'))]
        assert r['added_positive']==sum(int(p['candidate'])==1 and int(p['control'])==0 for p in q)
        assert r['removed_positive']==sum(int(p['candidate'])==0 and int(p['control'])==1 for p in q);checks+=2
    for name,rows in [('threshold_shift',summaries),('normal_tail',tails),('paired_score_drift',drifts),('decision_flips',flips),('flip_counts',counts)]:table(out/(name+'.csv'),rows)
    inputs=[CM/'parameters/primary.json',CM/'scores/primary.json.gz',OUT/'scores02/scores.json',OUT/'thresholds02/thresholds.json',AF/'scores.json.gz',ROOT/'research/outputs/course_p1p2/manifest.json',OUT/'evaluation03/paired_images.csv']
    save(out/'receipt.json',dict(status='DESCRIPTIVE_VERIFIED',checks=checks,bootstrap_draws=2000,bootstrap_scope='conditional on observed normal cohorts; not independent acquisition groups',new_encoder_forwards=0,new_thresholds_selected=0,test_labels_used='existing development labels only for attribution and sealed count reconciliation; no fitting',transformed_calibration_normals_available=False,source_sha256=sha(Path(__file__)),inputs={str(p.relative_to(ROOT)):sha(p) for p in inputs},artifacts={p.name:sha(p) for p in out.iterdir()}))
    print(json.dumps([r for r in summaries if r['class_name'] in ('candle','fryum','capsules')],indent=2))
if __name__=='__main__':main()
