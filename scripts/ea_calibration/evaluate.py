"""Paired evaluation with fixed test scores and map thresholds; no selection."""
import sys,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.ea_calibration.common import *
from sklearn.metrics import roc_auc_score,average_precision_score
from statistics import mean

def main(sealed,out):
    check();receipt=read(sealed/'receipt.json');assert receipt['status']=='THRESHOLDS_SEALED_BEFORE_EVALUATION'
    for n,h in receipt['artifacts'].items():assert sha(sealed/n)==h
    assert sha(AF/'scores.json.gz')==receipt['test_score_sha256'];assert not out.exists();out.mkdir(parents=True)
    tau=read(sealed/'thresholds.json');ss=gz(AF/'scores.json.gz');idx={(r['class_name'],r['seed'],r['condition'],r['image']):r for r in ss if r['role']=='test'}
    truth={r['image']:int(r['label']) for r in read(ROOT/'research/outputs/course_p1p2/manifest.json')['samples'] if r['role']=='test'}
    with gzip.open(AF/'components.csv.gz','rt') as f:components=list(csv.DictReader(f))
    hits={(r['class_name'],int(r['seed']),r['condition'],r['arm'],r['image']):r for r in components}
    with (AF/'per_class.csv').open() as f:oldmetrics=list(csv.DictReader(f))
    classes=sorted({r['class_name'] for r in ss});metrics=[];pairs=[];protect=[];curves={}
    variants={'EA50':('E_mean','n50_rank49','Amulti'),'EA203':('E_mean','n203_rank196','Amulti'),'AD50':('AD_P','n50_rank49','AD'),'AD203':('AD_P','n203_rank196','AD'),'EA203_nominal_secondary':('E_mean','n203_rank194_secondary','Amulti')}
    for cls in classes:
        ids=sorted({k[3] for k in idx if k[0]==cls});y=np.array([truth[i] for i in ids],bool)
        for seed in SEEDS:
            for cond in CONDITIONS:
                for name,(arm,rank,maparm) in variants.items():
                    values=np.array([idx[cls,seed,cond,i]['scores'][arm] for i in ids]);threshold=tau[f'{cls}_{seed}'][arm][rank];pred=values>threshold
                    anyhit=np.array([int(hits[cls,seed,cond,maparm,i]['gt_any_hit']) if y[n] else 0 for n,i in enumerate(ids)],bool)
                    regions=np.array([int(hits[cls,seed,cond,maparm,i]['hits']) if y[n] else 0 for n,i in enumerate(ids)])
                    mp=next(r for r in oldmetrics if r['class_name']==cls and int(r['seed'])==seed and r['condition']==cond and r['arm']==maparm)
                    r=dict(class_name=cls,seed=seed,condition=cond,variant=name,image_auroc=roc_auc_score(y,values),image_ap=average_precision_score(y,values),recall=float(pred[y].mean()),fpr=float(pred[~y].mean()),FP=int(pred[~y].sum()),FN=int((~pred[y]).sum()),joint_tp=int((pred&anyhit).sum()),joint_components=int((pred*regions).sum()),pixel_ap=float(mp['pixel_ap']),aupro_005=float(mp['aupro_005']))
                    metrics.append(r);curves[cls,seed,cond,name]=(ids,y,pred,anyhit)
                for baseline in ('EA50','AD203','AD50'):
                    _,_,pn,hn=curves[cls,seed,cond,'EA203'];_,_,pb,hb=curves[cls,seed,cond,baseline]
                    for n,image in enumerate(ids):pairs.append(dict(class_name=cls,seed=seed,condition=cond,baseline=baseline,image=image,label=int(y[n]),candidate=int(pn[n]),control=int(pb[n]),candidate_joint=int(pn[n]&hn[n]),control_joint=int(pb[n]&hb[n])))
                new=next(r for r in metrics if (r['class_name'],r['seed'],r['condition'],r['variant'])==(cls,seed,cond,'EA203'));base=next(r for r in metrics if (r['class_name'],r['seed'],r['condition'],r['variant'])==(cls,seed,cond,'AD203'));prior=next(r for r in metrics if (r['class_name'],r['seed'],r['condition'],r['variant'])==(cls,seed,cond,'EA50'))
                protect.append(dict(class_name=cls,seed=seed,condition=cond,recall_vs_AD203=new['recall']-base['recall'],fpr_vs_AD203=new['fpr']-base['fpr'],recall_vs_EA50=new['recall']-prior['recall'],fpr_vs_EA50=new['fpr']-prior['fpr']))
    macro=[];gates=[]
    for cond in CONDITIONS:
        for name in variants:
            rr=[r for r in metrics if r['condition']==cond and r['variant']==name];macro.append(dict(condition=cond,variant=name,**{k:mean(r[k] for r in rr) for k in ('image_auroc','image_ap','recall','fpr','pixel_ap','aupro_005')},**{k:sum(r[k] for r in rr) for k in ('FP','FN','joint_tp','joint_components')}))
        new=next(r for r in macro if r['condition']==cond and r['variant']=='EA203')
        for comparator in ('AD203','AD50','EA50'):
            base=next(r for r in macro if r['condition']==cond and r['variant']==comparator)
            checks={k:(new[k]<=base[k]+1e-12 if k in ('fpr','FP','FN') else new[k]>=base[k]-1e-12) for k in ('image_auroc','image_ap','recall','fpr','FP','FN','joint_tp','pixel_ap','aupro_005')}
            gates.append(dict(condition=cond,baseline=comparator,checks=checks,PASS=all(checks.values())))
    # Image-level uncertainty shares original-image bootstrap draws across seeds/conditions.
    intervals=[]
    for comparator in ('EA50','AD203','AD50'):
        boot={c:{k:np.zeros(2000) for k in ('recall','fpr','joint_rate')} for c in CONDITIONS};points={c:{k:0. for k in boot[c]} for c in CONDITIONS}
        for cls in classes:
            ids,y,_,_=curves[cls,17,'clean','EA203'];rng=np.random.default_rng(int(hashlib.sha256(('ea203-paired|'+cls).encode()).hexdigest()[:8],16));draw={b:rng.choice(np.flatnonzero(y==b),(2000,int((y==b).sum()))) for b in (True,False)}
            for cond in CONDITIONS:
                dp=[];dj=[]
                for seed in SEEDS:
                    _,_,pn,hn=curves[cls,seed,cond,'EA203'];_,_,pb,hb=curves[cls,seed,cond,comparator];dp.append(pn.astype(float)-pb);dj.append((pn&hn).astype(float)-(pb&hb))
                for k,d,b in [('recall',np.mean(dp,0),True),('fpr',np.mean(dp,0),False),('joint_rate',np.mean(dj,0),True)]:boot[cond][k]+=d[draw[b]].mean(1)/6;points[cond][k]+=float(d[y==b].mean())/6
        for cond,mm in boot.items():
            for k,v in mm.items():lo,hi=np.quantile(v,[.025,.975]);intervals.append(dict(baseline=comparator,condition=cond,metric=k,delta=points[cond][k],low95=lo,high95=hi))
    # All thirteen historical arms receive identical normal-budget controls on clean.
    cross=gz(CM/'scores/primary.json.gz');controls=[]
    for cls in classes:
        for seed in SEEDS:
            rr=[r for r in cross if r['configuration']==f'ad_common448_k4_s{seed}' and r['class_name']==cls and r['role']=='test'];y=np.array([truth[r['image']] for r in rr],bool)
            for arm,tt in tau[f'{cls}_{seed}'].items():
                vals=np.array([r['scores'][arm] for r in rr])
                for rank,t in tt.items():
                    pred=vals>t;controls.append(dict(class_name=cls,seed=seed,arm=arm,rank=rank,recall=float(pred[y].mean()),fpr=float(pred[~y].mean()),FP=int(pred[~y].sum()),FN=int((~pred[y]).sum())))
    # Threshold-only treatment cannot alter score ranking, including ties.
    ranking_checks=0
    for cls in classes:
        for seed in SEEDS:
            for cond in CONDITIONS:
                for a,b in [('EA50','EA203'),('AD50','AD203')]:
                    aa=next(r for r in metrics if (r['class_name'],r['seed'],r['condition'],r['variant'])==(cls,seed,cond,a));bb=next(r for r in metrics if (r['class_name'],r['seed'],r['condition'],r['variant'])==(cls,seed,cond,b))
                    for k in ('image_auroc','image_ap'):assert aa[k]==bb[k];ranking_checks+=1
    for name,rr in [('metrics',metrics),('macro',macro),('paired_images',pairs),('class_protection',protect),('paired_intervals',intervals),('all13_clean_controls',controls)]:table(out/(name+'.csv'),rr)
    classpass=all(r['recall_vs_AD203']>=-.02-1e-12 and r['fpr_vs_AD203']<=.02+1e-12 for r in protect)
    capspass=all(mean(r['recall_vs_EA50'] for r in protect if r['class_name']=='capsules' and r['condition']==c)>0 for c in CONDITIONS)
    save(out/'receipt.json',dict(status='EVALUATED',gates=gates,class_protection_2pp=classpass,capsules_recovery_each_condition=capspass,ranking_identity_checks=ranking_checks,class_recall_regressions=sum(r['recall_vs_AD203']<0 for r in protect),class_recall_over2pp=sum(r['recall_vs_AD203']<-.02-1e-12 for r in protect),class_FPR_over2pp=sum(r['fpr_vs_AD203']>.02+1e-12 for r in protect),plan_sha256=sha(OUT/'plan.json'),threshold_receipt_sha256=sha(sealed/'receipt.json'),artifacts={p.name:sha(p) for p in out.iterdir()},bootstrap_scope='2000 within-class label-stratified original-image draws, paired across seeds/conditions; conditional on fixed calibration and selected method; acquisition groups UNKNOWN; no independent recall confirmation',map_updates=0,ranking_updates=0))
    print(json.dumps(read(out/'receipt.json'),indent=2));print(json.dumps(macro,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--sealed',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(**vars(p.parse_args()))
