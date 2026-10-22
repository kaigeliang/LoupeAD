"""CPU evaluation of frozen D043 predictions. Real GT is decoded only here."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import argparse
import csv
import gzip
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import cv2
import numpy as np
from scipy.ndimage import label,map_coordinates
from sklearn.metrics import roc_auc_score,average_precision_score
from research.course.common import read,save,sha,MANIFEST,DATA
from research.course.p3_af import RAW_ARMS,ARMS,SEEDS,CONDITIONS,render,combine_grids,shift_gt,selective,seed_for
from research.course.metrics import PixelHistogram
from research.course.p3_readout import weighted_metrics,paired_weights
from scripts.course.run_p3_af import OUT,WORK,raw_path,ac_map,old_prediction

UNIQUE=RAW_ARMS+('Amulti','Ccutpaste','Cscar','Cshuffle','AC')
ALIASES={a:'AD' for a in ['AD_P','E_mean','E_max','E_soft']};ALIASES['AC_P']='AC'

def csvwrite(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    columns=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(rows)

def gzread(path):
    with gzip.open(path,'rt') as f:return json.load(f)

def load_grids(cls,seed,image,c,fit):
    with np.load(raw_path(seed,cls,image,c)) as z:g={a:z[a] for a in RAW_ARMS}
    g['Amulti']=combine_grids(g['AD'],g['A672'],fit['AD'],fit['A672'],48)
    for f in ['cutpaste','scar','shuffle']:g['C'+f]=combine_grids(g['AD'],g['H'+f],fit['AD'],fit['H'+f],32)
    return g

def load_maps(cls,seed,image,c,fit):
    g=load_grids(cls,seed,image,c,fit);a={name:render(grid) for name,grid in g.items()}
    if c=='clean':
        path,_=old_prediction(f'ad_common448_k4_s{seed}',cls,image)
        with np.load(path) as z:a['AD']=z['map'].copy()
    a['AC'],_=ac_map(cls,image,c)
    return a

def ground_truth(sample,condition):
    if sample['mask']:
        original=cv2.imread(str(DATA/sample['mask']),cv2.IMREAD_GRAYSCALE)>0
    else:
        # Original RGB dimensions without using a false zero-size proxy.
        from PIL import Image
        with Image.open(DATA/sample['image']) as im:w,h=im.size
        original=np.zeros((h,w),bool)
    cc,n=label(original,np.ones((3,3)))
    areas=np.bincount(cc.ravel(),minlength=n+1)
    transformed=shift_gt(original,condition)
    gt=shift_gt(cv2.resize(original.astype(np.uint8),(448,448),interpolation=cv2.INTER_NEAREST),condition)
    if condition=='shift_12_m8':
        h,w=cc.shape
        moved=cv2.warpAffine(cc.astype(np.float32),np.float32([[1,0,12*w/448],[0,1,-8*h/448]]),
                            (w,h),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT).astype(np.int32)
    else:moved=cc
    ys,xs=np.where(moved>0);ids=moved[ys,xs]
    retained=np.bincount(ids,minlength=n+1)
    h,w=original.shape
    coords=np.array([(ys+.5)*448/h-.5,(xs+.5)*448/w-.5],dtype=np.float32)
    eq=areas.astype(float)*(448/h)*(448/w)
    gtc,gn=label(gt,np.ones((3,3)));aa=np.bincount(gtc.ravel())
    mass=(1/aa[gtc[gt]]).astype(np.float64) if gn else np.empty(0)
    return dict(gt=gt,regions=gn,mass=mass,coords=coords,ids=ids,areas=areas,retained=retained,equivalent=eq,
                original_regions=n,fully_cropped=int(np.sum(retained[1:]==0)),
                cropped_pixels=int(original.sum()-transformed.sum()),
                original_hw=[h,w],resized_gt_lost_regions=None)

def update(histograms,a,gt,mass,regions,lo,hi):
    if a.min()<lo-1e-4 or a.max()>hi+1e-4:raise RuntimeError('HISTOGRAM_RANGE_VIOLATION')
    idx=np.clip(((a.astype(np.float64)-lo)/(hi-lo)*131072).astype(np.int32),0,131071)
    for bins,hist in histograms.items():
        ix=idx if bins==131072 else idx//2
        pos=np.bincount(ix[gt],minlength=bins)
        hist.positive+=pos
        hist.negative+=np.bincount(ix.ravel(),minlength=bins)-pos
        if regions:hist.region_mass+=np.bincount(ix[gt],weights=mass,minlength=bins)
        hist.regions+=regions

def exact_arrays(arrays,truths):
    scores=[];ys=[];weights=[]
    for a,g in zip(arrays,truths):
        w=np.zeros((448,448),np.float32);w[g['gt']]=g['mass']
        scores.append(a.ravel());ys.append(g['gt'].ravel());weights.append(w.ravel())
    s=np.concatenate(scores);y=np.concatenate(ys);mass=np.concatenate(weights)
    order=np.argsort(s,kind='stable');ss=s[order]
    start=np.r_[0,np.flatnonzero(np.diff(ss))+1]
    positive=np.add.reduceat(y[order].astype(np.int64),start)
    negative=np.diff(np.r_[start,len(s)])-positive
    region=np.add.reduceat(mass[order].astype(np.float64),start)
    h=PixelHistogram(float(ss[0]),float(ss[-1]),len(start));h.positive=positive;h.negative=negative;h.region_mass=region
    h.regions=sum(t['regions'] for t in truths)
    result=h.result();result['pixel_method']='exact_full_float32_tied_ranking'
    return result

def exact_pixel(cls,seed,condition,arm,images,truth,fit):
    arrays=[load_maps(cls,seed,image,condition,fit)[arm] for image in images]
    return exact_arrays(arrays,[truth[image] for image in images])

def evaluate_one(cls,seed,condition):
    cv2.setNumThreads(1)
    m=read(MANIFEST);fit=read(OUT/'normal_fits.json')[cls][str(seed)]
    tau=read(OUT/'thresholds.json')[cls][str(seed)]
    split=read(OUT/'execution_protocol.json')['normal_groups'][cls]
    allrows=gzread(OUT/'scores.json.gz')
    rr={r['image']:r for r in allrows if r['class_name']==cls and r['seed']==seed and r['condition']==condition and r['role']=='test'}
    images=m['classes'][cls]['test'];samples={s['image']:s for s in m['samples'] if s['class_name']==cls and s['role']=='test'}
    labels=np.array([samples[x]['label'] for x in images],bool)
    maxima={a:[] for a in UNIQUE}
    for image in split['normal_threshold']:
        aa=load_maps(cls,seed,image,'clean',fit)
        for a in UNIQUE:maxima[a].append(float(aa[a].max()))
    pixel_tau={a:float(np.sort(v)[48]) for a,v in maxima.items()}
    truth={image:ground_truth(samples[image],condition) for image in images}
    bounds={a:[float('inf'),float('-inf')] for a in UNIQUE}
    for image in images:
        gg=load_grids(cls,seed,image,condition,fit);gg['AC'],_=ac_map(cls,image,condition)
        for a in UNIQUE:
            bounds[a][0]=min(bounds[a][0],float(gg[a].min()))
            bounds[a][1]=max(bounds[a][1],float(gg[a].max()))
    hist={}
    for a in UNIQUE:
        lo,hi=bounds[a];padding=1e-6*max(1,abs(lo),abs(hi));lo-=padding;hi+=padding
        bounds[a]=[lo,hi];hist[a]={b:PixelHistogram(lo,hi,b) for b in [65536,131072]}
    component=defaultdict(lambda:defaultdict(float));components=[]
    gt_visible_regions=sum(int((g['retained'][1:]>0).sum()) for g in truth.values())
    for image in images:
        aa=load_maps(cls,seed,image,condition,fit);g=truth[image]
        for a in UNIQUE:
            value=aa[a];lo,hi=bounds[a]
            update(hist[a],value,g['gt'],g['mass'],g['regions'],lo,hi)
            points=map_coordinates(value,g['coords'],order=1,mode='nearest',prefilter=False) if g['ids'].size else np.empty(0)
            count=np.bincount(g['ids'],weights=points>pixel_tau[a],minlength=len(g['areas']))
            visible=g['retained']>0;visible[0]=False
            hits=(count>0)&visible
            pred=float(rr[image]['scores'][a])>tau[a]
            t=component[a];t['region_hits']+=int(hits.sum());t['visible_regions']+=int(visible.sum())
            small=(g['equivalent']<=196)&visible;large=(g['equivalent']>784)&visible
            t['small_hits']+=int((hits&small).sum());t['small_regions']+=int(small.sum())
            t['large_hits']+=int((hits&large).sum());t['large_regions']+=int(large.sum())
            t['component_coverage_sum']+=float(np.sum(count[visible]/g['retained'][visible]))
            t['joint_tp']+=int(pred and hits.any())
            if samples[image]['label']:
                components.append(dict(class_name=cls,seed=seed,condition=condition,arm=a,image=image,
                    gt_any_hit=int(hits.any()),regions=int(visible.sum()),hits=int(hits.sum()),
                    small_regions=int(small.sum()),small_hits=int((hits&small).sum()),image_prediction=int(pred),
                    original_regions=g['original_regions'],fully_cropped=g['fully_cropped'],cropped_pixels=g['cropped_pixels']))
    pixels={};repairs=[]
    oracle_ids=[next(x for x in images if not samples[x]['label']),next(x for x in images if samples[x]['label'] and truth[x]['gt'].any())]
    oracle_maps=[load_maps(cls,seed,image,condition,fit) for image in oracle_ids]
    for a in UNIQUE:
        coarse=hist[a][65536].result();fine=hist[a][131072].result()
        error=max(abs(coarse[k]-fine[k]) for k in ['pixel_auroc','pixel_ap','aupro_005','aupro_030'])
        lo,hi=bounds[a];sub={b:PixelHistogram(lo,hi,b) for b in [65536,131072]}
        for image,amaps in zip(oracle_ids,oracle_maps):
            g=truth[image];update(sub,amaps[a],g['gt'],g['mass'],g['regions'],lo,hi)
        oracle=exact_arrays([v[a] for v in oracle_maps],[truth[image] for image in oracle_ids])
        subset_error=max(abs(sub[65536].result()[k]-oracle[k]) for k in ['pixel_auroc','pixel_ap','aupro_005','aupro_030'])
        if error>.001 or subset_error>.001:
            result=exact_pixel(cls,seed,condition,a,images,truth,fit);repairs.append(dict(arm=a,histogram_difference=error,subset_oracle_error=subset_error,repair='exact_full'))
        else:result=coarse;result['pixel_method']='nested65536bins_checked_against131072'
        result['exact_subset_max_abs']=subset_error
        result['histogram_sensitivity_max_abs']=error;result['pixel_threshold']=pixel_tau[a]
        result.update(component[a]);result['small_region_hit_rate']=result['small_hits']/max(1,result['small_regions'])
        result['region_hit_rate']=result['region_hits']/max(1,result['visible_regions'])
        result['component_mean_coverage']=result['component_coverage_sum']/max(1,result['visible_regions'])
        pixels[a]=result
    rows=[]
    for a in ARMS:
        v=np.array([rr[x]['scores'][a] for x in images]);pred=v>tau[a]
        pix=pixels[ALIASES.get(a,a)].copy()
        if a in ALIASES:
            pix['joint_tp']=sum(int(r['gt_any_hit'] and rr[r['image']]['scores'][a]>tau[a]) for r in components if r['arm']==ALIASES[a])
        rows.append(dict(class_name=cls,seed=seed,condition=condition,arm=a,image_auroc=float(roc_auc_score(labels,v)),
            image_ap=float(average_precision_score(labels,v)),fpr=float(pred[~labels].mean()),recall=float(pred[labels].mean()),
            FP=int(pred[~labels].sum()),FN=int((~pred[labels]).sum()),TP=int(pred[labels].sum()),TN=int((~pred[~labels]).sum()),
            normal_images=int((~labels).sum()),anomaly_images=int(labels.sum()),threshold=tau[a],**pix))
    folder=OUT/'evaluation_parts';folder.mkdir(parents=True,exist_ok=True)
    save(folder/f'{cls}_{seed}_{condition}.json',dict(rows=rows,repairs=repairs,
        gt_original_regions=sum(g['original_regions'] for g in truth.values()),gt_visible_regions=gt_visible_regions,
        gt_fully_cropped=sum(g['fully_cropped'] for g in truth.values()),gt_cropped_pixels=sum(g['cropped_pixels'] for g in truth.values())))
    csvwrite(folder/f'{cls}_{seed}_{condition}_components.csv',components)
    return dict(class_name=cls,seed=seed,condition=condition,rows=len(rows),exact_repairs=len(repairs))

def selective_metrics(records,m,tau,fits):
    labels={s['image']:s['label'] for s in m['samples'] if s['role']=='test'};out=[]
    for cls in m['classes']:
        for seed in SEEDS:
            for condition in CONDITIONS:
                rr=[r for r in records if r['class_name']==cls and r['seed']==seed and r['condition']==condition and r['role']=='test']
                y=np.array([labels[r['image']] for r in rr],bool)
                for arm in ['AD','E_mean']:
                    s=np.array([r['scores'][arm] for r in rr])
                    for delta in [0,.25,.5,1]:
                        v=selective(s,tau[cls][str(seed)][arm],fits[cls][str(seed)][arm]['scale'],delta)
                        accepted=v!=2;errors=((v==0)&y)|((v==1)&~y)
                        order=np.argsort([seed_for('af-random-abstention-v1',r['image']) for r in rr],kind='stable')
                        random_keep=np.zeros(len(rr),bool);random_keep[order[:accepted.sum()]]=True
                        original=s>tau[cls][str(seed)][arm]
                        random_errors=((original!=y)&random_keep).sum()
                        out.append(dict(class_name=cls,seed=seed,condition=condition,arm=arm,delta=delta,
                            coverage=float(accepted.mean()),normal_coverage=float(accepted[~y].mean()),anomaly_coverage=float(accepted[y].mean()),
                            accepted=int(accepted.sum()),errors=int(errors.sum()),risk=float(errors.sum()/accepted.sum()) if accepted.any() else None,
                            FN_OK=int(((v==0)&y).sum()),FP_NG=int(((v==1)&~y).sum()),
                            uncertain=int((v==2).sum()),uncertain_normal=int(((v==2)&~y).sum()),uncertain_anomaly=int(((v==2)&y).sum()),
                            fn_ok_rate=float(((v==0)&y).sum()/y.sum()),fp_ng_rate=float(((v==1)&~y).sum()/(~y).sum()),
                            anomalies=int(y.sum()),normals=int((~y).sum()),
                            matched_random_errors=int(random_errors),matched_random_risk=float(random_errors/accepted.sum()) if accepted.any() else None,
                            matched_random_control='label-blind image hash; same observed accepted count; cohort-matched diagnostic only'))
    return out

def aggregate(rows,records,m):
    counts=['FP','FN','TP','TN','joint_tp','small_hits','small_regions','region_hits','visible_regions']
    names=['image_auroc','image_ap','fpr','recall','pixel_auroc','pixel_ap','aupro_005','aupro_030','small_region_hit_rate','region_hit_rate','component_mean_coverage']
    result={};byseed={}
    for condition in CONDITIONS:
        result[condition]={}
        for a in ARMS:
            rr=[r for r in rows if r['arm']==a and r['condition']==condition]
            seeds=[]
            for seed in SEEDS:
                r=[x for x in rr if x['seed']==seed];assert len(r)==6
                v={k:float(np.mean([x[k] for x in r])) for k in names}
                v.update({k:int(sum(x[k] for x in r)) for k in counts});v['seed']=seed;seeds.append(v)
            value={k:dict(mean=float(np.mean([s[k] for s in seeds])),sd=float(np.std([s[k] for s in seeds],ddof=1))) for k in names}
            value['counts_sum_3seeds']={k:int(sum(s[k] for s in seeds)) for k in counts}
            value['seeds']=seeds;value['worst_class_recall']=min(r['recall'] for r in rr);value['worst_class_fpr']=max(r['fpr'] for r in rr)
            result[condition][a]=value
    save(OUT/'macro.json',result)
    labels={s['image']:s['label'] for s in m['samples'] if s['role']=='test'}
    tables={};tau=read(OUT/'thresholds.json');rng=np.random.default_rng(20261022)
    class_weights={cls:paired_weights([labels[x] for x in spec['test']],2000,rng) for cls,spec in m['classes'].items()}
    index={(r['class_name'],r['seed'],r['condition'],r['image']):r for r in records if r['role']=='test'}
    boot={}
    for c in CONDITIONS:
        boot[c]={a:np.zeros((2000,4)) for a in ARMS}
        for cls,spec in m['classes'].items():
            y=[labels[x] for x in spec['test']];weights=class_weights[cls]
            for seed in SEEDS:
                for a in ARMS:
                    values=[index[cls,seed,c,x]['scores'][a] for x in spec['test']]
                    boot[c][a]+=weighted_metrics(y,values,tau[cls][str(seed)][a],weights)/18
    intervals=[]
    for c in CONDITIONS:
        for a in ARMS:
            delta=boot[c][a]-boot[c]['AD']
            row=dict(condition=c,arm=a,anchor='AD')
            for j,k in enumerate(['image_auroc','image_ap','fpr','recall']):
                row[k+'_delta']=result[c][a][k]['mean']-result[c]['AD'][k]['mean']
                row[k+'_ci95_low'],row[k+'_ci95_high']=map(float,np.quantile(delta[:,j],[.025,.975]))
            intervals.append(row)
    csvwrite(OUT/'paired_deltas.csv',intervals)
    f_intervals=[]
    for c in CONDITIONS:
        for arm in ['AD','E_mean']:
            for delta in [0,.25,.5,1]:
                ac=np.zeros(2000);er=np.zeros(2000);rac=np.zeros(2000);rer=np.zeros(2000)
                for cls,spec in m['classes'].items():
                    y=np.array([labels[x] for x in spec['test']],bool);w=class_weights[cls]
                    order=np.argsort([seed_for('af-random-abstention-v1',x) for x in spec['test']],kind='stable')
                    for seed in SEEDS:
                        ss=np.array([index[cls,seed,c,x]['scores'][arm] for x in spec['test']])
                        state=selective(ss,tau[cls][str(seed)][arm],read(OUT/'normal_fits.json')[cls][str(seed)][arm]['scale'],delta)
                        accepted=state!=2;err=((state==0)&y)|((state==1)&~y)
                        random=np.zeros(len(y),bool);random[order[:accepted.sum()]]=True
                        orig=ss>tau[cls][str(seed)][arm]
                        ac+=w@accepted;er+=w@err;rac+=w@random;rer+=w@((orig!=y)&random)
                risk=np.divide(er,ac,out=np.zeros_like(er),where=ac>0)
                risk_random=np.divide(rer,rac,out=np.zeros_like(er),where=rac>0)
                f_intervals.append(dict(condition=c,arm=arm,delta=delta,
                    risk_ci95_low=float(np.quantile(risk,.025)),risk_ci95_high=float(np.quantile(risk,.975)),
                    risk_minus_random_ci95_low=float(np.quantile(risk-risk_random,.025)),
                    risk_minus_random_ci95_high=float(np.quantile(risk-risk_random,.975)),
                    coverage_ci95_low=float(np.quantile(ac/2880,.025)),coverage_ci95_high=float(np.quantile(ac/2880,.975))))
    csvwrite(OUT/'selective_paired_deltas.csv',f_intervals)
    clean={}
    for r in records:
        if r['role']=='test' and r['condition']=='clean':clean[r['class_name'],r['seed'],r['image']]=r
    flips=[]
    for c in CONDITIONS[1:]:
        for a in ARMS:
            t=defaultdict(int)
            for r in records:
                if r['role']!='test' or r['condition']!=c:continue
                cls,seed,image=r['class_name'],r['seed'],r['image'];threshold=tau[cls][str(seed)][a]
                before=clean[cls,seed,image]['scores'][a]>threshold;after=r['scores'][a]>threshold;y=labels[image]
                t['correct_to_wrong']+=int(before==y and after!=y);t['wrong_to_correct']+=int(before!=y and after==y)
                t['introduced_FP']+=int(not y and not before and after);t['removed_FP']+=int(not y and before and not after)
                t['lost_TP']+=int(y and before and not after);t['rescued_FN']+=int(y and not before and after)
            flips.append(dict(condition=c,arm=a,**t))
    csvwrite(OUT/'stress_flips.csv',flips)

def main(workers):
    receipt=read(OUT/'score_receipt.json')
    assert receipt['status']=='SCORES_FROZEN_BEFORE_LABEL_EVALUATION'
    assert sha(OUT/'scores.json.gz')==receipt['scores_sha256']
    assert sha(OUT/'normal_fits.json')==receipt['fits_sha256']
    assert sha(OUT/'thresholds.json')==receipt['thresholds_sha256']
    save(OUT/'evaluation_protocol.json',dict(evaluator_sha256=sha(Path(__file__)),score_receipt_sha256=sha(OUT/'score_receipt.json'),
         histograms='nested65536/131072 and first normal+visible-anomaly exact subset; either error>.001 => exact full ranking; sensitivity not formal error bound',component='original GT identities, bilinear map-back sampling; strict pixel threshold',
         bootstrap=2000,bootstrap_seed=20261022,selective_control='label-blind fixed image hash at matched accepted count; diagnostic only',
         claimed_scope='exposed development, fixed synthetic shifts',started_unix=time.time()))
    m=read(MANIFEST);jobs=[]
    for cls in m['classes']:
        for seed in SEEDS:
            for condition in CONDITIONS:
                if not (OUT/'evaluation_parts'/f'{cls}_{seed}_{condition}.json').exists():jobs.append((cls,seed,condition))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(evaluate_one,*j) for j in jobs]
        for i,f in enumerate(as_completed(futures)):
            print(json.dumps(dict(completed=i+1,total=len(jobs),**f.result())),flush=True)
    rows=[];repairs=[];gt=[]
    for path in sorted((OUT/'evaluation_parts').glob('*.json')):
        r=read(path);rows.extend(r['rows']);repairs.extend(r['repairs']);gt.append({k:v for k,v in r.items() if k.startswith('gt_')})
    assert len(rows)==6*3*4*len(ARMS)
    csvwrite(OUT/'per_class.csv',rows)
    records=gzread(OUT/'scores.json.gz')
    csvwrite(OUT/'selective.csv',selective_metrics(records,m,read(OUT/'thresholds.json'),read(OUT/'normal_fits.json')))
    aggregate(rows,records,m)
    save(OUT/'evaluation_receipt.json',dict(status='COMPLETE',class_arm_rows=len(rows),exact_repairs=len(repairs),
         repairs=repairs,per_class_sha256=sha(OUT/'per_class.csv'),macro_sha256=sha(OUT/'macro.json'),
         selective_sha256=sha(OUT/'selective.csv'),evaluator_sha256=sha(Path(__file__)),completed_unix=time.time()))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);a=p.parse_args();main(a.workers)
