"""CPU evaluation of frozen D050 predictions. Real GT is decoded only here."""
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
from research.course.p3_af import SEEDS,CONDITIONS,render,shift_gt
from research.course.metrics import PixelHistogram
from research.course.p3_readout import weighted_metrics,paired_weights
from scripts.course.run_p3_dpm_s1 import OUT,WORK,raw_path,load_maps,ARMS

UNIQUE=ARMS
ALIASES={}

def csvwrite(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    columns=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(rows)

def gzread(path):
    with gzip.open(path,'rt') as f:return json.load(f)

def load_grids(cls,seed,image,c,fit):
    return load_maps(cls,seed,image,c,fit)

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
    split=read(OUT/'s1_protocol.json')['normal_groups'][cls]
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
        gg=load_grids(cls,seed,image,condition,fit)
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
            if g['gt'].any():
                t['gt_mean_score_sum']+=float(value[g['gt']].mean());t['gt_images']+=1
                t['gt_delta_vs_M0_sum']+=float((value-aa['M0'])[g['gt']].mean())
                t['gt_delta_vs_M2_sum']+=float((value-aa['M2'])[g['gt']].mean())
            bg=~g['gt']
            if bg.any():
                t['background_mean_score_sum']+=float(value[bg].mean());t['background_images']+=1
                t['background_delta_vs_M0_sum']+=float((value-aa['M0'])[bg].mean())
                t['background_delta_vs_M2_sum']+=float((value-aa['M2'])[bg].mean())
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

def summarize(rows,records,m):
    counts=['FP','FN','TP','TN','joint_tp','small_hits','small_regions','region_hits','visible_regions']
    names=['image_auroc','image_ap','fpr','recall','pixel_auroc','pixel_ap','aupro_005','aupro_030','small_region_hit_rate','region_hit_rate','component_mean_coverage']
    result={}
    for c in CONDITIONS:
        result[c]={}
        for a in ARMS:
            seeds=[]
            for seed in SEEDS:
                rr=[r for r in rows if r['arm']==a and r['condition']==c and r['seed']==seed];assert len(rr)==6
                v={k:float(np.mean([r[k] for r in rr])) for k in names};v.update({k:int(sum(r[k] for r in rr)) for k in counts});v['seed']=seed;seeds.append(v)
            result[c][a]={k:dict(mean=float(np.mean([s[k] for s in seeds])),sd=float(np.std([s[k] for s in seeds],ddof=1))) for k in names}
            result[c][a].update(counts_sum_3seeds={k:sum(s[k] for s in seeds) for k in counts},seeds=seeds)
    save(OUT/'macro.json',result)
    raw_ranking=[]
    labels_for_raw={s['image']:s['label'] for s in m['samples'] if s['role']=='test'}
    for c in CONDITIONS:
        for cls in m['classes']:
            for seed in SEEDS:
                rr=[r for r in records if r['class_name']==cls and r['seed']==seed and r['condition']==c and r['role']=='test']
                y=[labels_for_raw[r['image']] for r in rr]
                for a in ARMS:
                    v=[r['global_scores'][a] for r in rr]
                    raw_ranking.append(dict(class_name=cls,seed=seed,condition=c,arm=a,image_auroc=roc_auc_score(y,v),image_ap=average_precision_score(y,v),target_calibration_used=100,threshold='N/A'))
    csvwrite(OUT/'branch_readout_ranking.csv',raw_ranking)
    labels={s['image']:s['label'] for s in m['samples'] if s['role']=='test'}
    tau=read(OUT/'thresholds.json');rng=np.random.default_rng(20261023)
    weights={cls:paired_weights([labels[x] for x in spec['test']],2000,rng) for cls,spec in m['classes'].items()}
    index={(r['class_name'],r['seed'],r['condition'],r['image']):r for r in records if r['role']=='test'}
    bootstrap={c:{a:np.zeros((2000,4)) for a in ARMS} for c in CONDITIONS};flips=[]
    for c in CONDITIONS:
        for cls,spec in m['classes'].items():
            y=np.array([labels[x] for x in spec['test']],bool)
            for seed in SEEDS:
                for a in ARMS:
                    v=np.array([index[cls,seed,c,x]['scores'][a] for x in spec['test']])
                    bootstrap[c][a]+=weighted_metrics(y,v,tau[cls][str(seed)][a],weights[cls])/18
                    for anchor in ['M0','M1','M2','M3','M4','M6','M7']:
                        b=np.array([index[cls,seed,c,x]['scores'][anchor] for x in spec['test']])>tau[cls][str(seed)][anchor];p=v>tau[cls][str(seed)][a]
                        flips.append(dict(class_name=cls,seed=seed,condition=c,arm=a,anchor=anchor,rescued_FN=int((y&~b&p).sum()),lost_TP=int((y&b&~p).sum()),added_FP=int((~y&~b&p).sum()),removed_FP=int((~y&b&~p).sum())))
    intervals=[]
    for c in CONDITIONS:
        for a in ARMS:
            for anchor in ['M0','M1','M2','M3','M4','M6','M7']:
                row=dict(condition=c,arm=a,anchor=anchor);delta=bootstrap[c][a]-bootstrap[c][anchor]
                for j,k in enumerate(['image_auroc','image_ap','fpr','recall']):
                    row[k+'_delta']=result[c][a][k]['mean']-result[c][anchor][k]['mean'];row[k+'_ci95_low'],row[k+'_ci95_high']=map(float,np.quantile(delta[:,j],[.025,.975]))
                intervals.append(row)
    # One predeclared aggregate paired test for each mechanism comparison, not best-of-three CIs.
    for a in ARMS:
        for anchor in ['M0','M1','M2','M3','M4','M6','M7']:
            delta=np.mean([bootstrap[c][a]-bootstrap[c][anchor] for c in CONDITIONS[:3]],axis=0)
            row=dict(condition='mean_clean_dim_bright',arm=a,anchor=anchor)
            for j,k in enumerate(['image_auroc','image_ap','fpr','recall']):
                row[k+'_delta']=float(np.mean([result[c][a][k]['mean']-result[c][anchor][k]['mean'] for c in CONDITIONS[:3]]))
                row[k+'_ci95_low'],row[k+'_ci95_high']=map(float,np.quantile(delta[:,j],[.025,.975]))
            intervals.append(row)
    csvwrite(OUT/'paired_deltas.csv',intervals);csvwrite(OUT/'paired_flips.csv',flips)
    # Exact identity check against the sealed previous P3 readout scores and thresholds.
    from scripts.course.run_p3_af import OUT as OLD
    previous=gzread(OLD/'scores.json.gz');oldidx={(r['class_name'],r['seed'],r['condition'],r['image']):r for r in previous}
    errors={a:[abs(r['scores'][a]-oldidx[r['class_name'],r['seed'],r['condition'],r['image']]['scores'][old]) for r in records] for a,old in [('M0','AD_P'),('M1','Amulti')]}
    oldtau=read(OLD/'thresholds.json')
    threshold_errors={a:max(abs(tau[cls][str(seed)][a]-oldtau[cls][str(seed)][old]) for cls in m['classes'] for seed in SEEDS) for a,old in [('M0','AD_P'),('M1','Amulti')]}
    assert all(max(v)<1e-5 for v in errors.values()) and max(threshold_errors.values())<1e-5
    save(OUT/'identity_score_audit.json',dict(status='PASS',scores_per_arm=len(records),max_abs={a:max(v) for a,v in errors.items()},threshold_errors=threshold_errors))
    return result,intervals

def gates(macro,rows,intervals):
    checks={}
    def test(name,v):checks[name]=bool(v)
    p,b=macro['clean']['M5'],macro['clean']['M0'];pc,bc=p['counts_sum_3seeds'],b['counts_sum_3seeds']
    test('retain_80pct_A_recall_gain',pc['FN']<=285)
    test('clean_AUROC_absolute',p['image_auroc']['mean']>=.96325)
    test('clean_pixel_AP_absolute',p['pixel_ap']['mean']>=.5222)
    for k in ['image_ap','pixel_ap']:test('clean_'+k,p[k]['mean']>=b[k]['mean'])
    test('clean_joint_tp',pc['joint_tp']>=bc['joint_tp'])
    for x,y in zip(p['seeds'],b['seeds']):test('clean_seed_'+str(x['seed']),x['FP']<=y['FP'] and x['FN']<=y['FN'])
    for c in CONDITIONS:
        p,b=macro[c]['M5'],macro[c]['M0']
        test(c+'_protection',p['counts_sum_3seeds']['FP']<=b['counts_sum_3seeds']['FP'] and p['fpr']['mean']<=b['fpr']['mean'] and p['recall']['mean']>=b['recall']['mean'])
        for cls in {r['class_name'] for r in rows}:
            ps=[r for r in rows if r['condition']==c and r['class_name']==cls and r['arm']=='M5'];bs=[r for r in rows if r['condition']==c and r['class_name']==cls and r['arm']=='M0']
            test(c+'_'+cls+'_FPR_guard',sum(r['FP'] for r in ps)/sum(r['normal_images'] for r in ps)-sum(r['FP'] for r in bs)/sum(r['normal_images'] for r in bs)<=.02+1e-12)
    for anchor in ['M3','M6','M7']:
        cs=CONDITIONS[:3]
        gain=np.mean([macro[c]['M5']['recall']['mean']-macro[c][anchor]['recall']['mean'] for c in cs])
        test('mechanism_'+anchor+'_recall',gain>=.01)
        test('mechanism_'+anchor+'_FP',all(macro[c]['M5']['counts_sum_3seeds']['FP']<=macro[c][anchor]['counts_sum_3seeds']['FP'] for c in CONDITIONS))
        test('mechanism_'+anchor+'_pixel',all(macro[c]['M5']['pixel_ap']['mean']>=macro[c][anchor]['pixel_ap']['mean'] for c in CONDITIONS))
        directions=[np.mean([macro[c]['M5']['seeds'][j]['recall']-macro[c][anchor]['seeds'][j]['recall'] for c in cs])>0 for j in range(3)]
        test('mechanism_'+anchor+'_seeds',sum(directions)>=2)
        test('mechanism_'+anchor+'_paired_evidence',any(r['recall_ci95_low']>0 for r in intervals if r['arm']=='M5' and r['anchor']==anchor and r['condition']=='mean_clean_dim_bright'))
    cs=CONDITIONS[:3]
    test('tail_M4_recall',np.mean([macro[c]['M5']['recall']['mean']-macro[c]['M4']['recall']['mean'] for c in cs])>=-.005)
    test('tail_M4_pixel',all(macro[c]['M5']['pixel_ap']['mean']>=macro[c]['M4']['pixel_ap']['mean'] for c in CONDITIONS))
    test('tail_M4_FP',all(macro[c]['M5']['counts_sum_3seeds']['FP']<=macro[c]['M4']['counts_sum_3seeds']['FP'] for c in CONDITIONS) and any(macro[c]['M5']['counts_sum_3seeds']['FP']<macro[c]['M4']['counts_sum_3seeds']['FP'] for c in CONDITIONS))
    # Fixed-coordinate heldout-normal tail is measured in S0, before refitting S1 scales.
    with (OUT/'S0_metrics.csv').open() as f:qual=list(csv.DictReader(f))
    test('tail_M4_q90',np.mean([float(r['normal_q90']) for r in qual if r['arm']=='M5'])<np.mean([float(r['normal_q90']) for r in qual if r['arm']=='M4']))
    failed=[k for k,v in checks.items() if not v]
    save(OUT/'gate_receipt.json',dict(status='NO_GO' if failed else 'PENDING_COST',checks=checks,failed=failed,S2='NOT_RUN',S3='NOT_RUN',exposed_development=True))

def main(workers):
    assert read(OUT/'S0_gate.json')['status']=='GO'
    assert read(OUT/'independent_S0_audit.json')['status']=='PASS'
    r=read(OUT/'score_receipt.json');assert r['status']=='SCORES_FROZEN_BEFORE_LABEL_EVALUATION'
    for name,field in [('scores.json.gz','scores_sha256'),('normal_fits.json','fits_sha256'),('thresholds.json','thresholds_sha256')]:assert sha(OUT/name)==r[field]
    save(OUT/'evaluation_protocol.json',dict(dependency_sha256={n:sha(ROOT/n) for n in ['research/course/metrics.py','research/course/p3_readout.py','research/course/p3_af.py','scripts/course/run_p3_dpm_s1.py','docs/P3_DPM_EXECUTION.md',str(MANIFEST.relative_to(ROOT))]},source_sha256=sha(Path(__file__)),score_receipt_sha256=sha(OUT/'score_receipt.json'),bootstrap=2000,bootstrap_seed=20261023,scope='exposed development, no independent confirmation',pixel_precision='65536/131072 + exact subset; errors>.001 trigger full exact',started_unix=time.time()))
    m=read(MANIFEST);jobs=[(cls,seed,c) for cls in m['classes'] for seed in SEEDS for c in CONDITIONS if not (OUT/'evaluation_parts'/f'{cls}_{seed}_{c}.json').exists()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(evaluate_one,*j) for j in jobs]
        for i,f in enumerate(as_completed(futures)):print(json.dumps(dict(completed=i+1,total=len(jobs),result=f.result())),flush=True)
    rows=[]
    for cls in m['classes']:
        for seed in SEEDS:
            for c in CONDITIONS:rows.extend(read(OUT/'evaluation_parts'/f'{cls}_{seed}_{c}.json')['rows'])
    assert len(rows)==576;csvwrite(OUT/'per_class.csv',rows)
    macro,intervals=summarize(rows,gzread(OUT/'scores.json.gz'),m);gates(macro,rows,intervals)
    save(OUT/'evaluation_receipt.json',dict(status='COMPLETE',metric_rows=len(rows),finished_unix=time.time()))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=2);main(p.parse_args().workers)
