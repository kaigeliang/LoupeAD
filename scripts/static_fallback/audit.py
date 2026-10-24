"""Independent calibration/rank replay, and optional raw-map reconstruction."""
import os,sys,time,argparse,importlib.util,csv
from pathlib import Path
sys.path.insert(0,os.environ.get('P3_FALLBACK_REPO',str(Path(__file__).resolve().parents[2])))
from scripts.static_fallback.core import ROOT,ENTRY,DEST,read,save,sha,csvwrite
import numpy as np

def linear_quantile(x,p):
    x=sorted(map(float,x));k=(len(x)-1)*p;i=int(k)
    return x[i]+(x[min(i+1,len(x)-1)]-x[i])*(k-i)
def scalar(a):
    x=np.asarray(a,dtype=np.float64).ravel();n=max(1,len(x)//100)
    return float(np.sort(x)[-n:].mean()),float(x.max())
def main(scores,evaluation,out,run=None,anchor=None):
    began=time.time();assert not out.exists();out.mkdir(parents=True)
    for folder,sealname in [(scores,'score_receipt.json'),(evaluation,'receipt.json')]:
        for n,h in read(folder/sealname)['artifacts'].items():assert sha(folder/n)==h,n
    spec=importlib.util.spec_from_file_location('fallback_independent_rank',ENTRY/'evidence/crop6_v1/evaluate.py');ind=importlib.util.module_from_spec(spec);spec.loader.exec_module(ind)
    metrics=read(evaluation/'metrics.json');index=read(scores/'index.json');routes=read(scores/'routes.json');truth={(r['image'],r['condition']):r['label'] for r in read(ENTRY/'evidence/crop6_v1/evaluation/index.json')}
    numeric=read(evaluation/'numeric_checks.json');assert len(numeric)==24 and all(r['PASS'] for r in numeric)
    old={(r['seed'],r['condition'],r['arm'],r['mode']):r for r in read(ENTRY/'moving_v1/evaluation_results/metrics.json')};control_checks=0
    for r in metrics:
        if r['arm']!='MovingStaticFallback':assert r==old[r['seed'],r['condition'],r['arm'],r['mode']];control_checks+=1
    fit_checks=score_checks=metric_checks=raw_checks=0;maxscore=maxmetric=maxraw=max_float64_drift=0.
    for seed in [17,29,43]:
        pp=read(scores/f'parameters_s{seed}.json');rr=read(scores/f'scores_s{seed}.json');assert len(rr)==700 and all(r['seed']==seed for r in rr)
        for attr,field in [('top','map_top'),('max','map_max')]:
            values=[r[field] for r in rr[:50]]
            for k,expected in [('median',linear_quantile(values,.5)),('iqr',linear_quantile(values,.75)-linear_quantile(values,.25))]:assert abs(pp[attr][k]-expected)<1e-12;fit_checks+=1
        for r in rr:
            rebuilt=max((r['map_top']-pp['top']['median'])/pp['top']['iqr'],(r['map_max']-pp['max']['median'])/pp['max']['iqr']);err=abs(rebuilt-r['score']);maxscore=max(maxscore,err);assert err<1e-12;score_checks+=1
        assert pp['threshold']==sorted(r['score'] for r in rr[50:100])[48];assert pp['pixel_threshold']==sorted(r['map_max'] for r in rr[50:100])[48];fit_checks+=2
        for r in metrics:
            if r['arm']!='MovingStaticFallback' or r['seed']!=seed or r['mode']!='independent':continue
            selected=[x for x in rr if x['group']=='test' and x['condition']==r['condition']];y=[truth[x['image'],x['condition']] for x in selected];v=[x['score'] for x in selected];m=ind.detection_metrics(y,v,pp['threshold'])
            for k in ['auroc','ap','recall','fpr','TP','FP','FN','TN']:
                err=abs(m[k]-r[k]);maxmetric=max(maxmetric,err);assert err<1e-12;metric_checks+=1
        if run is not None:
            assert anchor is not None
            raw=np.load(run/f'crop_s{seed}.npy',mmap_mode='r');w=np.load(anchor/'groups'/f'chewinggum_s{seed}'/'rawmaps.npy',mmap_mode='r');s=np.load(run/'support.npy',mmap_mode='r');geo=read(run/'geometry.json')
            crops=[];wholes=[]
            for i in range(50):
                j=2 if not geo[i]['geometry'][1]['reasons'] else 0;assert j==routes[i]['raw_crop_index'];crops.append(scalar(raw[i,j])[0]);wholes.append(scalar(w[i,0])[0])
            for k,x in [('crop_iqr',crops),('whole_iqr',wholes)]:assert abs(pp[k]-(linear_quantile(x,.75)-linear_quantile(x,.25)))<1e-12;raw_checks+=1
            # All calibration maps plus fixed first/last image of every test condition.
            ids=list(range(100))+[i for c in ['clean','dim_070','bright_130','shift_12_m8'] for i in [next(i for i,x in enumerate(index) if x['group']=='test' and x['condition']==c),max(i for i,x in enumerate(index) if x['group']=='test' and x['condition']==c)]]
            for i in ids:
                j=2 if not geo[i]['geometry'][1]['reasons'] else 0;assert j==routes[i]['raw_crop_index'];support=s[i,j//2];a=w[i,0].astype(np.float64)/pp['whole_iqr'];a[support]=.5*(a[support]+raw[i,j][support].astype(np.float64)/pp['crop_iqr'])
                t,m=scalar(a);max_float64_drift=max(max_float64_drift,abs(t-rr[i]['map_top']),abs(m-rr[i]['map_max']))
                # Frozen fuse retains float32 crop arithmetic before addition to float64 whole.
                # Reproduce that dtype contract; fully float64 arithmetic above is a sensitivity check.
                a=w[i,0].astype(np.float64)/pp['whole_iqr'];term=(raw[i,j]*.5)/pp['crop_iqr'];a[support]=a[support]*.5+term[support]
                t,m=scalar(a);err=max(abs(t-rr[i]['map_top']),abs(m-rr[i]['map_max']));maxraw=max(maxraw,err);assert err<1e-10;raw_checks+=1
    with (evaluation/'paired_images.csv').open() as f:paired=list(csv.DictReader(f))
    totals=[]
    for ctrl in ['MovingHi','StaticHi','HiFusion','MovingLo']:
        row=dict(control=ctrl)
        for change in ['rescued_FN','lost_TP','corrected_FP','introduced_FP']:
            group=[r for r in paired if r['control']==ctrl and r['change']==change];row[change]=len(group);row[change+'_unique_images']=len({r['image'] for r in group});row[change+'_fallback_decisions']=sum(r['route']=='static_fallback' for r in group)
        totals.append(row)
    csvwrite(out/'paired_totals.csv',totals)
    macro=read(evaluation/'receipt.json')['macro'];csvwrite(out/'macro.csv',[dict(arm=a,mode=mode,**values) for a,modes in macro.items() for mode,values in modes.items()])
    save(out/'receipt.json',dict(status='PASS',fit_threshold_checks=fit_checks,score_checks=score_checks,image_metric_checks=metric_checks,unchanged_control_rows=control_checks,raw_map_checks=raw_checks,score_max_error=maxscore,image_max_error=maxmetric,raw_max_error=maxraw,fully_float64_map_scalar_max_drift=max_float64_drift,pixel_numeric_checks=len(numeric),pixel_max_bin_delta=max(r['bin_delta'] for r in numeric),pixel_max_subset_error=max(r['exact_subset_delta'] for r in numeric),source_sha256=sha(__file__),score_seal_sha256=sha(scores/'score_receipt.json'),evaluation_seal_sha256=sha(evaluation/'receipt.json'),elapsed_seconds=time.time()-began,scope='Independent scalar arithmetic/tie-aware image ranks; optional raw-map/scale replay; does not independently reimplement full pixel evaluation'))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['scores','evaluation','out']:p.add_argument('--'+n,type=Path,required=True)
    for n in ['run','anchor']:p.add_argument('--'+n,type=Path)
    main(**vars(p.parse_args()))
