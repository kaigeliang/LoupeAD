"""Post-seal complete-cohort MPDD evaluation; first stage permitted to decode GT."""
import argparse, json, time
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
from scipy.ndimage import label
from sklearn.metrics import roc_auc_score
from mpdd_confirmation import sha, read, write
try:
    from mpdd_metrics import PixelHistogram  # isolated frozen server snapshot
except ModuleNotFoundError:
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
    from research.course.metrics import PixelHistogram

def transitions(a,b):
    a=np.asarray(a,dtype=bool);b=np.asarray(b,dtype=bool)
    return dict(stable_success=int((a&b).sum()),gain=int((~a&b).sum()),loss=int((a&~b).sum()),stable_failure=int((~a&~b).sum()),net=int(b.sum()-a.sum()))
def main(run):
    start=time.monotonic();seal=read(run/'prediction_seal.json');assert seal['status']=='SEALED_BEFORE_MASK_DECODE'
    pred=run/'predictions'
    for p,h in seal['files'].items():assert sha(pred/p)==h,p
    qual=read(run/'qualification.json');rows=read(pred/'index.json');raw=run/'data/raw';results=[];region_rows=[]
    for c,spec in qual['classes'].items():
        gt={};orig={}
        for p in spec['test']:
            if p in spec['masks']:
                mask=np.asarray(Image.open(raw/spec['masks'][p]).convert('L'))>0
                assert mask.any(),p
                cc,n=label(mask,np.ones((3,3)));orig[p]=(cc,n)
                gt[p]=cv2.resize(mask.astype(np.uint8),(448,448),interpolation=cv2.INTER_NEAREST)>0
            else:gt[p]=np.zeros((448,448),bool)
        thresholds=read(pred/f'{c}_thresholds.json')['thresholds']
        for s in range(3):
            outputs={};metrics={}
            for k in [1,4]:
                rr=[r for r in rows if r['class_name']==c and r['seed']==s and r['k']==k];assert [r['image'] for r in rr]==spec['test']
                th,mt=thresholds[f'{s}:{k}'];scores=np.array([r['score'] for r in rr]);y=np.array([r['image'] in orig for r in rr]);alerts=scores>th
                lo=min(float(np.load(pred/r['map'],mmap_mode='r').min()) for r in rr);hi=max(float(np.load(pred/r['map'],mmap_mode='r').max()) for r in rr)
                hist=[PixelHistogram(lo,hi,bins=b) for b in [65536,131072]];coverage=[];gates=[]
                for r,alert in zip(rr,alerts):
                    m=np.load(pred/r['map']);p=r['image']
                    for h in hist:h.add(m,gt[p])
                    if p in orig:
                        cc,n=orig[p];upsampled=cv2.resize(m,(cc.shape[1],cc.shape[0]),interpolation=cv2.INTER_LINEAR)
                        hits=np.bincount(cc.ravel(),weights=(upsampled>mt).ravel(),minlength=n+1);areas=np.bincount(cc.ravel(),minlength=n+1)
                        cov=hits[1:]/areas[1:];coverage.extend(cov);gates.extend([bool(alert)]*n)
                        for region,(value,area) in enumerate(zip(cov,areas[1:]),1):region_rows.append(dict(class_name=c,seed=s,k=k,image=p,region=region,area=int(area),coverage=float(value),alert=bool(alert)))
                hm=[h.result() for h in hist];delta=max(abs(hm[0][key]-hm[1][key]) for key in ['pixel_ap','aupro_005']);assert delta<=.001,(c,s,k,delta)
                metrics[str(k)]=dict(image_auroc=float(roc_auc_score(y,scores)),normal_n=int((~y).sum()),anomaly_n=int(y.sum()),false_positives=int(alerts[~y].sum()),true_positives=int(alerts[y].sum()),fpr=float(alerts[~y].mean()),recall=float(alerts[y].mean()),image_threshold=th,map_threshold=mt,pixel=hm[0],histogram_sensitivity_max=delta)
                outputs[k]=dict(alerts=alerts,y=y,coverage=np.array(coverage),gates=np.array(gates))
            one,four=outputs[1],outputs[4];paired={}
            for gated in [False,True]:
                for cutoff,name in [(0,'any'),(.5,'half')]:
                    a=one['coverage']>cutoff;b=four['coverage']>cutoff
                    if gated:a=a&one['gates'];b=b&four['gates']
                    paired[('gated' if gated else 'always')+'_'+name]=transitions(a,b)
            results.append(dict(class_name=c,seed=s,metrics=metrics,regions=paired,normal_alerts=transitions(one['alerts'][~one['y']],four['alerts'][~four['y']]),anomaly_alerts=transitions(one['alerts'][one['y']],four['alerts'][four['y']])))
            print(c,s,paired,flush=True);assert time.monotonic()-start<1800,'CPU evaluation budget'
    aggregated={}
    for s in range(3):
        rr=[r for r in results if r['seed']==s];aggregated[str(s)]={}
        for field in ['regions','normal_alerts','anomaly_alerts']:
            if field=='regions':aggregated[str(s)][field]={name:{key:sum(r[field][name][key] for r in rr) for key in rr[0][field][name]} for name in rr[0][field]}
            else:aggregated[str(s)][field]={key:sum(r[field][key] for r in rr) for key in rr[0][field]}
        aggregated[str(s)]['macro_metrics']={str(k):{name:float(np.mean([r['metrics'][str(k)][name] for r in rr])) for name in ['image_auroc','fpr','recall']} for k in [1,4]}
    write(run/'region_outcomes.json',region_rows)
    write(run/'evaluation.json',dict(status='COMPLETE',prediction_seal_sha256=sha(run/'prediction_seal.json'),qualification_sha256=sha(run/'qualification.json'),evaluation_code_sha256=sha(__file__),results=results,aggregate=aggregated,cpu_seconds=time.monotonic()-start,interpretation='Descriptive; seeds and regions are not independent statistical samples. Controlled adaptation, not official defaults.'))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);main(ap.parse_args().run)
