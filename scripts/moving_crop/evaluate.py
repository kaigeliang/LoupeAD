"""CPU evaluation after sealed scores; independent/e2e pixel metrics and controls."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
import sys,json,importlib.util,argparse,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from scipy.ndimage import label
from sklearn.metrics import roc_auc_score,average_precision_score
from scripts.moving_crop.geometry_v2 import ROOT,fuse
from research.course.metrics import PixelHistogram
from research.course.visa12_baselines.common import read,save,sha
ENTRY=ROOT/'research/outputs/p3_crop_boundary_v1/moving_v1'
OLD=ENTRY.parent/'evidence/crop6_v1'
spec=importlib.util.spec_from_file_location('moving_exact_oracle',ROOT/'scripts/diagnostics/analyze_ad_upsampling.py');oracle=importlib.util.module_from_spec(spec);spec.loader.exec_module(oracle)
ARMS=('W_same_readout','HiFusion','LoFusion','StaticHi','StaticLo','MovingHi','MovingLo')
KEYS=('pixel_auroc','pixel_ap','aupro_005','aupro_030')
def main(run,anchor,evaluation,out):
    assert not out.exists();out.mkdir(parents=True)
    plan=read(ENTRY/'experiment_plan.json');assert plan['source_sha256']['scripts/moving_crop/evaluate.py']==sha(__file__)
    seal=read(run/'score_receipt.json');assert seal['status']=='SCORES_SEALED' and seal['plan_sha256']==sha(ENTRY/'experiment_plan.json')
    for n,h in seal['artifacts'].items():assert sha(run/n)==h,n
    gtseal=read(OLD/'evaluationinput_seal.json')['artifacts']
    for n in ['index.json','masks.npz']:assert sha(evaluation/n)==gtseal['evaluation/'+n]
    gtindex=read(evaluation/'index.json');gtloc={(r['condition'],r['image']):i for i,r in enumerate(gtindex)}
    masks=np.load(evaluation/'masks.npz',allow_pickle=False)['masks'];index=read(run/'index.json');support=np.load(run/'support.npy',mmap_mode='r')
    rows=[];numeric=[];start=time.time();predictions=[]
    for seed in (17,29,43):
        old=anchor/'groups'/f'chewinggum_s{seed}';oldparams=read(old/'parameters.json');oldscore=read(old/'scores.json');oldraw=np.load(old/'rawmaps.npy',mmap_mode='r');raw=np.load(run/f'crop_s{seed}.npy',mmap_mode='r');params=read(run/f'parameters_s{seed}.json');scores=read(run/f'scores_s{seed}.json')
        def amap(i,arm):
            if arm=='W_same_readout':return oldraw[i,0].astype(np.float64)
            if arm in ('HiFusion','LoFusion'):
                j=1 if arm=='HiFusion' else 2;s=oldparams['scales'];return (.5*oldraw[i,0]/s['W']['iqr']+.5*oldraw[i,j]/s['H' if j==1 else 'L']['iqr']).astype(np.float32)
            j=ARMS.index(arm)-3;p=params[arm];return fuse(oldraw[i,0],raw[i,j],support[i,j//2],p['whole_iqr'],p['crop_iqr'])
        for condition in ('clean','dim_070','bright_130','shift_12_m8'):
            ids=[i for i,r in enumerate(index) if r['group']=='test' and r['condition']==condition];assert len(ids)==150
            truth=[masks[gtloc[condition,index[i]['image']]].astype(bool) for i in ids]
            y=np.array([gtindex[gtloc[condition,index[i]['image']]]['label'] for i in ids],bool)
            for arm in ARMS:
                if arm in ARMS[:3]:v=np.array([oldscore[i]['scores'][arm] for i in ids]);tau=oldparams['arms'][arm]['threshold'];pt=float(np.sort([amap(i,arm).max() for i in range(50,100)])[48])
                else:v=np.array([scores[i]['scores'][arm] for i in ids]);tau=params[arm]['threshold'];pt=params[arm]['pixel_threshold']
                pred=v>tau;maps=[amap(i,arm) for i in ids]
                metrics=dict(auroc=float(roc_auc_score(y,v)),ap=float(average_precision_score(y,v)),recall=float(pred[y].mean()),fpr=float(pred[~y].mean()),TP=int(pred[y].sum()),FN=int((~pred[y]).sum()),FP=int(pred[~y].sum()),TN=int((~pred[~y]).sum()),threshold=tau)
                for i,s,decision in zip(ids,v,pred):predictions.append(dict(seed=seed,condition=condition,arm=arm,image=index[i]['image'],score=float(s),decision=bool(decision)))
                select=list(np.flatnonzero(~y)[:2])+list(np.flatnonzero(y)[:2])
                for mode in ('independent','end_to_end'):
                    actual=maps if mode=='independent' else [a if pr else np.zeros_like(a) for a,pr in zip(maps,pred)]
                    lo=min(float(a.min()) for a in actual);hi=max(float(a.max()) for a in actual);hist=[PixelHistogram(lo,hi,b) for b in (65536,131072)]
                    subset=[actual[k] for k in select];gt=[truth[k] for k in select];cc=[]
                    for g in gt:
                        lab,n=label(g,np.ones((3,3)));cc.append([lab==k for k in range(1,n+1)])
                    exact=oracle.pixel_curve(subset,gt,cc);sub=PixelHistogram(lo,hi,131072)
                    for a,g in zip(actual,truth):
                        for h in hist:h.add(a,g)
                    for a,g in zip(subset,gt):sub.add(a,g)
                    low,high=hist[0].result(),hist[1].result();diff=max(abs(low[k]-high[k]) for k in KEYS);err=max(abs(exact[k]-sub.result()[k]) for k in KEYS)
                    numeric.append(dict(seed=seed,condition=condition,arm=arm,mode=mode,bin_delta=diff,subset_exact_delta=err,PASS=max(diff,err)<=.001))
                    fp=sum(int((a>pt).sum()) for a,lab in zip(actual,y) if not lab)/int((~y).sum())
                    tp=sum(int(((a>pt)&g).sum()) for a,g in zip(actual,truth));positive=sum(int(g.sum()) for g in truth)
                    rows.append(dict(seed=seed,condition=condition,arm=arm,mode=mode,**metrics,**{k:high[k] for k in KEYS},normal_fp_pixels_per_image=fp,pixel_recall=tp/positive,pixel_threshold=pt))
                print(seed,condition,arm,flush=True)
                save(out/'progress.json',dict(completed=len(rows),total=168,elapsed_seconds=time.time()-start))
    macro={a:{k:float(np.mean([r[k] for r in rows if r['arm']==a and r['mode']=='end_to_end'])) for k in ('auroc','ap','recall','fpr','pixel_ap','aupro_005','normal_fp_pixels_per_image')} for a in ARMS}
    # Joint no-regression, all conditions/seeds retained; no winner-based parameter change.
    gate=[]
    for control in ('W_same_readout','HiFusion','LoFusion','StaticHi','StaticLo','MovingLo'):
        candidate=macro['MovingHi'];base=macro[control]
        gate.append(dict(control=control,PASS=all(candidate[k]>=base[k]-1e-12 for k in ('auroc','recall','pixel_ap','aupro_005')) and candidate['fpr']<=base['fpr']+1e-12,delta={k:candidate[k]-base[k] for k in candidate}))
    status='GO_DEVELOPMENT_ONLY' if all(r['PASS'] for r in gate) else 'NO_GO'
    if not all(r['PASS'] for r in numeric):status='BLOCKED_NUMERICAL_QUALIFICATION'
    save(out/'metrics.json',rows);save(out/'predictions.json',predictions);save(out/'numeric_checks.json',numeric)
    save(out/'receipt.json',dict(status=status,macro=macro,gates=gate,rows=len(rows),pixel_checks=len(numeric),numerical_pass=all(r['PASS'] for r in numeric),score_seal_sha256=sha(run/'score_receipt.json'),source_sha256=sha(__file__),elapsed_seconds=time.time()-start,scope='chewinggum development only; no unseen confirmation, no causal proof or broad-method claim',no_parameter_search=True))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);ap.add_argument('--anchor',type=Path,required=True);ap.add_argument('--evaluation',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();main(a.run,a.anchor,a.evaluation,a.out)
