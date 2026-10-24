"""Evaluate the complete sealed clean screen, with same-path strong controls."""
import sys,time,argparse,importlib.util
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.normal_subspace.core import *
from scipy.ndimage import label
from research.course.metrics import PixelHistogram
spec=importlib.util.spec_from_file_location('subspace_exact',ROOT/'scripts/diagnostics/analyze_ad_upsampling.py');oracle=importlib.util.module_from_spec(spec);spec.loader.exec_module(oracle)
spec=importlib.util.spec_from_file_location('subspace_rank',CROP/'evaluate.py');ranker=importlib.util.module_from_spec(spec);spec.loader.exec_module(ranker)
PIXEL=('pixel_auroc','pixel_ap','aupro_005','aupro_030')
def main(scores,evaluation,out):
    start=time.time();check();assert not out.exists();seal=read(scores/'receipt.json');assert seal['status']=='SCORES_SEALED' and seal['plan_sha256']==sha(OUT/'plan.json')
    for n,h in seal['artifacts'].items():assert sha(scores/n)==h,n
    gtseal=read(CROP/'evaluationinput_seal.json')['artifacts']
    for n in ['index.json','masks.npz']:assert sha(evaluation/n)==gtseal['evaluation/'+n]
    gidx=read(evaluation/'index.json');loc={(r['image'],r['condition']):i for i,r in enumerate(gidx)};masks=np.load(evaluation/'masks.npz')['masks'];records=read(scores/'scores.json');params=read(scores/'parameters.json');out.mkdir(parents=True);metrics=[];numeric=[];paired=[];predictions=[]
    for tag,p in params.items():
        cls,seedtext=tag.rsplit('_s',1);seed=int(seedtext);rr=[r for r in records if r['class_name']==cls and r['seed']==seed and r['group']=='test'];gt=[masks[loc[r['image'],'clean']].astype(bool) for r in rr];y=np.array([gidx[loc[r['image'],'clean']]['label'] for r in rr],bool)
        folder=scores/tag;grids=np.load(folder/'grids.npy',mmap_mode='r');ad=np.load(folder/'ad.npy',mmap_mode='r');multi=np.load(folder/'multi.npy',mmap_mode='r');j=next(r['index'] for r in rr);assert j==100
        labels=[];cc=[]
        for g in gt:
            lab,n=label(g,np.ones((3,3)));labels.append((lab,n));cc.append([lab==k for k in range(1,n+1)])
        for arm in ARMS:
            v=np.array([r['scores'][arm] for r in rr]);tau=p[arm]['threshold'];pred=v>tau;im=ranker.detection_metrics(y,v,tau);maps=[render(grids[r['index'],ARMS.index(arm)]) if arm in ARMS[:3] else render(ad[r['index']] if arm=='AD_P' else multi[r['index']]) for r in rr]
            lo=min(float(a.min()) for a in maps);hi=max(float(a.max()) for a in maps);hist=[PixelHistogram(lo,hi,b) for b in [65536,131072]]
            for a,g in zip(maps,gt):
                for h in hist:h.add(a,g)
            low,high=hist[0].result(),hist[1].result();select=list(np.flatnonzero(~y)[:2])+list(np.flatnonzero(y)[:2]);sub=PixelHistogram(lo,hi,131072)
            for k in select:sub.add(maps[k],gt[k])
            exact=oracle.pixel_curve([maps[k] for k in select],[gt[k] for k in select],[cc[k] for k in select]);subr=sub.result();bd=max(abs(high[k]-low[k]) for k in PIXEL);ed=max(abs(subr[k]-exact[k]) for k in PIXEL);fallback=False
            if max(bd,ed)>.001:
                high=oracle.pixel_curve(maps,gt,cc);fallback=True
            numeric.append(dict(class_name=cls,seed=seed,arm=arm,bin_delta=bd,exact_subset_delta=ed,full_exact=fallback,PASS=max(bd,ed)<=.001 or fallback))
            joint=hit=total=0;normalfp=0;tpix=pos=0;pt=p[arm]['pixel_threshold']
            for i,(r,a,g) in enumerate(zip(rr,maps,gt)):
                labs,n=labels[i];n_hit=sum(bool((a[labs==k]>pt).any()) for k in range(1,n+1));hit+=n_hit;total+=n;joint+=n_hit if pred[i] else 0;normalfp+=int((a>pt).sum()) if not y[i] else 0;tpix+=int(((a>pt)&g).sum());pos+=int(g.sum())
                predictions.append(dict(class_name=cls,seed=seed,arm=arm,image=r['image'],label=int(y[i]),score=float(v[i]),threshold=tau,decision=bool(pred[i]),hit_components=n_hit,components=n))
                for ctrl in ['AD_P','Amulti']:
                    if arm in [ctrl]:continue
                    cd=r['scores'][ctrl]>p[ctrl]['threshold'];change=('rescued_FN' if pred[i] and not cd else 'lost_TP' if cd and not pred[i] else 'unchanged') if y[i] else ('introduced_FP' if pred[i] and not cd else 'corrected_FP' if cd and not pred[i] else 'unchanged')
                    paired.append(dict(class_name=cls,seed=seed,arm=arm,control=ctrl,image=r['image'],change=change))
            metrics.append(dict(class_name=cls,seed=seed,arm=arm,**im,**{k:high[k] for k in PIXEL},hit_components=hit,joint_hit_components=joint,components=total,joint_hit_rate=joint/total,normal_fp_pixels_per_image=normalfp/int((~y).sum()),pixel_recall=tpix/pos,pixel_threshold=pt))
        print('evaluated',tag,'elapsed',round(time.time()-start),flush=True);assert time.time()-start<3600,'CPU_CAP'
    keys=['auroc','ap','recall','fpr','pixel_ap','aupro_005','joint_hit_rate'];macro={a:{k:float(np.mean([r[k] for r in metrics if r['arm']==a])) for k in keys} for a in ARMS};gates=[]
    for a in ARMS[:2]:
        aa=macro[a];base=macro['AD_P'];checks={k:(aa[k]<=base[k]+1e-12 if k=='fpr' else aa[k]>=base[k]-1e-12) for k in keys};strong=all(aa[k]>=macro['Amulti'][k]-1e-12 for k in ['pixel_ap','joint_hit_rate']);positive=any(aa[k]>base[k]+1e-12 for k in ['auroc','recall','pixel_ap']);system=all(checks.values()) and positive
        gates.append(dict(arm=a,vs_AD_P=checks,clean_system_screen_pass=system,spatial_vs_Amulti_pass=strong,qualifies_for_robustness=system and strong))
    csvwrite(out/'metrics.csv',metrics);save(out/'metrics.json',metrics);save(out/'numeric.json',numeric);csvwrite(out/'predictions.csv',predictions);csvwrite(out/'paired.csv',paired)
    save(out/'receipt.json',dict(status='CLEAN_SCREEN_COMPLETE',macro=macro,gates=gates,primary='PCA_NN',secondary='PCA99',numeric_pass=all(r['PASS'] for r in numeric),numeric_cells=len(numeric),full_exact_cells=sum(r['full_exact'] for r in numeric),score_receipt_sha256=sha(scores/'receipt.json'),source_sha256=sha(__file__),elapsed_seconds=time.time()-start,encoder_forwards=0,gpu_used=False,scope='Exposed old-six clean development screening; not robust improvement or independent confirmation. All predefined arms retained. Pixel metrics independent; joint hit requires image NG and component hit.',artifacts={p.name:sha(p) for p in out.iterdir() if p.is_file()}))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['scores','evaluation','out']:p.add_argument('--'+n,type=Path,required=True)
    main(**vars(p.parse_args()))
