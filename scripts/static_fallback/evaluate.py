"""Evaluate one sealed fallback candidate; prior controls remain byte-identical."""
import sys,time,argparse,importlib.util,csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.static_fallback.core import *
from scipy.ndimage import label
from sklearn.metrics import roc_auc_score,average_precision_score
from research.course.metrics import PixelHistogram
spec=importlib.util.spec_from_file_location('fallback_exact_oracle',ROOT/'scripts/diagnostics/analyze_ad_upsampling.py');oracle=importlib.util.module_from_spec(spec);spec.loader.exec_module(oracle)
PIXEL=('pixel_auroc','pixel_ap','aupro_005','aupro_030')
def change(y,a,b):
    if y:return 'rescued_FN' if a and not b else 'lost_TP' if b and not a else 'both_TP' if a else 'both_FN'
    return 'introduced_FP' if a and not b else 'corrected_FP' if b and not a else 'both_FP' if a else 'both_TN'
def main(run,anchor,scores,evaluation,out):
    started=time.time();check_plan();assert not out.exists();idx=authenticate(run,anchor)
    seal=read(scores/'score_receipt.json');assert seal['status']=='SCORES_SEALED' and seal['plan_sha256']==sha(DEST/'plan.json')
    for n,h in seal['artifacts'].items():assert sha(scores/n)==h,n
    gtseal=read(ENTRY/'evidence/crop6_v1/evaluationinput_seal.json')['artifacts']
    for n in ['index.json','masks.npz']:assert sha(evaluation/n)==gtseal['evaluation/'+n]
    out.mkdir(parents=True);gidx=read(evaluation/'index.json');loc={(r['image'],r['condition']):i for i,r in enumerate(gidx)};masks=np.load(evaluation/'masks.npz')['masks'];support=np.load(run/'support.npy',mmap_mode='r');route=routes(read(run/'geometry.json'))
    assert [r['raw_crop_index'] for r in read(scores/'routes.json')]==route.tolist()
    oldmetrics=read(ENTRY/'moving_v1/evaluation_results/metrics.json');metrics=[r for r in oldmetrics if r['arm'] in CONTROLS];numeric=[];predictions=[];paired=[];components=[]
    with (ENTRY/'diagnosis_v1/attribution/components.csv').open() as f:oldcomponents={(int(r['seed']),r['condition'],r['image'],int(r['component']),r['arm']):r for r in csv.DictReader(f) if r['arm'] in ('MovingHi','StaticHi')}
    for seed in SEEDS:
        folder=anchor/'groups'/f'chewinggum_s{seed}';whole=np.load(folder/'rawmaps.npy',mmap_mode='r');crop=np.load(run/f'crop_s{seed}.npy',mmap_mode='r');p=read(scores/f'parameters_s{seed}.json');vs=read(scores/f'scores_s{seed}.json');oldvs=read(run/f'scores_s{seed}.json');oldp=read(run/f'parameters_s{seed}.json');hv=read(folder/'scores.json');hp=read(folder/'parameters.json')
        for condition in CONDITIONS:
            ids=[i for i,r in enumerate(idx) if r['group']=='test' and r['condition']==condition];assert len(ids)==150
            gt=[masks[loc[idx[i]['image'],condition]].astype(bool) for i in ids];y=np.array([gidx[loc[idx[i]['image'],condition]]['label'] for i in ids],bool);v=np.array([vs[i]['score'] for i in ids]);pred=v>p['threshold'];maps=[amap(whole,crop,support,i,route,p) for i in ids]
            for k,i in enumerate(ids):
                a=maps[k];assert abs(top(a)-vs[i]['map_top'])<1e-10 and abs(a.max()-vs[i]['map_max'])<1e-10
                predictions.append(dict(seed=seed,condition=condition,image=idx[i]['image'],label=int(y[k]),score=float(v[k]),threshold=p['threshold'],decision=bool(pred[k]),route='moving' if route[i]==2 else 'static_fallback'))
                for ctrl in CONTROLS:
                    cv=hv[i]['scores'][ctrl] if ctrl=='HiFusion' else oldvs[i]['scores'][ctrl];cp=hp['arms'][ctrl] if ctrl=='HiFusion' else oldp[ctrl];cd=cv>cp['threshold']
                    paired.append(dict(seed=seed,condition=condition,image=idx[i]['image'],label=int(y[k]),route=predictions[-1]['route'],control=ctrl,change=change(y[k],pred[k],cd),candidate_margin=float(v[k]-p['threshold']),control_margin=float(cv-cp['threshold'])))
                if y[k]:
                    labs,n=label(gt[k],np.ones((3,3)));q=np.quantile(a[~gt[k]],[.95,.975,.99,.995,.999])
                    for component in range(1,n+1):
                        mask=labs==component;values=a[mask];coverage=float((values>p['pixel_threshold']).mean());local=float(np.trapz(np.r_[0,[(values>t).mean() for t in q[::-1]]],np.r_[0,.001,.005,.01,.025,.05])/.05)
                        baseline={ctrl:oldcomponents[seed,condition,idx[i]['image'],component,ctrl] for ctrl in ['MovingHi','StaticHi']}
                        components.append(dict(seed=seed,condition=condition,image=idx[i]['image'],component=component,area448=int(mask.sum()),route=predictions[-1]['route'],coverage=coverage,e2e_coverage=coverage if pred[k] else 0,local_pro5=local,MovingHi_local_pro5=float(baseline['MovingHi']['local_pro5']),StaticHi_local_pro5=float(baseline['StaticHi']['local_pro5']),MovingHi_coverage=float(baseline['MovingHi']['coverage']),StaticHi_coverage=float(baseline['StaticHi']['coverage'])))
            im=dict(auroc=float(roc_auc_score(y,v)),ap=float(average_precision_score(y,v)),recall=float(pred[y].mean()),fpr=float(pred[~y].mean()),TP=int(pred[y].sum()),FN=int((~pred[y]).sum()),FP=int(pred[~y].sum()),TN=int((~pred[~y]).sum()),threshold=p['threshold'])
            select=list(np.flatnonzero(~y)[:2])+list(np.flatnonzero(y)[:2])
            for mode in ['independent','end_to_end']:
                actual=maps if mode=='independent' else [a if yes else np.zeros_like(a) for a,yes in zip(maps,pred)]
                lo=min(float(a.min()) for a in actual);hi=max(float(a.max()) for a in actual);hist=[PixelHistogram(lo,hi,b) for b in [65536,131072]]
                for a,g in zip(actual,gt):
                    for h in hist:h.add(a,g)
                sub=PixelHistogram(lo,hi,131072);subset=[actual[k] for k in select];targets=[gt[k] for k in select];cc=[]
                for a,g in zip(subset,targets):
                    sub.add(a,g);lab,n=label(g,np.ones((3,3)));cc.append([lab==j for j in range(1,n+1)])
                exact=oracle.pixel_curve(subset,targets,cc);low,high=hist[0].result(),hist[1].result();subresult=sub.result();diff=max(abs(low[k]-high[k]) for k in PIXEL);err=max(abs(exact[k]-subresult[k]) for k in PIXEL)
                numeric.append(dict(seed=seed,condition=condition,mode=mode,bin_delta=diff,exact_subset_delta=err,PASS=max(diff,err)<=.001))
                fp=sum(int((a>p['pixel_threshold']).sum()) for a,lab in zip(actual,y) if not lab)/50;tp=sum(int(((a>p['pixel_threshold'])&g).sum()) for a,g in zip(actual,gt));positive=sum(int(g.sum()) for g in gt)
                metrics.append(dict(seed=seed,condition=condition,arm=ARM,mode=mode,**im,**{k:high[k] for k in PIXEL},normal_fp_pixels_per_image=fp,pixel_recall=tp/positive,pixel_threshold=p['pixel_threshold']))
            print('evaluated',seed,condition,flush=True);assert time.time()-started<1800,'CPU_WALL_CAP'
    macro={a:{mode:{k:float(np.mean([r[k] for r in metrics if r['arm']==a and r['mode']==mode])) for k in ['auroc','ap','recall','fpr','pixel_ap','aupro_005','normal_fp_pixels_per_image']} for mode in ['independent','end_to_end']} for a in [ARM,*CONTROLS]}
    mechanism=[]
    for subset in ['all','static_fallback','moving']:
        for seed in [0,*SEEDS]:
            rr=[r for r in components if (subset=='all' or r['route']==subset) and (seed==0 or r['seed']==seed)]
            mechanism.append(dict(subset=subset,seed=seed,component_decisions=len(rr),delta_local_pro5_vs_MovingHi=float(np.mean([r['local_pro5']-r['MovingHi_local_pro5'] for r in rr])),delta_local_pro5_vs_StaticHi=float(np.mean([r['local_pro5']-r['StaticHi_local_pro5'] for r in rr])),delta_coverage_vs_MovingHi=float(np.mean([r['coverage']-r['MovingHi_coverage'] for r in rr]))))
    fallback=[r for r in mechanism if r['subset']=='static_fallback'];mechanism_pass=all(r['delta_local_pro5_vs_MovingHi']>=0 for r in fallback) and next(r for r in fallback if r['seed']==0)['delta_local_pro5_vs_MovingHi']>0
    # Strict point-estimate protection; marginal pixel signs are flagged separately.
    oldnumeric=read(ENTRY/'moving_v1/evaluation_results/numeric_checks.json');band=max(max(r['bin_delta'],r['exact_subset_delta']) for r in numeric)+max(max(r['bin_delta'],r['subset_exact_delta']) for r in oldnumeric)
    gates=[]
    for ctrl in ['MovingHi','StaticHi']:
        for mode in ['independent','end_to_end']:
            for k in ['auroc','recall','fpr','pixel_ap','aupro_005']:
                if mode=='independent' and k in ['auroc','recall','fpr']:continue
                delta=macro[ARM][mode][k]-macro[ctrl][mode][k];pixel=k in ['pixel_ap','aupro_005'];signed=-delta if k=='fpr' else delta
                gates.append(dict(control=ctrl,mode=mode,metric=k,delta=delta,PASS=signed>=-1e-12,numerically_marginal=bool(pixel and abs(delta)<=band)))
    for condition in CONDITIONS:
        for k in ['recall','fpr']:
            candidate=np.mean([r[k] for r in metrics if r['arm']==ARM and r['condition']==condition and r['mode']=='independent']);baseline=np.mean([r[k] for r in metrics if r['arm']=='MovingHi' and r['condition']==condition and r['mode']=='independent']);delta=float(candidate-baseline)
            gates.append(dict(control='MovingHi',condition=condition,metric=k,delta=delta,PASS=delta<=1e-12 if k=='fpr' else delta>=-1e-12,numerically_marginal=False))
    clear_fail=any(not g['PASS'] and not g['numerically_marginal'] for g in gates);marginal=any(g['numerically_marginal'] for g in gates)
    status='MECHANISM_ONLY_NO_GO' if mechanism_pass and clear_fail else 'NO_GO' if clear_fail or not mechanism_pass else 'INCONCLUSIVE_PIXEL_SIGN' if marginal else 'GO_DEVELOPMENT_ONLY'
    if not all(r['PASS'] for r in numeric):status='BLOCKED_NUMERICAL_QUALIFICATION'
    save(out/'metrics.json',metrics);csvwrite(out/'metrics.csv',metrics);save(out/'numeric_checks.json',numeric);csvwrite(out/'predictions.csv',predictions);csvwrite(out/'paired_images.csv',paired);csvwrite(out/'components.csv',components);csvwrite(out/'mechanism.csv',mechanism)
    save(out/'receipt.json',dict(status=status,mechanism_pass=mechanism_pass,macro=macro,gates=gates,pixel_observed_sensitivity_band=band,numerical_pass=all(r['PASS'] for r in numeric),candidate_metric_rows=24,control_metric_rows=96,score_seal_sha256=sha(scores/'score_receipt.json'),source_sha256=sha(__file__),artifacts={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()},model_forward_calls=0,gpu_used=False,elapsed_seconds=time.time()-started,scope='One post-diagnosis exposed-development candidate, no tuning or unseen confirmation; local mechanism endpoint separate from dataset AUPRO',deployment_efficiency='NOT_MEASURED; CPU cache evaluation time is not model runtime; requires both static and moving reference banks; route-selected query branch only'))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['run','anchor','scores','evaluation','out']:p.add_argument('--'+n,type=Path,required=True)
    main(**vars(p.parse_args()))
