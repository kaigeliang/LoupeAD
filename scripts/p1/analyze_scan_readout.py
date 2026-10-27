"""Fit scan normalizers on disjoint normals, seal readouts, then evaluate dev labels."""
import argparse,collections,hashlib,json
from pathlib import Path
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.metrics import roc_auc_score,average_precision_score
from common import ROOT,OUT,save_json,sha256

SCALES=(2,4,8)
ARMS=('top1','max','scan','permuted_scan')
EVALUATED_ARMS=ARMS+('rotation_score_mean',)


def components(d,keep,hw,salt):
    d=np.asarray(d,dtype=np.float32).reshape(hw);keep=np.asarray(keep,dtype=bool).reshape(hw)
    if not keep.any() or not np.isfinite(d).all():raise ValueError('INVALID_GRID')
    rng=np.random.default_rng(int(hashlib.sha256(salt.encode()).hexdigest()[:16],16));permuted=d.copy()
    permuted[keep]=d[keep][rng.permutation(int(keep.sum()))]
    if not np.array_equal(np.sort(permuted[keep]),np.sort(d[keep])) or not np.array_equal(permuted[~keep],d[~keep]):raise ValueError('PERMUTATION_INVARIANT_FAIL')
    result={}
    for label,a in (('scan',d),('permuted_scan',permuted)):
        values=[]
        for n in SCALES:
            w=sliding_window_view(a,(n,n));m=sliding_window_view(keep,(n,n));count=m.sum(axis=(-2,-1));valid=count>=n*n//2
            if not valid.any():raise ValueError('NO_VALID_WINDOW')
            means=np.divide((w*m).sum(axis=(-2,-1)),count,out=np.zeros_like(count,dtype=np.float64),where=count>0)
            values.append(float(means[valid].max()))
        result[label]=values
    result['max']=float(d[keep].max());return result


def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);args=p.parse_args();run=args.run.resolve()
    planpath=ROOT/'research/outputs/scan_readout_screen_v1/protocol.json';plan=json.loads(planpath.read_text())
    if sha256(__file__)!=plan['analyzer_sha256']:raise ValueError('ANALYZER_HASH_MISMATCH')
    for name,digest in plan['input_sha256'].items():
        if sha256(ROOT/name)!=digest:raise ValueError('INPUT_HASH_MISMATCH:'+name)
    done=json.loads((run/'completion.json').read_text());seal=json.loads((run/'scoring_seal.json').read_text());cfg=json.loads((run/'run_config.json').read_text())
    if done['forward_images']!=728 or done['score_rows']!=1056 or done['map_files']!=1056 or cfg['protocol_sha256']!=sha256(planpath) or seal['scores_sha256']!=sha256(run/'scores.json') or seal['map_manifest_sha256']!=sha256(run/'map_manifest.json'):raise ValueError('INCOMPLETE_OR_UNSEALED_MAPS')
    maps=json.loads((run/'map_manifest.json').read_text());captured=json.loads((run/'scores.json').read_text())
    original={(r['class_name'],r['seed'],r['image'],r['role']):r['score'] for r in captured}; groups=collections.defaultdict(list)
    for rec in maps:
        path=run/rec['path']
        if sha256(path)!=rec['sha256']:raise ValueError('MAP_HASH_MISMATCH')
        v=np.load(path);key=(rec['class'],rec['seed'],rec['image'],rec['role']);salt='scan-permute-v1|'+rec['class']+'|'+str(rec['seed'])+'|'+rec['image']
        comp=components(v['raw_distance'],v['keep_mask'],tuple(v['grid_hw']),salt)
        groups[(rec['class'],rec['seed'])].append({'image':rec['image'],'role':rec['role'],'top1':original[key],**comp})
    fits=[];scores=[]
    for (cls,seed),data in sorted(groups.items()):
        fit=[x for x in data if x['role']=='normal_fit'];cal=[x for x in data if x['role']=='calibration'];dev=[x for x in data if x['role']=='development_query']
        if len(fit)!=32 or len(cal)!=32 or len(dev)!=24:raise ValueError('SPLIT_COUNT_MISMATCH')
        stats={}
        for arm in ('scan','permuted_scan'):
            values=np.asarray([x[arm] for x in fit],dtype=np.float64);mu=values.mean(axis=0);sd=values.std(axis=0,ddof=1)
            if not np.all(np.isfinite(sd)) or np.any(sd<=1e-8):raise ValueError('FIT_SCALE_DEGENERATE')
            stats[arm]=(mu,sd);fits.append({'class':cls,'seed':seed,'arm':arm,'fit_count':len(fit),'mean':mu.tolist(),'std_ddof1':sd.tolist()})
        for x in data:
            for arm in ARMS:
                score=float(np.max((np.asarray(x[arm])-stats[arm][0])/stats[arm][1])) if arm in stats else x[arm]
                scores.append({'class':cls,'seed':seed,'image':x['image'],'role':x['role'],'arm':arm,'score':score})
    old_rotation=json.loads((ROOT/plan['rotation_control_scores_path']).read_text())
    for r in old_rotation:
        if r['arm']=='score_mean' and r['k']==4:
            scores.append({'class':r['class_name'],'seed':r['seed'],'image':r['image'],'role':r['role'],'arm':'rotation_score_mean','score':r['score']})
    if sum(x['arm']=='rotation_score_mean' for x in scores)!=672:raise ValueError('ROTATION_CONTROL_COUNT')
    out=run/'analysis'
    if out.exists():raise ValueError('ANALYSIS_EXISTS')
    save_json(out/'fit_stats.json',fits);save_json(out/'scores.json',scores)
    save_json(out/'readout_seal.json',{'scores_sha256':sha256(out/'scores.json'),'fit_stats_sha256':sha256(out/'fit_stats.json'),'score_rows':len(scores),'plan_sha256':sha256(planpath)})
    selection=json.loads((OUT/'selection_manifest.json').read_text());labels={x['image']:int(x['label']=='anomaly') for x in selection['samples'] if x['role']=='development_query'}
    metrics=[]
    for cls,seed in sorted(groups):
        for arm in EVALUATED_ARMS:
            rows=[r for r in scores if r['class']==cls and r['seed']==seed and r['arm']==arm];cal=sorted(r['score'] for r in rows if r['role']=='calibration');dev=[r for r in rows if r['role']=='development_query']
            y=np.asarray([labels[r['image']] for r in dev]);s=np.asarray([r['score'] for r in dev]);tau=cal[-1];pred=s>tau
            metrics.append({'class':cls,'seed':seed,'arm':arm,'threshold':float(tau),'auroc':float(roc_auc_score(y,s)),'ap':float(average_precision_score(y,s)),
                            'fp':int(pred[y==0].sum()),'fn':int((~pred[y==1]).sum())})
    classes=cfg['config']['classes'];deltas={}
    for cls in classes:
        subset=[x for x in metrics if x['class']==cls];avg=lambda arm,k:float(np.mean([x[k] for x in subset if x['arm']==arm]))
        deltas[cls]={k:avg('scan',k)-avg('top1',k) for k in ('fp','fn','auroc')}
    agg=lambda arm,k:sum(x[k] for x in metrics if x['arm']==arm)/3
    fp={arm:agg(arm,'fp') for arm in EVALUATED_ARMS};fn={arm:agg(arm,'fn') for arm in EVALUATED_ARMS}
    auroc=lambda arm:float(np.mean([x['auroc'] for x in metrics if x['arm']==arm]))
    qualified=(fn['scan']<=fn['top1']-2 and fp['scan']<=fp['top1']+1 and
       fn['scan']<=fn['max']+1 and fp['scan']<=fp['max']+1 and
       auroc('scan')>=auroc('top1')-.02 and auroc('scan')>=auroc('permuted_scan')+.01 and
       max(v['fn'] for v in deltas.values())<=2 and sum(v['fn']<0 for v in deltas.values())>=2)
    result={'status':'SCREEN_QUALIFIED_FOR_FURTHER_STUDY' if qualified else 'SCREEN_CRITERIA_NOT_MET',
            'per_class_scan_minus_top1':deltas,'mean_fp_per_48':fp,'mean_fn_per_48':fn,
            'macro_auroc':{arm:auroc(arm) for arm in EVALUATED_ARMS},
            'scope':'Development only; 3 reference seeds share same query images. 32 normal-fit images and 32 separate calibration normals per class, plus K4 reference. One fixed permutation is a negative control, not a valid permutation p-value. Rotation score-average is a higher-cost prior control, not an equal-forward-cost arm; localization maps unchanged, no pixel AP improvement claim. Adaptive development selection limits inference.'}
    save_json(out/'metrics.json',metrics);save_json(out/'summary.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
