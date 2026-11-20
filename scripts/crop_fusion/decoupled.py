"""Proposed repair: low-detail image decision and high-detail localization.
Post-hoc hypothesis after crop pilot; not an independently validated improvement.
No new reference images, weight fitting, or threshold adjustment.
"""
import numpy as np


def top1(values):
    x=np.asarray(values).reshape(-1)
    k=max(1,int(.01*len(x)))
    return float(np.partition(x,len(x)-k)[-k:].mean())


def calibrate(low_detail_calibration_scores):
    a=np.asarray(low_detail_calibration_scores,dtype=np.float64)
    if a.shape!=(20,) or not np.isfinite(a).all():
        raise ValueError('Exactly20 normal calibration scores required')
    return float(np.quantile(a,.95,method='linear'))


def predict(high_fusion_map,low_fusion_map,normal_threshold):
    """Use final CropFusion_K/LoFusion_K maps, never the unfused crop branches.

    normal_threshold comes from calibrate() on the20 LoFusion_K image scores.
    Online computation needs whole+4Hi+4Lo encoder views (9 versus5 for Hi).
    """
    hi=np.asarray(high_fusion_map);lo=np.asarray(low_fusion_map)
    if hi.ndim!=2 or hi.shape!=lo.shape or not np.isfinite(hi).all() or not np.isfinite(lo).all():
        raise ValueError('Finite aligned two-dimensional maps required')
    if not np.isfinite(normal_threshold):raise ValueError('Finite normal threshold required')
    score=top1(lo)
    return dict(image_score=score,is_anomaly=score>normal_threshold,anomaly_map=hi)


def replay(run,output):
    """Alias existing low image scores/high pixel maps; explicitly post-hoc evidence."""
    import json
    import hashlib
    def load(name):return json.loads((run/name).read_text())
    def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    if output.exists():raise FileExistsError(output)
    for name in ['score_seal.json','evaluation_seal.json']:
        seal=load(name);files=seal['files'] if name=='score_seal.json' else seal
        for p,h in files.items():assert sha(run/p)==h,(name,p)
    rows=load('scores.json');thresholds=load('thresholds.json');evaluation=load('evaluation.json')
    image=load('image_evaluation.json');predictions=[];summary=[]
    for ck,t in thresholds.items():
        ds,cls=ck.split('/')
        cal=[r['scores']['LoFusion_K'] for r in rows if r['dataset']==ds and r['class_name']==cls and r['role']=='calibration']
        threshold=calibrate(cal);assert abs(threshold-t['LoFusion_K'])<1e-12
        for r in image:
            if r['dataset']==ds and r['class_name']==cls and r['arm']=='LoFusion_K':
                assert r['pred']==int(r['score']>threshold)
                predictions.append(dict(dataset=ds,class_name=cls,image=r['image'],label=r['label'],score=r['score'],threshold=threshold,pred=r['pred']))
        low=next(r for r in evaluation['summary'] if r['dataset']==ds and r['class_name']==cls and r['arm']=='LoFusion_K')
        hi=next(r for r in evaluation['summary'] if r['dataset']==ds and r['class_name']==cls and r['arm']=='CropFusion_K')
        summary.append(dict(dataset=ds,class_name=cls,**{k:low[k] for k in ['normal','anomaly','fp','fn','fpr','recall','image_auroc']},**{k:hi[k] for k in ['pixel_auroc','pixel_ap']}))
    assert len(predictions)==379
    output.mkdir(parents=True)
    result=dict(status='POSTHOC_ALIAS_REPLAY_NOT_VALIDATION',chosen_after_test=True,test_fitting=False,encoder_calls=0,gpu_calls=0,
        image_source='Existing LoFusion_K score and its unchanged20-normal q95',map_source='Existing CropFusion_K heatmap, unchanged',
        limitations='This is a proposed engineering repair selected after viewing pilot outcomes. It is neither new independent validation nor an established novel method. Requires frozen recipe evaluated on a separate cohort.',
        source_seals={p:sha(run/p) for p in ['score_seal.json','evaluation_seal.json']},summary=summary,predictions=predictions)
    (output/'replay.json').write_text(json.dumps(result,indent=2)+'\n')
    print('POSTHOC_ALIAS_REPLAY',sum(x['fp'] for x in summary),sum(x['fn'] for x in summary))


if __name__=='__main__':
    import argparse
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument('--sealed-run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();replay(a.sealed_run,a.output)
