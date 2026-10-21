"""Post-export evaluation; official GT is only read by this CPU entry point."""
import argparse
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import label
from research.course.common import DATA,RUN,PROTOCOL,MANIFEST,config_id,key,protocol,save,read,sha,progress
from research.course.metrics import threshold,image_metrics,PixelHistogram


def configurations(p):
    ids=[config_id('template'),config_id('template_noalign'),config_id('ae'),config_id('ac'),config_id('ac','native_ac518')]
    ids += [config_id('ad',track,k,seed) for track in ['common448','native_ad448'] for k in p['shots'] for seed in p['seeds']]
    return ids


def load_map(cid,s,verify=False):
    path=RUN/'predictions'/cid/s['class_name']/f'{key(s["image"])}.npz'
    meta=read(path.with_suffix('.json'));assert meta['image']==s['image'] and meta['role']==s['role']
    if verify:assert sha(path)==meta['map_sha256']
    with np.load(path) as z:a=z['map'].copy()
    return a,meta


def gt(s):
    if not s['mask']:return np.zeros((448,448),dtype=bool)
    raw=Image.open(DATA/s['mask']).convert('L')
    return np.asarray(raw.resize((448,448),Image.Resampling.NEAREST))>0


def evaluate(allow_partial=False):
    p,m=protocol();start=time.monotonic();out=ROOT/'research/outputs/course_p1p2';metrics={};predictions=[];components=[];incomplete=[]
    samples={c:[s for s in m['samples'] if s['class_name']==c and s['role']=='test'] for c in m['classes']}
    for cid in configurations(p):
        metrics[cid]={}
        for cls in m['classes']:
            test=samples[cls];cal=[s for s in m['samples'] if s['class_name']==cls and s['role']=='calibration']
            if not all((RUN/'predictions'/cid/cls/f'{key(s["image"])}.json').exists() for s in test+cal):
                incomplete.append([cid,cls]);continue
            result_path=RUN/'metrics'/cid/f'{cls}.json'
            if result_path.exists():
                r=read(result_path);assert r['protocol_sha256']==sha(PROTOCOL);metrics[cid][cls]=r['metrics'];continue
            normal=[];normal_max=[];scores=[];lo=float('inf');hi=-float('inf')
            for s in cal:
                a,meta=load_map(cid,s,True);normal.append(meta['score']);normal_max.append(float(a.max()))
            for s in test:
                a,meta=load_map(cid,s,True);lo=min(lo,float(a.min()));hi=max(hi,float(a.max()));scores.append(meta['score'])
            image=image_metrics([s['label'] for s in test],scores,normal,p['target_fpr']);mt=threshold(normal_max,p['target_fpr'])
            hist=PixelHistogram(lo,hi,65536);fine=PixelHistogram(lo,hi,131072)
            local_predictions=[];local_components=[]
            for s in test:
                a,meta=load_map(cid,s);g=gt(s);hist.add(a,g);fine.add(a,g);cc,n=label(g,np.ones((3,3)))
                pred=meta['score']>image['threshold']
                code='TP' if pred and s['label'] else 'FP' if pred else 'FN' if s['label'] else 'TN'
                local_predictions.append(dict(configuration=cid,class_name=cls,image=s['image'],label=s['label'],score=meta['score'],threshold=image['threshold'],prediction=int(pred),result=code,mask=s['mask'],gt_fraction=float(g.mean()),map_threshold=mt,thresholded_pixel_fraction=float((a>mt).mean()),timing=meta['timing'],extra=meta['extra'],prior_role=s.get('prior_role')))
                for c in range(1,n+1):
                    region=cc==c;area=int(region.sum());coverage=float((a[region]>mt).mean())
                    local_components.append(dict(configuration=cid,class_name=cls,image=s['image'],component_id=c,area=area,area_fraction=area/g.size,size_group='<=1patch' if area<=196 else '<=4patches' if area<=784 else '>4patches',detected_any=bool(coverage>0),coverage=coverage,peak=float(a[region].max()),map_threshold=mt))
            pixel=hist.result();fpixel=fine.result();names=['pixel_auroc','pixel_ap','aupro_005','aupro_030'];delta={n:abs(pixel[n]-fpixel[n]) for n in names}
            # The finer result is reported if the coarse approximation differs materially.
            chosen=fpixel if max(delta.values())>.001 else pixel
            if max(delta.values())>.001:
                # Request explicit inspection rather than silently calling an unstable approximation exact.
                chosen['approximation_status']='REVIEW_REQUIRED_BIN_SENSITIVITY'
            else:chosen['approximation_status']='BIN_DOUBLING_DELTA_LE_0.001'
            chosen['bin_doubling_abs_delta']=delta
            value={**image,**chosen,'map_threshold':mt,'threshold_calibration_track':'100 independent target normal images; separate from K references'}
            metrics[cid][cls]=value;predictions.extend(local_predictions);components.extend(local_components)
            save(result_path,dict(protocol_sha256=sha(PROTOCOL),metrics=value,predictions=local_predictions,components=local_components))
            progress('evaluate',configuration=cid,class_name=cls,image_auroc=value['image_auroc'],pixel_ap=value['pixel_ap'],aupro_030=value['aupro_030'])
        if not metrics[cid]:del metrics[cid]
    # Read cached complete rows as well; no partial result is called a full benchmark.
    predictions=[];components=[]
    for cid,by_class in metrics.items():
        for cls in by_class:
            r=read(RUN/'metrics'/cid/f'{cls}.json');predictions.extend(r['predictions']);components.extend(r['components'])
    summary={cid:{n:float(np.mean([v[n] for v in classes.values()])) for n in ['image_auroc','image_ap','pixel_auroc','pixel_ap','aupro_005','aupro_030','fpr','recall']} for cid,classes in metrics.items() if len(classes)==6}
    save(out/'metrics_by_class.json',metrics);save(out/'summary.json',summary);save(out/'predictions.json',predictions);save(out/'components.json',components)
    save(out/'evaluation_receipt.json',dict(status='PARTIAL' if incomplete else 'ALL_CONFIGURATIONS_EVALUATED',protocol_sha256=sha(PROTOCOL),manifest_sha256=sha(MANIFEST),expected_configurations=len(configurations(p)),complete_macro_configurations=len(summary),missing_class_configurations=incomplete,elapsed_seconds=time.monotonic()-start,gt_used_for='metrics and post-hoc analysis only; no hyperparameters/threshold selection',report_readiness='requires figures, failure review, isolated efficiency benchmark and final verification',binning_review_required=[(cid,c) for cid,cs in metrics.items() for c,v in cs.items() if v['approximation_status'].startswith('REVIEW')]))
    if incomplete and not allow_partial:raise RuntimeError(f'{len(incomplete)} class/configurations incomplete')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--allow-partial',action='store_true');args=ap.parse_args();evaluate(args.allow_partial)
