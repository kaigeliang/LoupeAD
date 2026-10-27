"""Post-hoc localization audit of frozen K4 development anomaly grids."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--operating-audit',type=Path,required=True)
    args=p.parse_args()
    run=args.run.resolve()
    operating=json.loads(args.operating_audit.read_text())
    persistent={i for v in operating['classes'].values() for i in v['persistent_miss_images']}
    metrics=json.loads((run/'analysis/patch_metrics.json').read_text())
    if len(persistent)!=15 or len(metrics)!=144:
        raise ValueError('FROZEN_GROUP_COUNT_MISMATCH')
    images=collections.defaultdict(list)
    digest=hashlib.sha256()
    max_ap_error=0.0
    def load(path):
        digest.update(str(path.relative_to(run)).encode()+b'\0'+sha(path).encode()+b'\n')
        return np.load(path)
    for row in metrics:
        if row['status']!='OK' or row['k']!=4: raise ValueError('INVALID_GRID_GROUP')
        image=row['image']; token=hashlib.sha256(image.encode()).hexdigest()[:16]
        gt=load(run/f'gt_{token}.npz')['occupancy'].ravel()>0
        scores=load(run/row['class']/f"seed{row['seed']}"/'k4'/f'{token}.npz')['global_1nn'].ravel()
        if len(gt)!=len(scores) or not gt.any() or gt.all(): raise ValueError('GT_GRID_INVALID')
        ap=float(average_precision_score(gt,scores))
        max_ap_error=max(max_ap_error,abs(ap-row['global_1nn_ap']))
        n_top=max(1,int(len(gt)*.01))
        cutoff=np.partition(scores,len(scores)-n_top)[-n_top]
        above=scores>cutoff; equal=scores==cutoff
        slots=n_top-int(above.sum()); gt_above=int((gt&above).sum()); gt_equal=int((gt&equal).sum())
        negatives_equal=int((~gt&equal).sum())
        min_hits=gt_above+max(0,slots-negatives_equal)
        max_hits=gt_above+min(slots,gt_equal)
        images[image].append({'seed':row['seed'],'class':row['class'],'cells':len(gt),
                              'positive_cells':int(gt.sum()),'ap':ap,'prevalence':float(gt.mean()),
                              'top1_definitely_hits':min_hits>0,'top1_possibly_hits':max_hits>0})
    if len(images)!=48 or any(len(v)!=3 for v in images.values()) or max_ap_error>1e-12:
        raise ValueError('AP_OR_IMAGE_COUNT_MISMATCH')
    per_image=[]
    for image,rows in sorted(images.items()):
        if len({(r['cells'],r['positive_cells']) for r in rows})!=1: raise ValueError('GT_CHANGED_ACROSS_SEEDS')
        mean_ap=sum(r['ap'] for r in rows)/3
        prev=rows[0]['prevalence']
        per_image.append({'image':image,'class':rows[0]['class'],'persistent_fn':image in persistent,
                          'positive_cells':rows[0]['positive_cells'],'cells':rows[0]['cells'],
                          'prevalence':prev,'mean_patch_ap':mean_ap,'mean_ap_minus_prevalence':mean_ap-prev,
                          'top1_definitely_hits_all_seeds':all(r['top1_definitely_hits'] for r in rows),
                          'top1_possibly_hits_any_seed':any(r['top1_possibly_hits'] for r in rows)})
    summary={}
    for group in (True,False):
        subset=[x for x in per_image if x['persistent_fn']==group]
        summary['persistent_fn' if group else 'other_anomaly']={'images':len(subset),
            'mean_patch_ap':sum(x['mean_patch_ap'] for x in subset)/len(subset),
            'mean_positive_prevalence':sum(x['prevalence'] for x in subset)/len(subset),
            'top1_definitely_hits_all_seeds':sum(x['top1_definitely_hits_all_seeds'] for x in subset),
            'top1_no_possible_hit_any_seed':sum(not x['top1_possibly_hits_any_seed'] for x in subset)}
    print(json.dumps({'status':'POSTHOC_SAVED_GRID_AUDIT_PASS','summary':summary,'per_image':per_image,
          'max_saved_ap_abs_error':max_ap_error,'paired_groups':len(metrics),'read_file_digest_sha256':digest.hexdigest(),
          'operating_audit_sha256':sha(args.operating_audit),'auditor_sha256':sha(Path(__file__)),
          'scope':'Exploratory development-only, after observing FN labels. Any-positive occupancy grid and masked native distances; top1% tie bounds, not pixel AP/AUPRO or a causal diagnosis. Reuses same 48 anomaly images across seeds; GT and masks are not independently reconstructed.'},indent=2))


if __name__=='__main__': main()
