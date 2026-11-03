"""Analyze fixed global-descriptor complementarity after scores are sealed."""
import argparse
import collections
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score
from common import ROOT, OUT, save_json, sha256
from analyze_diagnostic import normal_threshold


def main():
    p=argparse.ArgumentParser(); p.add_argument('run',type=Path); p.add_argument('--baseline-scores',type=Path,required=True); args=p.parse_args()
    run=args.run.resolve(); protocol_path=ROOT/'research/outputs/global_descriptor_screen_v1/protocol.json'; protocol=json.loads(protocol_path.read_text())
    if sha256(__file__)!=protocol['analyzer_sha256'] or sha256(args.baseline_scores)!=protocol['previous_baseline_scores_sha256']: raise SystemExit('ANALYZER_OR_BASELINE_HASH_MISMATCH')
    c=json.loads((run/'completion.json').read_text()); seal=json.loads((run/'scoring_seal.json').read_text()); cfg=json.loads((run/'run_config.json').read_text())
    if (c['forward_images']!=604 or c['score_rows']!=2016 or seal['scores_sha256']!=sha256(run/'scores.json')
        or not seal['development_gt_mask_files_hashed_during_preflight'] or seal['development_gt_masks_decoded_or_used_in_scoring']
        or cfg['protocol_sha256']!=sha256(protocol_path)): raise SystemExit('INCOMPLETE_OR_UNSEALED_RUN')
    rows=json.loads((run/'scores.json').read_text()); old=json.loads(args.baseline_scores.read_text())
    def key(r): return r['image'],r['class_name'],r['role'],r['seed'],r['k']
    old_scores={key(r):r['score'] for r in old if r['arm']=='A0_rotation' and r['k']==4}
    new_scores={key(r):r['score'] for r in rows if r['arm']=='patch_top1'}
    if len(old_scores)!=672 or len(new_scores)!=672 or old_scores.keys()!=new_scores.keys(): raise ValueError('BASELINE_IDENTITY_MISMATCH')
    err=max(abs(old_scores[k]-v) for k,v in new_scores.items())
    if err>protocol['baseline_score_abs_tolerance']: raise ValueError('BASELINE_SCORE_PARITY_FAIL')
    selection=json.loads((OUT/'selection_manifest.json').read_text()); labels={r['image']:int(r['label']=='anomaly') for r in selection['samples']}
    grouped=collections.defaultdict(dict)
    for row in rows:
        g=(row['class_name'],row['seed'],row['arm']); image=row['image']
        if image in grouped[g]: raise ValueError('DUPLICATE_IMAGE')
        grouped[g][image]=row
    metrics=[]; decisions={}
    for (cls,seed,arm),mapping in sorted(grouped.items()):
        cal=[r['score'] for r in mapping.values() if r['role']=='calibration']; dev=[r for r in mapping.values() if r['role']=='development_query']
        if len(cal)!=32 or len(dev)!=24: raise ValueError('GROUP_SIZE_MISMATCH')
        tau=normal_threshold(cal); y=np.asarray([labels[r['image']] for r in dev]); s=np.asarray([r['score'] for r in dev]); pred=s>tau
        decisions[(cls,seed,arm)]={r['image']:bool(v) for r,v in zip(dev,pred)}
        metrics.append({'class':cls,'seed':seed,'arm':arm,'auroc':float(roc_auc_score(y,s)),'ap':float(average_precision_score(y,s)),
                        'fpr':float(pred[y==0].mean()),'fnr':float((~pred[y==1]).mean()),'threshold':float(tau)})
    comparisons=[]
    classes=cfg['config']['classes']; seeds=cfg['config']['reference_seeds']
    for cls in classes:
        for seed in seeds:
            base=decisions[(cls,seed,'patch_top1')]
            for arm in ('cls_1nn','meanpatch_1nn'):
                global_dec=decisions[(cls,seed,arm)]
                if base.keys()!=global_dec.keys(): raise ValueError('PAIRED_IMAGE_MISMATCH')
                rescued=[i for i in base if labels[i] and not base[i] and global_dec[i]]
                added_fp=[i for i in base if not labels[i] and not base[i] and global_dec[i]]
                comparisons.append({'class':cls,'seed':seed,'arm':arm,'rescued_fn':len(rescued),'new_fp':len(added_fp),
                                    'rescued_images':rescued,'new_fp_images':added_fp})
    per_class={}
    for cls in classes:
        per_class[cls]={}
        for arm in ('cls_1nn','meanpatch_1nn'):
            c=[x for x in comparisons if x['class']==cls and x['arm']==arm]
            per_class[cls][arm]={'mean_rescued_fn':float(np.mean([x['rescued_fn'] for x in c])),
                                 'mean_new_fp':float(np.mean([x['new_fp'] for x in c]))}
    cls_rescue=sum(v['cls_1nn']['mean_rescued_fn'] for v in per_class.values())
    mean_rescue=sum(v['meanpatch_1nn']['mean_rescued_fn'] for v in per_class.values())
    cls_fp=sum(v['cls_1nn']['mean_new_fp'] for v in per_class.values())
    mean_fp=sum(v['meanpatch_1nn']['mean_new_fp'] for v in per_class.values())
    qualifies=(cls_rescue>=3 and cls_fp<=2 and all(v['cls_1nn']['mean_new_fp']<=1 for v in per_class.values())
               and sum(v['cls_1nn']['mean_rescued_fn']>0 for v in per_class.values())>=2
               and cls_rescue-mean_rescue>=1 and cls_fp<=mean_fp)
    out=run/'analysis'
    if out.exists(): raise ValueError('ANALYSIS_ALREADY_EXISTS')
    save_json(out/'metrics.json',metrics); save_json(out/'comparisons.json',comparisons)
    summary={'status':'SCREEN_QUALIFIED_FOR_FURTHER_STUDY' if qualifies else 'SCREEN_CRITERIA_NOT_MET',
             'baseline_score_parity_rows':len(new_scores),'baseline_score_max_abs':err,'per_class':per_class,
             'cls_mean_rescued_fn_per_48':cls_rescue,'cls_mean_new_fp_per_48':cls_fp,
             'meanpatch_mean_rescued_fn_per_48':mean_rescue,'meanpatch_mean_new_fp_per_48':mean_fp,
             'scope':'Development only, same 48 anomaly and 48 normal query images repeated across 3 reference seeds. OR is diagnostic and combines two separately calibrated thresholds, so it has no established joint FPR guarantee. CLS/mean descriptors are image-level, no localization evidence.'}
    save_json(out/'summary.json',summary); print(json.dumps(summary,indent=2))


if __name__=='__main__': main()
