"""Independent arithmetic audit of global-descriptor scores and OR comparisons."""
import argparse
import collections
import json
from pathlib import Path
import numpy as np
from common import OUT, save_json, sha256
from audit_depth_screen import ap_binary, auc_binary


def main():
    p=argparse.ArgumentParser(); p.add_argument('run',type=Path); p.add_argument('--baseline-scores',type=Path,required=True); args=p.parse_args()
    run=args.run.resolve(); rows=json.loads((run/'scores.json').read_text()); metrics=json.loads((run/'analysis/metrics.json').read_text())
    comparisons=json.loads((run/'analysis/comparisons.json').read_text()); summary=json.loads((run/'analysis/summary.json').read_text())
    selection=json.loads((OUT/'selection_manifest.json').read_text()); labels={r['image']:r['label']=='anomaly' for r in selection['samples']}
    if len(rows)!=2016 or len(metrics)!=36 or len(comparisons)!=24: raise ValueError('INPUT_COUNT_MISMATCH')
    old=json.loads(args.baseline_scores.read_text())
    def key(r): return r['class_name'],r['image'],r['role'],r['seed'],r['k']
    a={key(r):r['score'] for r in rows if r['arm']=='patch_top1'}
    b={key(r):r['score'] for r in old if r['arm']=='A0_rotation' and r['k']==4}
    if len(a)!=672 or a.keys()!=b.keys() or max(abs(a[k]-b[k]) for k in a)>2e-5: raise ValueError('BASELINE_PARITY_FAIL')
    decisions={}; errors=[]
    for m in metrics:
        group=[r for r in rows if r['class_name']==m['class'] and r['seed']==m['seed'] and r['arm']==m['arm']]
        dev=[r for r in group if r['role']=='development_query']; cal=sorted(r['score'] for r in group if r['role']=='calibration')
        if len(dev)!=24 or len(cal)!=32: raise ValueError('GROUP_SIZE_MISMATCH')
        y=np.array([labels[r['image']] for r in dev],dtype=bool); values=np.array([r['score'] for r in dev]); pred=values>cal[-1]
        decisions[(m['class'],m['seed'],m['arm'])]={r['image']:bool(v) for r,v in zip(dev,pred)}
        errors.extend([abs(auc_binary(y,values)-m['auroc']),abs(ap_binary(y,values)-m['ap']),abs(float(pred[~y].mean())-m['fpr']),
                       abs(float((~pred[y]).mean())-m['fnr']),abs(cal[-1]-m['threshold'])])
    for c in comparisons:
        base=decisions[(c['class'],c['seed'],'patch_top1')]; glob=decisions[(c['class'],c['seed'],c['arm'])]
        rescued={i for i in base if labels[i] and not base[i] and glob[i]}; added={i for i in base if not labels[i] and not base[i] and glob[i]}
        if rescued!=set(c['rescued_images']) or added!=set(c['new_fp_images']) or len(rescued)!=c['rescued_fn'] or len(added)!=c['new_fp']:
            raise ValueError('OR_COMPARISON_MISMATCH')
    for cls,arms in summary['per_class'].items():
        for arm,values in arms.items():
            group=[c for c in comparisons if c['class']==cls and c['arm']==arm]
            errors.extend([abs(sum(c['rescued_fn'] for c in group)/3-values['mean_rescued_fn']),
                           abs(sum(c['new_fp'] for c in group)/3-values['mean_new_fp'])])
    totals={arm:{field:sum(v[arm]['mean_'+field] for v in summary['per_class'].values())
                 for field in ('rescued_fn','new_fp')} for arm in ('cls_1nn','meanpatch_1nn')}
    for arm,prefix in (('cls_1nn','cls'),('meanpatch_1nn','meanpatch')):
        for field in ('rescued_fn','new_fp'):
            errors.append(abs(totals[arm][field]-summary[prefix+'_mean_'+field+'_per_48']))
    cls=totals['cls_1nn']; mean=totals['meanpatch_1nn']
    qualifies=(cls['rescued_fn']>=3 and cls['new_fp']<=2
               and all(v['cls_1nn']['mean_new_fp']<=1 for v in summary['per_class'].values())
               and sum(v['cls_1nn']['mean_rescued_fn']>0 for v in summary['per_class'].values())>=2
               and cls['rescued_fn']-mean['rescued_fn']>=1 and cls['new_fp']<=mean['new_fp'])
    if summary['status']!=('SCREEN_QUALIFIED_FOR_FURTHER_STUDY' if qualifies else 'SCREEN_CRITERIA_NOT_MET'):
        raise ValueError('SCREEN_GATE_MISMATCH')
    if max(errors)>1e-12: raise ValueError('ARITHMETIC_MISMATCH')
    result={'status':'PASS','score_rows':len(rows),'metric_groups':len(metrics),'or_comparisons':len(comparisons),
            'baseline_score_pairs':len(a),'baseline_max_abs':max(abs(a[k]-b[k]) for k in a),'max_metric_abs_error':max(errors),
            'auditor_sha256':sha256(__file__),'arithmetic_functions_sha256':sha256(Path(__file__).with_name('audit_depth_screen.py')),
            'scope':'Independent arithmetic over saved development scores and labels. No re-encoding, independence/exchangeability, localization, or joint-FPR guarantee.'}
    save_json(run/'analysis/independent_audit.json',result); print(json.dumps(result,indent=2))


if __name__=='__main__': main()
