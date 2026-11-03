"""Post-hoc cross-screen error dependence; no new model or candidate selection."""
import argparse,json
from collections import Counter
from pathlib import Path
import numpy as np
from common import ROOT, OUT, save_json, sha256

PLAN=ROOT/'research/outputs/crossscreen_error_audit_v1/plan.json'


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    out=args.output.resolve()
    if out.exists(): raise ValueError('OUTPUT_ALREADY_EXISTS')
    plan=json.loads(PLAN.read_text())
    if sha256(__file__)!=plan['script_sha256']: raise ValueError('SCRIPT_HASH_MISMATCH')
    for name,digest in plan['input_sha256'].items():
        if sha256(ROOT/name)!=digest: raise ValueError('INPUT_HASH_MISMATCH:'+name)
    selection=json.loads((OUT/'selection_manifest.json').read_text())
    labels={r['image']:(r['label']=='anomaly') for r in selection['samples'] if r['role']=='development_query'}
    classes=plan['classes'];seeds=plan['reference_seeds']; baseline=None;decisions={};thresholds={};baseline_differences={}
    for spec in plan['screens']:
        data=json.loads((ROOT/spec['scores']).read_text())
        def collect(arm):
            d={}
            for r in data:
                if r['arm']!=arm or r['k']!=4:continue
                key=(r['class_name'],r['seed'],r['role'],r['image'])
                if key in d: raise ValueError('DUPLICATE_ROW')
                d[key]=r['score']
            if len(d)!=672: raise ValueError('BASELINE_OR_ARM_ROW_COUNT')
            return d
        control=collect(spec['baseline_arm']); selected=collect(spec['candidate_arm'])
        if control.keys()!=selected.keys(): raise ValueError('PAIR_MISMATCH')
        if baseline is None: baseline=control
        if baseline.keys()!=control.keys(): raise ValueError('BASELINE_IDENTITY_MISMATCH')
        baseline_differences[spec['id']]=max(abs(baseline[k]-control[k]) for k in baseline)
        if baseline_differences[spec['id']]>1e-12: raise ValueError('BASELINE_PARITY_FAIL')
        pred={}
        for cls in classes:
            for seed in seeds:
                for name,values in [('base',baseline),('candidate',selected)]:
                    cal=sorted(value for (c,s,role,_),value in values.items() if c==cls and s==seed and role=='calibration')
                    if len(cal)!=32: raise ValueError('CALIBRATION_COUNT_MISMATCH')
                    tau=cal[-1];thresholds[(spec['id'],cls,seed,name)]=tau
                for (c,s,role,image),score in selected.items():
                    if c!=cls or s!=seed or role!='development_query':continue
                    key=(cls,seed,image);base=baseline[(c,s,role,image)]>thresholds[(spec['id'],cls,seed,'base')]
                    chosen=score>thresholds[(spec['id'],cls,seed,'candidate')]
                    pred[key]=bool(chosen or base) if spec.get('combine_with_base_or') else bool(chosen)
        if len(pred)!=288: raise ValueError('DEVELOPMENT_SCORE_COUNT_MISMATCH')
        decisions[spec['id']]=pred
    reference={}
    for (cls,seed,role,image),score in baseline.items():
        if role=='development_query':
            ref_tau=max(value for (c,s,r,_),value in baseline.items() if c==cls and s==seed and r=='calibration')
            reference[(cls,seed,image)]=bool(score>ref_tau)
    if len(reference)!=288 or len(labels)!=96: raise ValueError('BASELINE_DEVELOPMENT_COUNT')
    for cls in classes:
        for y in (False,True):
            if len({image for c,seed,image in reference if c==cls and labels[image]==y})!=12: raise ValueError('STRATUM_COUNT')
    ids=[s['id'] for s in plan['screens']]; decisions['union_of_all_fixed_screens']={k:any(decisions[i][k] for i in ids) for k in reference}
    per_image=[];summaries={}
    for key in sorted(reference):
        cls,seed,image=key
        per_image.append({'class':cls,'seed':seed,'image':image,'label':'anomaly' if labels[image] else 'normal',
                          'baseline':reference[key],'predictions':{name:decisions[name][key] for name in decisions}})
    for name,pred in decisions.items():
        counts=Counter()
        for key,base in reference.items():
            y=labels[key[2]];a=pred[key]
            if y and not base and a:counts['rescued_fn']+=1
            if y and base and not a:counts['lost_tp']+=1
            if not y and not base and a:counts['new_fp']+=1
            if not y and base and not a:counts['removed_fp']+=1
            if y and not a:counts['fn']+=1
            if not y and a:counts['fp']+=1
        summaries[name]={k:counts[k]/3 for k in ('rescued_fn','lost_tp','new_fp','removed_fp','fn','fp')}
    images={c:{y:sorted({image for cc,seed,image in reference if cc==c and labels[image]==y}) for y in (False,True)} for c in classes}
    rng=np.random.default_rng(plan['bootstrap_seed']);n=plan['bootstrap_replicates']; intervals={}
    # Resample images once per stratum and replicate; all three seed decisions for that image stay together.
    for name,pred in decisions.items():
        diff={}
        for c in classes:
            for y in (False,True):
                diff[(c,y)]=np.asarray([sum(int(pred[(c,seed,img)])-int(reference[(c,seed,img)]) for seed in seeds)/3 for img in images[c][y]],dtype=np.float64)
        vals=[]
        # Shared RNG draws across methods are not used as a hypothesis test; they are marginal descriptive intervals.
        for _ in range(n):
            normal=sum(diff[(c,False)][rng.integers(0,12,size=12)].sum() for c in classes)
            anomal=sum(diff[(c,True)][rng.integers(0,12,size=12)].sum() for c in classes)
            vals.append((normal,anomal))
        arr=np.asarray(vals)
        intervals[name]={'delta_fp_per_48_95_percentile':np.quantile(arr[:,0],[.025,.975]).tolist(),
                         'delta_tp_per_48_95_percentile':np.quantile(arr[:,1],[.025,.975]).tolist()}
    persistent=[]
    for c in classes:
        for image in images[c][True]:
            if all(not reference[(c,seed,image)] for seed in seeds):
                persistent.append({'class':c,'image':image,'rescued_by_any_seed_any_fixed_screen':any(decisions[name][(c,seed,image)] for name in ids for seed in seeds),
                                   'rescued_all_seeds_by_union':all(decisions['union_of_all_fixed_screens'][(c,seed,image)] for seed in seeds)})
    out.mkdir(parents=True);save_json(out/'decisions.json',per_image)
    summary={'status':'POSTHOC_DEPENDENCE_AUDIT','classes':classes,'seeds':seeds,'independent_image_count':96,'candidate_screens':ids,
             'baseline_score_max_abs_per_screen':baseline_differences,'summary_per_48_by_arm':summaries,'conditional_bootstrap_intervals':intervals,
             'persistent_baseline_miss_count':len(persistent),'persistent_baseline_misses':persistent,
             'union_scope':'Exploratory union of all already-evaluated fixed candidate alerts; separately calibrated thresholds imply no joint-FPR guarantee, and selecting this union after seeing results is not an unbiased candidate test.',
             'scope':'Post-hoc development audit, not independent confirmation, hypothesis-test p-values, full localization, or a change to any frozen stop decision. Bootstrap resamples images within class/label and retains all reference-seed decisions; conditions on thresholds and selected screens, not selection uncertainty.'}
    save_json(out/'summary.json',summary)
    save_json(out/'receipt.json',{'status':'PASS','input_plan_sha256':sha256(PLAN),'script_sha256':sha256(__file__),
              'decision_rows':len(per_image),'decisions_sha256':sha256(out/'decisions.json'),'summary_sha256':sha256(out/'summary.json'),
              'new_encoder_forwards':0,'mask_pixels_opened':0,'confirmation_images_opened':0})
    print(json.dumps({'status':'PASS','baseline_max_abs':max(baseline_differences.values()),'baseline_persistent_misses':len(persistent),
                      'union':summaries['union_of_all_fixed_screens'],'persistent_rescued_any':sum(x['rescued_by_any_seed_any_fixed_screen'] for x in persistent),
                      'persistent_rescued_all_seeds':sum(x['rescued_all_seeds_by_union'] for x in persistent)},indent=2))

if __name__=='__main__':main()
