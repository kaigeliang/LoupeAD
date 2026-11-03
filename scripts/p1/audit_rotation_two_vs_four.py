"""Post-hoc paired comparison of sealed two-view and four-view dev decisions."""
import collections, hashlib, json
from pathlib import Path
import numpy as np
from common import ROOT, save_json, sha256

base = ROOT / 'research/outputs/mvtec_rotation_expanded_v1'
run = base / 'attempt01/source/runs/expanded01'
paths = [base/'selection.json', run/'scores.json', run/'analysis/metrics.json', run/'scoring_seal.json', run/'analysis/components.json']
seal = json.loads(paths[3].read_text())
if sha256(paths[1]) != seal['scores_sha256']:
    raise ValueError('SCORE_SEAL_MISMATCH')
selection = json.loads(paths[0].read_text())
rows = json.loads(paths[1].read_text())
metrics = json.loads(paths[2].read_text())
labels = {x['image']: int(x['label']) for x in selection['samples']}
thresholds = {(m['class'], m['seed'], m['arm']): m['threshold'] for m in metrics}
score = {(r['class_name'], r['seed'], r['image'], r['arm']): r['score'] for r in rows if r['role']=='development_query' and r['arm'] in ('two_mean', 'score_mean')}
if len(score) != 1629*3*2:
    raise ValueError('MISSING_OR_DUPLICATE_SCORES')
by_class, all_counts, strata = {}, collections.Counter(), {0: [], 1: []}
seed_macro = {17: {0: [], 1: []}, 29: {0: [], 1: []}, 43: {0: [], 1: []}}
for cls, spec in selection['classes'].items():
    local = {}
    for y in (0, 1):
        images = [image for image in spec['queries'] if labels[image] == y]
        counts = collections.Counter()
        values = []
        per_seed = {s: [] for s in seed_macro}
        patterns = collections.Counter()
        for image in images:
            changes=[]
            for seed in seed_macro:
                a = score[(cls,seed,image,'two_mean')] > thresholds[(cls,seed,'two_mean')]
                b = score[(cls,seed,image,'score_mean')] > thresholds[(cls,seed,'score_mean')]
                counts[f'{int(a)}{int(b)}'] += 1
                changes.append(int(b)-int(a)); per_seed[seed].append(int(b)-int(a))
            values.append(float(np.mean(changes)))
            patterns[','.join(str(i) for i in changes)] += 1
        for s in seed_macro:
            seed_macro[s][y].append(float(np.mean(per_seed[s])))
        strata[y].append(np.asarray(values))
        all_counts.update({f'{y}:{k}':v for k,v in counts.items()})
        local[str(y)] = {'n_images':len(images), 'two_four_decision_counts_over_3_seeds':dict(sorted(counts.items())), 'delta':float(np.mean(values)), 'per_image_seed_delta_patterns':dict(sorted(patterns.items()))}
    by_class[cls]=local
rng=np.random.default_rng(20261028); draws=10000; results={}
for y,name in ((0,'macro_fpr_delta'),(1,'macro_recall_delta')):
    samples=np.zeros(draws)
    for v in strata[y]:
        samples += v[rng.integers(0,len(v),size=(draws,len(v)))].mean(axis=1)/len(strata[y])
    results[name]={'point':float(np.mean([v.mean() for v in strata[y]])), 'percentile_95':[float(x) for x in np.quantile(samples,[.025,.975])], 'seed_macro_deltas':{str(s):float(np.mean(seed_macro[s][y])) for s in seed_macro}}
components=json.loads(paths[4].read_text()); joint={}
for cls in selection['classes']:
    group=[x for x in components if x['class']==cls]
    denominator=sum(x['small_components'] for x in group)
    if denominator:
        joint[cls]=sum(x['small_components_pixel_hit']*(int(x['alerts']['score_mean'])-int(x['alerts']['two_mean'])) for x in group)/denominator
out={'status':'COMPLETE_POSTHOC','inputs_sha256':{str(x.relative_to(ROOT)):sha256(x) for x in paths},'script_sha256':sha256(__file__), 'bootstrap':{'draws':draws,'seed':20261028,'stratification':'class and label; images resampled with all three seeds together; fixed normal calibration thresholds'},'four_minus_two':results,'small_joint_delta':{'macro':float(np.mean(list(joint.values()))),'classes':len(joint),'per_class':joint},'pooled_decisions_across_3_seeds':dict(sorted(all_counts.items())), 'per_class':by_class,'scope':'Historically exposed development data, prior two and four arms both preregistered but this direct comparison and interval are post-hoc. Repeated seeds are not independent images. Includes no encoder work and does not establish causal mechanism, latency, statistical confirmation, or a new passing gate.'}
save_json(ROOT/'research/outputs/mvtec_rotation_paired_audit_v1/result.json',out)
print(json.dumps({'four_minus_two':results,'pooled_decisions':dict(sorted(all_counts.items()))},indent=2))
