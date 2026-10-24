#!/usr/bin/env python3
"""Read-only saved-normal rank/threshold-identity diagnostics; no GPU/arrays.

The threshold cohort describes ranking and which extreme normal is selected.
Its 1/50 rejection count is structural, never a measured generalization FPR.
Raw top-only and max-only use the same fixed threshold50 and strict rank49;
the existing max-of-two-fit-z score is reconstructed from the original fit50.
No normal role, readout, alpha, hyperparameter or method is selected here.
"""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics

PLAN_SHA = '896f44bf8c890a462a4c21440b813b28a20e1d608ba0572b63ce7e4d891e30f5'
READOUTS = ('top', 'max', 'score')
BUDGETS = (32768, 65536, 131072)
SEEDS = (17, 29, 43)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    with Path(path).open() as f:
        return json.load(f, parse_constant=lambda x: (_ for _ in ()).throw(ValueError('nonfinite JSON ' + x)))


def quantile(values, p):
    ordered = sorted(values)
    rank = (len(ordered) - 1) * p
    i, j = math.floor(rank), math.ceil(rank)
    return ordered[i] + (ordered[j] - ordered[i]) * (rank - i)


def ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    out = [0.] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        for k in order[i:j]:
            out[k] = (i + j - 1) / 2
        i = j
    return out


def paired_stats(ids, a, b):
    n = len(ids)
    require(n == 50 and len(a) == len(b) == n, 'expected threshold50')
    ra, rb = ranks(a), ranks(b)
    ma, mb = statistics.mean(ra), statistics.mean(rb)
    numerator = math.fsum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    denom = math.sqrt(math.fsum((x - ma)**2 for x in ra) * math.fsum((y - mb)**2 for y in rb))
    require(denom > 0, 'constant readout has undefined Spearman')
    discordant = tie_mismatch = 0
    strongest = None
    for i, j in itertools.combinations(range(n), 2):
        da, db = a[i] - a[j], b[i] - b[j]
        discordant += da * db < 0
        tie_mismatch += (da == 0) != (db == 0)
        if da * db < 0 and (strongest is None or min(abs(da), abs(db)) > strongest['min_abs_gap']):
            strongest = {'image_a': ids[i], 'image_b': ids[j], 'left_values': [a[i], a[j]],
                         'right_values': [b[i], b[j]], 'min_abs_gap': min(abs(da), abs(db))}
    ta, tb = sorted(a)[48], sorted(b)[48]
    aa, ab = [x > ta for x in a], [x > tb for x in b]
    only_a = [i for i, x, y in zip(ids, aa, ab) if x and not y]
    only_b = [i for i, x, y in zip(ids, aa, ab) if y and not x]
    return {'n_images': n, 'spearman': numerator / denom,
        'discordant_pairs': discordant, 'pair_denominator': n * (n - 1) // 2,
        'discordant_fraction': discordant / (n * (n - 1) // 2), 'tie_mismatch_pairs': tie_mismatch,
        'mean_absolute_rank_displacement': statistics.mean(abs(x-y) for x,y in zip(ra,rb)),
        'left_threshold_rank49': ta, 'right_threshold_rank49': tb,
        'left_rejections': sum(aa), 'right_rejections': sum(ab),
        'alarm_symmetric_difference': len(only_a) + len(only_b),
        'left_only_alarm_ids': only_a, 'right_only_alarm_ids': only_b,
        'strongest_discordant_pair_descriptive': strongest}


def arm(q, b, n):
    return f'Q{q}_B{b}_N{n}'


def comparison_specs():
    out = []
    for n in BUDGETS:
        for name, qa, ba, qb, bb in (
            ('query_given_BH', 'H', 'H', 'L', 'H'),
            ('query_given_BL', 'H', 'L', 'L', 'L'),
            ('bank_given_QH', 'H', 'H', 'H', 'L'),
            ('bank_given_QL', 'L', 'H', 'L', 'L'),
            ('diagonal_HH_LL', 'H', 'H', 'L', 'L')):
            out.append({'comparison': name, 'N': n, 'left_arm': arm(qa, ba, n), 'right_arm': arm(qb, bb, n)})
    for q in 'HL':
        for b in 'HL':
            out.append({'comparison': 'capacity_' + q + b, 'N': '131072_vs32768',
                        'left_arm': arm(q, b, 131072), 'right_arm': arm(q, b, 32768)})
    return out


def summarize(rows, fields):
    grouped = {}
    for row in rows:
        grouped.setdefault(tuple(row[f] for f in fields), []).append(row)
    summaries = []
    for key, values in grouped.items():
        out = dict(zip(fields, key))
        out.update(groups=len(values), image_occurrences=sum(v['n_images'] for v in values),
                   all_groups_have_rank_inversion=all(v['discordant_pairs'] > 0 for v in values),
                   discordant_pairs_total=sum(v['discordant_pairs'] for v in values),
                   pair_denominator_total=sum(v['pair_denominator'] for v in values),
                   alarm_identity_changed_groups=sum(v['alarm_symmetric_difference'] > 0 for v in values),
                   alarm_symmetric_difference_total=sum(v['alarm_symmetric_difference'] for v in values))
        for f in ('spearman', 'discordant_fraction', 'mean_absolute_rank_displacement'):
            a = [v[f] for v in values]
            out[f] = {'mean': statistics.mean(a), 'median': statistics.median(a), 'min': min(a), 'max': max(a)}
        summaries.append(out)
    return summaries


def analyze(run_dir, plan_path):
    require(sha(plan_path) == PLAN_SHA, 'plan changed')
    plan = load(plan_path)
    receipt = load(run_dir / 'receipt.json')
    require(receipt['status'] == 'NORMAL_MATRIX_COMPLETE' and receipt['normal_only'] is True, 'run incomplete/scope')
    require(receipt['test_images_read'] == receipt['gt_masks_read'] == 0, 'run scope violation')
    require(receipt['generalization_metrics_computed'] is False, 'unexpected evaluation scope')
    expected_artifacts = {'scalar_rows.jsonl', 'calibration.json', 'normal_scores.json', 'paired_normal_effects.jsonl', 'normal_contrast_summary.json'}
    require(set(receipt['artifacts']) == expected_artifacts, 'artifact manifest changed')
    for name, digest in receipt['artifacts'].items():
        path = (run_dir / name).resolve()
        require(path.is_relative_to(run_dir.resolve()) and sha(path) == digest, 'artifact hash/path mismatch: ' + name)
    records = load(run_dir / 'normal_scores.json')
    require(len(records) == 21600, 'scalar count')
    groups = {}
    for row in records:
        image = row['image_id']
        require(row['condition'] == 'clean' and row['role'] in ('normal_fit', 'normal_threshold'), 'only clean normals allowed')
        require(image in plan['expected_images'] and row['role'] == plan['expected_images'][image]['role'], 'identity/role mismatch')
        require(all(type(row[f]) in (int,float) and math.isfinite(row[f]) for f in READOUTS), 'invalid scalar')
        key = (row['class_name'], row['reference_seed'], row['arm_id'])
        require(image not in groups.setdefault(key, {}), 'duplicate row')
        groups[key][image] = row
    require(len(groups) == 216, 'group count')
    raw_records = {}
    with (run_dir / 'scalar_rows.jsonl').open() as f:
        for line in f:
            row = json.loads(line)
            key = (row['class_name'], row['reference_seed'], row['arm_id'], row['image_id'])
            require(key not in raw_records, 'duplicate raw row')
            raw_records[key] = row
    require(len(raw_records) == 21600, 'raw count')
    affine_null = {'scalar_readouts_checked':0, 'alarm_comparisons':0, 'alarm_changes':0, 'rank_changes':0}
    calibrations = {(r['class_name'],r['reference_seed'],r['arm_id']):r for r in load(run_dir / 'calibration.json')}
    for key, values in groups.items():
        cls, seed, a = key
        fi, ti = plan['groups'][cls]['normal_fit'], plan['groups'][cls]['normal_threshold']
        require(seed in SEEDS and set(values) == set(fi + ti), 'normal cohort mismatch')
        fits = {}
        for field in ('top', 'max'):
            fit_values = [values[i][field] for i in fi]
            med = quantile(fit_values,.5)
            iqr = quantile(fit_values,.75) - quantile(fit_values,.25)
            require(iqr > 1e-6 * max(1.,max(map(abs,fit_values))), 'degenerate IQR')
            fits[field] = med,iqr
            for name, value in [('median',med),('iqr',iqr)]:
                require(math.isclose(calibrations[key][field][name],value,abs_tol=1e-10,rel_tol=1e-10),'fit mismatch')
            raw = [values[i][field] for i in ti]
            z = [(x-med)/iqr for x in raw]
            tr,tz = sorted(raw)[48],sorted(z)[48]
            affine_null['scalar_readouts_checked'] += 1
            affine_null['alarm_comparisons'] += len(raw)
            affine_null['alarm_changes'] += sum((x>tr)!=(y>tz) for x,y in zip(raw,z))
            affine_null['rank_changes'] += sum(x!=y for x,y in zip(ranks(raw),ranks(z)))
        for image,row in values.items():
            require(all(row[k]==v for k,v in raw_records[(*key,image)].items()),'raw/final row drift')
            score = max((row[f]-fits[f][0])/fits[f][1] for f in ('top','max'))
            require(math.isclose(row['score'],score,abs_tol=1e-10,rel_tol=1e-10),'fused score mismatch')
        t = sorted(values[i]['score'] for i in ti)[48]
        require(math.isclose(t,calibrations[key]['threshold'],abs_tol=1e-10,rel_tol=1e-10),'threshold mismatch')
        require(all(values[i]['alarm']==(values[i]['score']>t) for i in fi+ti),'alarm mismatch')
    require(affine_null['alarm_changes']==affine_null['rank_changes']==0,'positive-affine null failed')
    comparisons = []
    for spec in comparison_specs():
        for field in READOUTS:
            for cls, group in plan['groups'].items():
                ids = list(group['normal_threshold'])
                for seed in SEEDS:
                    left,right = groups[cls,seed,spec['left_arm']],groups[cls,seed,spec['right_arm']]
                    comparisons.append({**spec,'readout':field,'class_name':cls,'reference_seed':seed,
                        **paired_stats(ids,[left[i][field] for i in ids],[right[i][field] for i in ids])})
    readout_controls = []
    for (cls,seed,a),values in sorted(groups.items()):
        ids=list(plan['groups'][cls]['normal_threshold'])
        for field in ('top','max'):
            readout_controls.append({'class_name':cls,'reference_seed':seed,'arm_id':a,
                'comparison':'raw_'+field+'_vs_existing_fusion','left_readout':field,'right_readout':'score',
                **paired_stats(ids,[values[i][field] for i in ids],[values[i]['score'] for i in ids])})
    require(len(comparisons)==1026 and len(readout_controls)==432,'diagnostic output counts')
    return {'status':'DESCRIPTIVE_NORMAL_RANK_AUDIT_COMPLETE','script_sha256':sha(__file__),
        'inputs':{'run_receipt_sha256':sha(run_dir/'receipt.json'),'plan_sha256':PLAN_SHA,'artifacts':receipt['artifacts']},
        'scope':{'unique_threshold_normals':300,'groups_per_arm_pair':18,'not_independent_group_replicates':'Same images reused across3 reference seeds,arms,readouts; acquisition groups UNKNOWN.',
            'calibration':'Each raw readout and existing fused score uses the same threshold50 rank49 strict rule. No alpha search; fit50 retained for fusion; unused fit normals are not reassigned.',
            'fpr':'Threshold-normal rejection count is structurally0or1/50, not measured generalization FPR. Alarm identity exchange only.',
            'allowed_conclusion':'Observed rank inversions cannot be removed by a strictly increasing scalar remapping. No ordering is identified as better.',
            'not_claimed':['independent confirmation','FPR improvement','recall','AUROC','shift robustness','pure frequency/context mechanism','new method novelty','PatchCore/LDKNN result'],
            'crossfit':'NOT_RUN. No data roles or frozen thresholds overwritten.'},
        'positive_affine_null':affine_null,'comparison_details':comparisons,
        'comparison_summaries':summarize(comparisons,('comparison','N','readout')),
        'class_comparison_summaries':summarize(comparisons,('comparison','N','readout','class_name')),
        'simple_readout_control_details':readout_controls,
        'simple_readout_control_summaries':summarize(readout_controls,('comparison',))}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    require(not args.output.exists(),'refuse overwrite')
    result=analyze(args.run_dir,args.plan)
    with args.output.open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({'status':result['status'],'path':str(args.output),'sha256':sha(args.output),
        'comparison_details':len(result['comparison_details']),'simple_readout_controls':len(result['simple_readout_control_details']),
        'positive_affine_null':result['positive_affine_null']}))


if __name__=='__main__':
    main()
