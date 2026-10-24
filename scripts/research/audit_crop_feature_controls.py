#!/usr/bin/env python3
"""Independent normal-only CPU audit. No production imports, torch, image or GT readers.

Required files: run/{receipt.json,scalar_rows.jsonl,calibration.json,normal_scores.json,
paired_normal_effects.jsonl,normal_contrast_summary.json}; parity/{receipt.json,
parity_checks.json,real_null_checks.json}; both execution JSONs, plan, bundle and
EXPORT_COMPLETE receipt. No feature arrays are loaded. Stored GPU per-token
monotonicity cannot be reconstructed from distance hashes alone.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

PLAN_SHA = '896f44bf8c890a462a4c21440b813b28a20e1d608ba0572b63ce7e4d891e30f5'
BUDGETS = (32768, 65536, 131072)
CLASSES = ('candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'pipe_fryum')
SEEDS = (17, 29, 43)
NUM_ATOL = 1e-10
NUM_RTOL = 1e-10
RAW_MONOTONE_ATOL = 2e-6
RUNNER_SHA = '66a61d1ed96169b1ecc39f28e2165e385a50057ed800c89fe8083107b16cf0b8'
EXPORTER_SHA = '3785c1b67c27e2ba0138172f519a2c3fe53f07250a8cb4170ddff34c32abfdb9'
HISTORY_SHA = '3efcadeeb27e5057d8ef3fca4956cb2c2f4c2196beec61efc8d04c7ce7ab5ccb'
GPU_UUID = 'GPU-33996de9-eec4-e94b-5ce9-97e14150f401'
READOUT_ID = 'crop6-unfused-stitch448-keep-before-sigma4-top2007-max-v1'
PARITY_TOLERANCE = {'map_abs': 2e-5, 'top_abs': 2e-5, 'max_abs': 2e-5, 'rtol': 0}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(b)
    return h.hexdigest()


def load(path):
    with Path(path).open() as f:
        return json.load(f, parse_constant=lambda s: (_ for _ in ()).throw(ValueError('Nonfinite JSON: ' + s)))


def jsonl(path):
    with Path(path).open() as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                yield json.loads(line, parse_constant=lambda s: (_ for _ in ()).throw(ValueError(f'Nonfinite JSON line{n}: {s}')))


def equal_number(a, b, label):
    require(type(a) in (int, float) and type(b) in (int, float) and math.isfinite(a) and math.isfinite(b), 'nonfinite/nonnumeric ' + label)
    require(math.isclose(a, b, rel_tol=NUM_RTOL, abs_tol=NUM_ATOL), f'{label}: observed={a!r}, independent={b!r}')


def quantile(values, fraction):
    a = sorted(values)
    require(a and all(math.isfinite(x) for x in a), 'invalid quantile inputs')
    rank = (len(a) - 1) * fraction
    lo = math.floor(rank)
    hi = math.ceil(rank)
    return a[lo] + (a[hi] - a[lo]) * (rank - lo)


def fit(values):
    require(len(values) == 50, 'fit budget must be50')
    q1, med, q3 = (quantile(values, p) for p in (.25, .5, .75))
    iqr = q3 - q1
    require(iqr > 1e-6 * max(1., max(map(abs, values))), 'independent DEGENERATE_IQR')
    return {'median': med, 'iqr': iqr}


def unicode_array_sha(strings):
    # The frozen Linux/NumPy native Unicode array is fixed-width UTF32 little endian.
    width = max(map(len, strings)) * 4
    return hashlib.sha256(b''.join(s.encode('utf-32-le').ljust(width, b'\0') for s in strings)).hexdigest()


def arm(q, b, n):
    return f'Q{q}_B{b}_N{n}'


def contrast_specs():
    specs = {}
    for n in BUDGETS:
        hh, hl, lh, ll = arm('H', 'H', n), arm('H', 'L', n), arm('L', 'H', n), arm('L', 'L', n)
        specs[f'Q_given_BH_N{n}'] = {hh: 1, lh: -1}
        specs[f'Q_given_BL_N{n}'] = {hl: 1, ll: -1}
        specs[f'B_given_QH_N{n}'] = {hh: 1, hl: -1}
        specs[f'B_given_QL_N{n}'] = {lh: 1, ll: -1}
        specs[f'QxB_N{n}'] = {hh: 1, hl: -1, lh: -1, ll: 1}
    for q in ('H', 'L'):
        for b in ('H', 'L'):
            for n in BUDGETS[1:]:
                specs[f'capacity_Q{q}_B{b}_{n}_minus_{BUDGETS[0]}'] = {arm(q, b, n): 1, arm(q, b, BUDGETS[0]): -1}
    return specs


def safe_under(root, relative):
    p = (root / relative).resolve()
    require(not Path(relative).is_absolute() and p.is_relative_to(root.resolve()), 'artifact escapes supplied root')
    require(p.is_file(), 'missing artifact: ' + str(p))
    return p


def audit_artifacts(directory, expected_names):
    receipt = load(directory / 'receipt.json')
    require(set(receipt['artifacts']) == set(expected_names), 'unexpected/missing stage artifact manifest')
    for name in expected_names:
        require(sha(safe_under(directory, name)) == receipt['artifacts'][name], 'artifact byte hash mismatch: ' + name)
    return receipt


def row_key(row):
    return row['class_name'], row['reference_seed'], row['arm_id'], row['image_id']


def independent_scalar_audit(plan, run_dir):
    arms = {arm(q, b, n) for n in BUDGETS for q in ('H', 'L') for b in ('H', 'L')}
    expected = {(c, s, a, i) for c, g in plan['groups'].items() for s in SEEDS for a in arms
                for role in ('normal_fit', 'normal_threshold') for i in g[role]}
    require(len(expected) == 21600, 'unexpected frozen expected cohort')
    raw = {}
    for row in jsonl(run_dir / 'scalar_rows.jsonl'):
        key = row_key(row)
        require(key in expected and key not in raw, 'unexpected or duplicate scalar identity')
        image = plan['expected_images'][row['image_id']]
        require(row['role'] == image['role'] and row['condition'] == 'clean', 'scalar role/condition mismatch')
        for field in ('top', 'max'):
            require(type(row[field]) in (int, float) and math.isfinite(row[field]) and row[field] >= 0, 'invalid raw scalar')
        require(row['top'] <= row['max'] + RAW_MONOTONE_ATOL, 'top exceeds maximum')
        for field in ('token_distance_sha256', 'map_sha256'):
            value = row[field]
            require(isinstance(value, str) and len(value) == 64 and set(value) <= set('0123456789abcdef'), 'malformed map/distance hash')
        raw[key] = row
    require(set(raw) == expected, 'incomplete scalar matrix')
    calibration_rows = load(run_dir / 'calibration.json')
    calibration = {(r['class_name'], r['reference_seed'], r['arm_id']): r for r in calibration_rows}
    require(len(calibration) == len(calibration_rows) == 216, 'calibration count/duplicates')
    scores_rows = load(run_dir / 'normal_scores.json')
    scores = {row_key(r): r for r in scores_rows}
    require(len(scores) == len(scores_rows) == 21600 and set(scores) == expected, 'score cohort mismatch')
    boundary = []
    threshold_rejections = {}
    for c, group in plan['groups'].items():
        for seed in SEEDS:
            for a in arms:
                params = {field: fit([raw[(c, seed, a, i)][field] for i in group['normal_fit']]) for field in ('top', 'max')}
                independent_scores = {i: max((raw[(c, seed, a, i)][f] - params[f]['median']) / params[f]['iqr'] for f in ('top', 'max'))
                                      for i in group['normal_fit'] + group['normal_threshold']}
                threshold = sorted(independent_scores[i] for i in group['normal_threshold'])[48]
                recorded = calibration[(c, seed, a)]
                for field in ('top', 'max'):
                    for p in ('median', 'iqr'):
                        equal_number(recorded[field][p], params[field][p], f'fit {c}/{seed}/{a}/{field}/{p}')
                equal_number(recorded['threshold'], threshold, 'independent rank49 threshold')
                require(recorded['strict_greater'] is True and recorded['threshold_rank_1based'] == 49 and recorded['not_generalization_FPR'] is True, 'threshold semantics changed')
                require(recorded['fit_ids_sha256'] == unicode_array_sha(group['normal_fit']), 'fit ID order hash')
                require(recorded['threshold_ids_sha256'] == unicode_array_sha(group['normal_threshold']), 'threshold ID order hash')
                for image in group['normal_fit'] + group['normal_threshold']:
                    key = c, seed, a, image
                    saved = scores[key]
                    require(all(saved[k] == v for k, v in raw[key].items()), 'normal_scores raw identity/readout drift')
                    equal_number(saved['score'], independent_scores[image], 'recomputed score')
                    equal_number(saved['threshold'], threshold, 'row threshold')
                    require(type(saved['alarm']) is bool and saved['alarm'] == (saved['score'] > saved['threshold']), 'strict alarm not consistent with saved numbers')
                    actual_alarm = independent_scores[image] > threshold
                    if actual_alarm != saved['alarm']:
                        boundary.append({'class': c, 'seed': seed, 'arm': a, 'image': image,
                                         'saved_margin': saved['score'] - saved['threshold'],
                                         'independent_margin': independent_scores[image] - threshold})
                rejected = sum(scores[(c, seed, a, i)]['alarm'] for i in group['normal_threshold'])
                require(rejected == recorded['in_sample_threshold_reject_count'] and 0 <= rejected <= 1, 'rank49 threshold rejection count')
                threshold_rejections[str((c, seed, a))] = rejected
    monotone_max_increase = {'top': 0., 'max': 0.}
    comparisons = 0
    calibrated_increases = 0
    for c, group in plan['groups'].items():
        for seed in SEEDS:
            for image in group['normal_fit'] + group['normal_threshold']:
                for q in ('H', 'L'):
                    for b in ('H', 'L'):
                        for low, high in zip(BUDGETS, BUDGETS[1:]):
                            lo, hi = (c, seed, arm(q, b, low), image), (c, seed, arm(q, b, high), image)
                            for field in ('top', 'max'):
                                increase = raw[hi][field] - raw[lo][field]
                                monotone_max_increase[field] = max(monotone_max_increase[field], increase)
                                require(increase <= RAW_MONOTONE_ATOL, f'raw capacity monotonicity failed {hi}/{field}: {increase}')
                                comparisons += 1
                            calibrated_increases += scores[hi]['score'] > scores[lo]['score'] + NUM_ATOL
    return raw, scores, {'scalar_rows': len(raw), 'calibration_groups': len(calibration),
        'raw_readout_monotone_comparisons': comparisons, 'raw_readout_max_increase': monotone_max_increase,
        'raw_readout_tolerance': RAW_MONOTONE_ATOL, 'calibrated_score_capacity_increases_descriptive_only': calibrated_increases,
        'calibrated_score_monotonicity_required': False, 'strict_recomputed_alarm_boundary_disagreements': boundary,
        'threshold_rejection_count_distribution': {str(n): list(threshold_rejections.values()).count(n) for n in (0, 1)}}


def contrast_audit(scores, run_dir):
    specs = contrast_specs()
    expected = {}
    summaries = {}
    images = sorted({(r['class_name'], r['reference_seed'], r['role'], r['image_id']) for r in scores.values()})
    for c, seed, role, image in images:
        for name, coeff in specs.items():
            values = {field: math.fsum(weight * scores[(c, seed, a, image)][field] for a, weight in coeff.items())
                      for field in ('top', 'max', 'score')}
            expected[(c, seed, role, image, name)] = values
            for field, value in values.items():
                summaries.setdefault((c, seed, role, name, field), []).append(value)
    seen = set()
    for row in jsonl(run_dir / 'paired_normal_effects.jsonl'):
        key = row['class_name'], row['reference_seed'], row['role'], row['image_id'], row['contrast']
        require(key in expected and key not in seen, 'invalid/duplicate paired contrast')
        seen.add(key)
        for field in ('top', 'max', 'score'):
            equal_number(row[field], expected[key][field], 'contrast coefficient/sign ' + str(key))
    require(seen == set(expected) and len(seen) == 41400, 'paired contrast cohort/count')
    seen = set()
    for row in load(run_dir / 'normal_contrast_summary.json')['summaries']:
        key = row['class_name'], row['reference_seed'], row['role'], row['contrast'], row['readout']
        require(key in summaries and key not in seen, 'invalid/duplicate summary identity')
        seen.add(key)
        values = summaries[key]
        require(len(values) == row['n_images'] == 50 and row['not_independent_test_effect'] is True, 'summary budget/scope')
        for field, value in {'mean': math.fsum(values) / len(values), 'median': statistics.median(values), 'min': min(values), 'max': max(values)}.items():
            equal_number(row[field], value, 'summary ' + field)
    require(seen == set(summaries) and len(seen) == 2484, 'summary cohort/count')
    return {'paired_rows': 41400, 'summary_rows': 2484, 'contrasts_per_query_seed': 23,
            'interaction_sign': 'HH-HL-LH+LL', 'capacity_sign': 'larger_bank-minus-32768', 'independent_recompute': 'stdlib math.fsum/statistics; no production code imported'}


def parity_audit(parity_dir, plan):
    receipt = audit_artifacts(parity_dir, ('parity_checks.json', 'real_null_checks.json'))
    require(receipt['status'] == 'PARITY_PASS' and receipt['normal_only'] is True and receipt['records'] == 72, 'invalid parity receipt')
    checks = load(parity_dir / 'parity_checks.json')
    expected = {(c, s, plan['groups'][c][role][0], branch) for c in CLASSES for s in SEEDS
                for role in ('normal_fit', 'normal_threshold') for branch in ('H', 'L')}
    seen = set()
    max_errors = {x: 0. for x in ('map_abs', 'top_abs', 'max_abs')}
    for row in checks:
        key = row['class_name'], row['reference_seed'], row['image_id'], row['branch']
        require(key in expected and key not in seen and row['role'] == plan['expected_images'][row['image_id']]['role'], 'parity record identity')
        seen.add(key)
        for k in max_errors:
            value = row['errors'][k]
            require(math.isfinite(value) and 0 <= value <= 2e-5, 'historical parity error exceeded')
            max_errors[k] = max(max_errors[k], value)
    require(seen == expected and len(checks) == 72, 'missing parity records')
    for k,v in max_errors.items(): equal_number(receipt['max_errors'][k], v, 'parity max error')
    nulls = load(parity_dir / 'real_null_checks.json')
    expected = {(c, s, b) for c in CLASSES for s in SEEDS for b in ('H', 'L')}
    seen = set()
    nullmax = {'reverse': 0., 'duplicate4': 0.}
    for row in nulls:
        key = row['class_name'], row['reference_seed'], row['branch']
        require(key in expected and key not in seen, 'invalid duplicate/null group')
        seen.add(key)
        require(row['image_id'] == plan['groups'][key[0]]['normal_fit'][0], 'null image selection changed')
        require(row['query_token_indices'] == [c*1024+t for c in range(4) for t in range(16)] and row['query_tokens'] == 64, 'null token selection changed')
        require(row['distinct_bank_tokens'] == 32768 and row['storage_rows'] == {'original':32768,'reverse':32768,'duplicate4':131072}, 'null bank budget changed')
        equal_number(row['tolerance'],2e-6,'null tolerance')
        for k in nullmax:
            value=row['max_abs_error'][k];require(math.isfinite(value) and 0<=value<=2e-6,'null error exceeded');nullmax[k]=max(nullmax[k],value)
    require(seen==expected and len(nulls)==36 and receipt['real_null_pass'] is True and receipt['real_null_groups']==36,'missing null groups')
    for k,v in nullmax.items():equal_number(receipt['real_null_max_errors'][k],v,'null max error')
    return receipt, {'records':72,'null_groups':36,'max_errors':max_errors,'null_max_errors':nullmax,
                     'scope':'Receipt/identity/cohort/artifact consistency; raw historical maps were not downloaded/recomputed by this result audit.'}


def valid_sha(value):
    return isinstance(value, str) and len(value) == 64 and set(value) <= set('0123456789abcdef')


def validate_bundle_descriptors(entry):
    dims = entry['native_wh']
    require(len(dims) == 2 and all(type(v) is int and v > 0 for v in dims), 'invalid native dimensions metadata')
    reference = entry['role'] == 'reference'
    branches = ('H', 'L') if reference else ('H', 'L', 'keep')
    require(not reference or 'keep' not in entry, 'unexpected reference keep descriptor')
    prefix = hashlib.sha256(entry['image_id'].encode()).hexdigest()[:24]
    for branch in branches:
        d = entry[branch]
        shape = [32,32] if branch == 'keep' else ([8,4,32,32,384] if reference else [4,32,32,384])
        dtype = 'uint8' if branch == 'keep' else 'float32'
        require(d['shape'] == shape and d['dtype'] == dtype and d['order'] == 'C', 'array descriptor shape/dtype/order')
        require(d['path'] == 'arrays/' + prefix + '_' + branch + '.npy', 'array descriptor path layout')
        require(valid_sha(d['sha256']) and valid_sha(d['payload_sha256']), 'array descriptor hash malformed')
        payload_bytes = math.prod(shape) * (1 if branch == 'keep' else 4)
        require(type(d['bytes']) is int and payload_bytes < d['bytes'] <= payload_bytes + 16384, 'array descriptor byte count')


def validate_signature(receipt, execution, plan, bundle_sha, export_sha, export):
    signature = receipt['binding_signature']
    backend = signature['backend']
    expected_backend = {'device': GPU_UUID, 'numpy': export['runtime_versions']['numpy'],
        'float': 'float32', 'tf32': False, 'amp': False, 'query_chunk': 1024, 'bank_chunk': 16384,
        'torch': export['runtime_versions']['torch'], 'cuda': export['runtime_versions']['cuda'],
        'gpu_name': 'NVIDIA RTX A6000', 'shared_gpu': True, 'cpu_threads': 2}
    require(set(backend) == set(expected_backend) | {'effective_allocator_fraction'}, 'backend metadata keys changed')
    require(all(backend[k] == v for k, v in expected_backend.items()), 'backend differs from frozen execution/export runtime')
    fraction = backend['effective_allocator_fraction']
    require(type(fraction) in (int, float) and math.isfinite(fraction) and 0 < fraction <= .15, 'effective allocator fraction invalid')
    frozen = {'device': GPU_UUID, 'query_chunk': 1024, 'bank_chunk': 16384,
        'max_similarity_bytes': 67108864, 'max_host_working_bytes': 2147483648,
        'allow_shared_gpu': True, 'gpu_memory_fraction': .15, 'max_gpu_allocated_bytes': 6442450944,
        'max_parity_records': 72, 'parity_tolerance': PARITY_TOLERANCE,
        'null_probe_tokens_per_crop': 16, 'null_probe_abs_tolerance': 2e-6,
        'runner_source_sha256': RUNNER_SHA, 'exporter_source_sha256': EXPORTER_SHA}
    require(all(execution[k] == v for k, v in frozen.items()), 'frozen execution configuration changed')
    require(execution['max_wall_seconds'] == {'run':14400,'parity':1800}[execution['stage']], 'stage wall budget changed')
    require(execution['historical_normal_descriptor']['sha256'] == HISTORY_SHA, 'historical descriptor seal changed')
    expected = {'runner_sha256': RUNNER_SHA, 'plan_sha256': PLAN_SHA,
        'bundle_sha256': bundle_sha, 'preparation_helper_sha256': plan['preparation_script_sha256'],
        'export_receipt_sha256': export_sha, 'exporter_source_sha256': EXPORTER_SHA,
        'readout_id': READOUT_ID, 'backend': backend, 'parity_tolerance': PARITY_TOLERANCE,
        'null_probe_tokens_per_crop': 16, 'null_probe_abs_tolerance': 2e-6,
        'historical_normal_descriptor': HISTORY_SHA}
    require(signature == expected, 'signature differs from actual files/frozen execution')


def audit(args):
    plan=load(args.plan);require(sha(args.plan)==PLAN_SHA,'frozen plan hash changed')
    require(tuple(plan['groups'])==CLASSES and tuple(plan['scope']['reference_seeds'])==SEEDS,'plan scope changed')
    run=audit_artifacts(args.run_dir,('scalar_rows.jsonl','calibration.json','normal_scores.json','paired_normal_effects.jsonl','normal_contrast_summary.json'))
    require(run['status']=='NORMAL_MATRIX_COMPLETE' and run['normal_only'] is True,'run not complete normal-only')
    require(run['scalar_rows']==21600 and run['calibration_groups']==216,'run counts')
    require(run['test_images_read']==0 and run['gt_masks_read']==0 and run['generalization_metrics_computed'] is False,'run scope changed')
    parity,parity_checks=parity_audit(args.parity_dir,plan)
    require(run['binding_signature']==parity['binding_signature'],'run/parity signature mismatch')
    export=load(args.export_receipt);bundle=load(args.bundle)
    require(export['status']=='EXPORT_COMPLETE' and export['normal_only'] is True and export['encoder_views']==9344 and export['unique_images']==671,'export scope/status')
    require(export['bundle_sha256']==sha(args.bundle) and export['plan_sha256']==PLAN_SHA,'export bundle/plan binding')
    require(export['exporter_sha256']==EXPORTER_SHA,'exporter code changed')
    require(export['source_binding_sha256']==plan['source_binding_sha256'] and export['weight_sha256']==plan['weight_sha256'],'export source/weight binding')
    require(bundle['schema']=='crop-feature-bundle-v1','bundle schema changed')
    require(export['lineage']==bundle['lineage'],'export/bundle lineage mismatch')
    require(export['origin_kind']==bundle['lineage']['origin_kind']=='separately_authorized_new_encoding','export origin changed')
    require(bundle['lineage']['runtime_versions']==export['runtime_versions'],'export runtime lineage mismatch')
    for field in plan['lineage_gate']['required_fields']:
        if field != 'export_or_recovery_receipt_sha256':
            require(bundle['lineage'].get(field) not in (None, '', {}), 'missing export lineage field: '+field)
    expected=plan['expected_images'];entries=bundle['images']
    require(len(entries)==671 and len({r['image_id'] for r in entries})==671,'bundle cohort count')
    for row in entries:
        require(row['image_id'] in expected and all(row.get(k)==v for k,v in expected[row['image_id']].items()),'bundle identity/role mismatch')
        validate_bundle_descriptors(row)
    require(bundle['source_binding_sha256']==plan['source_binding_sha256'] and bundle['weight_sha256']==plan['weight_sha256'],'bundle source binding')
    bindings={}
    for stage,path,receipt in [('run',args.run_execution,run),('parity',args.parity_execution,parity)]:
        execution=load(path)
        require(execution['stage']==stage and execution['authorized'] is True,'execution stage/auth mismatch')
        require(sha(path)==receipt['execution_sha256'],'execution receipt hash')
        require(execution['plan_sha256']==PLAN_SHA and execution['bundle_sha256']==sha(args.bundle),'execution plan/bundle hash')
        require(execution['export_receipt']['sha256']==sha(args.export_receipt),'export receipt binding')
        require(execution['runner_source_sha256']==receipt['runner_sha256']==receipt['binding_signature']['runner_sha256'],'runner code binding')
        require(receipt['binding_signature']['preparation_helper_sha256']==plan['preparation_script_sha256'],'helper code binding')
        validate_signature(receipt,execution,plan,sha(args.bundle),sha(args.export_receipt),export)
        require(receipt.get('isolated_efficiency_benchmark') is False,'shared timing scope missing')
        require(receipt['peak_gpu_allocated_bytes']<=execution['max_gpu_allocated_bytes'],'reported GPU peak cap')
        bindings[stage]={'execution_sha256':sha(path),'receipt_sha256':sha((args.run_dir if stage=='run' else args.parity_dir)/'receipt.json')}
    require(load(args.run_execution)['parity_receipt']['sha256']==sha(args.parity_dir/'receipt.json'),'run gate receipt hash')
    raw,scores,scalars=independent_scalar_audit(plan,args.run_dir)
    contrasts=contrast_audit(scores,args.run_dir)
    report={'status':'PASS_SAVED_NORMAL_RESULTS' if not scalars['strict_recomputed_alarm_boundary_disagreements'] else 'NUMERICAL_BOUNDARY_REVIEW_REQUIRED',
            'script_sha256':sha(__file__),'plan_sha256':PLAN_SHA,'bindings':bindings,'export_receipt_sha256':sha(args.export_receipt),'bundle_sha256':sha(args.bundle),
            'bundle_descriptor_scope':'Metadata structure/hash declarations only; no array content, header, file hash, or payload hash was recomputed by this audit.',
            'scalar_and_calibration_audit':scalars,'contrast_audit':contrasts,'parity_receipt_audit':parity_checks,
            'token_distance_monotonicity':{'status':'UNVERIFIABLE_FROM_HASH_ONLY_OUTPUT','reason':'Production artifacts contain token_distance_sha256, not per-token distances. No claim of complete independent GPU token-distance or rendered-map reconstruction.'},
            'readout_scope':'top/max scalar consistency and capacity monotonicity verified. Stitch/keep/blur are reviewed code and historical parity evidence, not freshly reconstructed from missing maps here.',
            'scope':'Only frozen metadata and new normal-only artifacts. No anomaly images/results, test labels, GT, encoder or GPU work. In-sample threshold alarms are not generalization FPR.'}
    return report


def self_test():
    require(fit(list(range(50)))=={'median':24.5,'iqr':24.5},'linear quantile oracle')
    scores=list(range(50));threshold=sorted(scores)[48]
    require(threshold==48 and sum(x>threshold for x in scores)==1 and not threshold>threshold,'rank49 strict oracle')
    require(sum(x>0 for x in [0]*50)==0,'ties conservative strict oracle')
    require(sum(w*{'QH_BH_N32768':10,'QH_BL_N32768':4,'QL_BH_N32768':3,'QL_BL_N32768':2}[a]
                for a,w in contrast_specs()['QxB_N32768'].items())==5,'interaction direction oracle')
    require(len(contrast_specs())==23,'contrast count oracle')
    try:equal_number(1.,2.,'intentional mismatch')
    except ValueError:pass
    else:raise AssertionError('corruption did not fail')
    plan = {'preparation_script_sha256':'a'*64}
    export = {'runtime_versions':{'numpy':'fixture','torch':'fixture','cuda':'fixture'}}
    backend = {'device':GPU_UUID,'numpy':'fixture','torch':'fixture','cuda':'fixture',
        'float':'float32','tf32':False,'amp':False,'query_chunk':1024,'bank_chunk':16384,
        'gpu_name':'NVIDIA RTX A6000','shared_gpu':True,'cpu_threads':2,'effective_allocator_fraction':.125}
    execution = {'stage':'run','device':GPU_UUID,'query_chunk':1024,'bank_chunk':16384,
        'max_similarity_bytes':67108864,'max_host_working_bytes':2147483648,'allow_shared_gpu':True,
        'gpu_memory_fraction':.15,'max_gpu_allocated_bytes':6442450944,'max_parity_records':72,
        'parity_tolerance':PARITY_TOLERANCE,'null_probe_tokens_per_crop':16,'null_probe_abs_tolerance':2e-6,
        'runner_source_sha256':RUNNER_SHA,'exporter_source_sha256':EXPORTER_SHA,'max_wall_seconds':14400,
        'historical_normal_descriptor':{'sha256':HISTORY_SHA}}
    signature = {'runner_sha256':RUNNER_SHA,'plan_sha256':PLAN_SHA,'bundle_sha256':'b'*64,
        'preparation_helper_sha256':'a'*64,'export_receipt_sha256':'c'*64,'exporter_source_sha256':EXPORTER_SHA,
        'readout_id':READOUT_ID,'backend':backend,'parity_tolerance':PARITY_TOLERANCE,
        'null_probe_tokens_per_crop':16,'null_probe_abs_tolerance':2e-6,'historical_normal_descriptor':HISTORY_SHA}
    receipt = {'binding_signature':signature}
    validate_signature(receipt,execution,plan,'b'*64,'c'*64,export)
    tests = 7
    for field in ('plan_sha256','bundle_sha256','export_receipt_sha256','exporter_source_sha256','readout_id'):
        bad = copy.deepcopy(receipt);bad['binding_signature'][field]='WRONG'
        try:validate_signature(bad,execution,plan,'b'*64,'c'*64,export)
        except ValueError:pass
        else:raise AssertionError('signature corruption accepted: '+field)
        tests += 1
    bad = copy.deepcopy(receipt);bad['binding_signature']['backend']['tf32']=True
    try:validate_signature(bad,execution,plan,'b'*64,'c'*64,export)
    except ValueError:pass
    else:raise AssertionError('TF32 metadata accepted')
    tests += 1
    image = 'fixture/Data/Images/Normal/0001.JPG'
    prefix = hashlib.sha256(image.encode()).hexdigest()[:24]
    entry = {'image_id':image,'role':'normal_fit','native_wh':[300,200]}
    for branch in ('H','L','keep'):
        shape = [32,32] if branch=='keep' else [4,32,32,384]
        entry[branch] = {'path':'arrays/'+prefix+'_'+branch+'.npy','sha256':'d'*64,
            'payload_sha256':'e'*64,'shape':shape,'dtype':'uint8' if branch=='keep' else 'float32',
            'order':'C','bytes':math.prod(shape)*(1 if branch=='keep' else 4)+128}
    validate_bundle_descriptors(entry);tests += 1
    for field,value in [('path','../outside.npy'),('dtype','object'),('shape',[1])]:
        bad = copy.deepcopy(entry);bad['H'][field]=value
        try:validate_bundle_descriptors(bad)
        except ValueError:pass
        else:raise AssertionError('descriptor corruption accepted: '+field)
        tests += 1
    bad=copy.deepcopy(entry);del bad['keep']
    try:validate_bundle_descriptors(bad)
    except KeyError:pass
    else:raise AssertionError('missing keep accepted')
    tests += 1
    return {'status':'SELF_TEST_PASS','tests':tests,'scope':'Hand-calculated math plus synthetic signature and descriptor corruption checks; no production imports or real data.'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('plan','run-dir','parity-dir','run-execution','parity-execution','export-receipt','bundle','output'):
        p.add_argument('--'+name,type=Path)
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test:
        print(json.dumps(self_test()));return
    require(all(getattr(a,k.replace('-','_')) is not None for k in ('plan','run-dir','parity-dir','run-execution','parity-execution','export-receipt','bundle','output')),'all input paths and fresh output are required')
    require(not a.output.exists(),'refuse to overwrite audit output')
    started=time.monotonic()
    try:out=audit(a)
    except Exception as exc:out={'status':'FAIL','error_type':type(exc).__name__,'error':str(exc),'script_sha256':sha(__file__)}
    out['wall_seconds']=time.monotonic()-started
    with a.output.open('x') as f:json.dump(out,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({'status':out['status'],'output':str(a.output),'sha256':sha(a.output)}))
    if out['status']!='PASS_SAVED_NORMAL_RESULTS':raise SystemExit(2)

if __name__=='__main__':main()
