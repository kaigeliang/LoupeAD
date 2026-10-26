#!/usr/bin/env python3
"""Evaluate sealed ContextNormal decisions; GT is opened only after seal checks.

Reuses the authenticated legacy component reader and metric definitions. Never
imports the runner/core, loads feature arrays, or computes new model predictions.
--check-seal is GT-free. --run evaluates counts; --bootstrap additionally performs
the predeclared image-cluster resampling. Neither option is run by preparation.
"""
import argparse
import collections
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import re
import statistics
import time
import analyze_pixel_supported_gate as legacy

ARMS = ('HF', 'CenterNormal', 'ContextNormal', 'ShuffledPair')
CLASSES = ('candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'pipe_fryum')
SEEDS = (17, 29, 43)
CONDITIONS = ('clean', 'dim_070', 'bright_130', 'shift_12_m8')
NEW_ARMS = ARMS[1:]
PRIMARY = 'ContextNormal'
FORBIDDEN = {'label', 'labels', 'GT', 'gt', 'mask', 'masks', 'ground_truth'}
DECISION_FIELDS = {'class_name','image_id','condition','seed','arm','G_HF','V','G_new','reason','HF_score',
                   'image_threshold','pixel_threshold','HF_map_sha256','witness','witness_sha256',
                   'feature_file_sha256','raw_heatmap_unchanged','final_binary_map'}
MATCH_FIELDS = {'class_name','image_id','condition','arm','cell','C','R','valid','reason','donors','supported','feature_file_sha256'}


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    with (gzip.open(path, 'rt') if str(path).endswith('.gz') else open(path)) as f:
        return json.load(f)


def lines(path):
    with gzip.open(path, 'rt') as f:
        for line in f:
            require(line.strip(), 'Empty JSONL row')
            yield json.loads(line)


def safe_file(root, relative):
    path = Path(relative)
    require(not path.is_absolute() and '..' not in path.parts, 'Unsafe relative artifact')
    result = (Path(root)/path).resolve()
    require(result.is_relative_to(Path(root).resolve()) and result.is_file(), 'Missing/escaping artifact: '+relative)
    return result


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def digest(value):
    require(isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value), 'Invalid SHA256')


def no_labels(value):
    if isinstance(value, dict):
        require(not FORBIDDEN.intersection(value), 'GT field in prediction input')
        for v in value.values(): no_labels(v)
    elif isinstance(value, list):
        for v in value: no_labels(v)


def key(row):
    return row['class_name'], int(row['seed']), row['condition'], row.get('image_id', row.get('image'))


def group_key(row):
    return row['class_name'], row['image_id'], row['condition']


def check_artifacts(root, bindings):
    for name, expected in bindings.items():
        require(sha(safe_file(root, name)) == expected, 'Artifact SHA mismatch: '+name)


def parallel_fit_lineage(root, execution, receipt):
    if 'scheduler_source_sha256' not in execution:
        require('scheduler_source_sha256' not in receipt, 'Unexpected scheduler identity')
        return
    digest(execution['scheduler_source_sha256'])
    require(execution['scheduler_source_sha256']==receipt.get('scheduler_source_sha256') and
            execution.get('operation')=='fit' and execution.get('workers') in (1,2,3), 'Parallel scheduler scope')
    require('parallel_manifest.json' in receipt['artifacts'], 'Parallel manifest not sealed')
    path=Path(root)/'parallel_manifest.json'
    require(sha(path)==receipt['artifacts']['parallel_manifest.json'], 'Parallel manifest SHA mismatch')
    m=read(path)
    new,reused=set(execution['new_classes']),set(execution.get('reuse_classes',{}))
    require(not(new & reused) and new|reused==set(CLASSES) and set(m['classes'])==set(CLASSES)
            and m['all_children_reaped'] is True and m['workers']==execution['workers'], 'Parallel class coverage/cleanup')
    require(m['peak_total_rss_bytes']<=execution['max_total_rss_bytes'], 'Parallel aggregate resource cap')
    for cls,record in m['classes'].items():
        if cls in reused:
            require(record==dict(kind='reused_completed_class_from_partial_run',**execution['reuse_classes'][cls]),
                    'Reused class provenance')
        else:
            rel='classes/'+cls+'/receipt.json'
            require(record['kind']=='parallel_class' and record['receipt_sha256']==receipt['artifacts'].get(rel),
                    'Parallel child binding')
            child=read(safe_file(root,rel))
            require(child['status']=='CLASS_FIT_COMPLETE' and child['class_name']==cls and
                    child['scheduler_source_sha256']==execution['scheduler_source_sha256'] and
                    child['source_sha256']==execution['source_sha256'] and child['runtime']==execution['runtime'] and
                    child['execution_sha256']==sha(Path(root)/'execution.json') and
                    child['protocol_sha256']==execution['protocol_sha256'] and
                    child['GT_read'] is False and child['test_features_read'] is False and child['new_encoder_forwards']==0,
                    'Parallel child lineage/scope')


def execution_profile(root, bindings, protocol_sha, stage):
    require('execution.json' in bindings, 'Missing sealed execution profile')
    e = read(safe_file(root, 'execution.json'))
    cpu = e.get('schema') == 'context-normal-cpu-execution-v1' and e.get('device') == 'cpu' and e.get('threads') == 1
    cuda_fit = e.get('schema') == 'context-normal-cuda-execution-v1' and e.get('device') == 'cuda:0' and stage == 'fit'
    cuda_predict = e.get('schema') == 'context-normal-cuda-predict-execution-v1' and e.get('device') == 'cuda:0' and stage == 'predict'
    require((cpu or cuda_fit or cuda_predict) and e.get('protocol_sha256') == protocol_sha and
            e.get('authorized') is True and e.get('stage') == stage,
            'Execution profile scope mismatch')
    require(all(type(e.get(k)) is int and e[k] > 0 for k in ('max_wall_seconds','max_rss_bytes')),
            'Execution resource limits missing')
    if cuda_fit:
        require(type(e.get('max_gpu_reserved_bytes')) is int and e['max_gpu_reserved_bytes'] > 0,
                'CUDA resource limit missing')
        pin = e.get('qualification_receipt', {})
        require(set(pin) == {'path', 'sha256'} and Path(pin['path']).is_absolute(), 'CUDA qualification lineage missing')
        qp = Path(pin['path'])
        require(sha(qp) == pin['sha256'], 'CUDA qualification receipt SHA mismatch')
        q, fit_receipt = read(qp), read(Path(root)/'receipt.json')
        runtime = e.get('runtime')
        require(isinstance(runtime, dict) and set(runtime) ==
                {'torch','cuda','numpy','gpu','gpu_uuid','tf32','cpu_blas_threads'} and
                all(isinstance(runtime[k], str) and runtime[k] for k in ('torch','cuda','numpy','gpu','gpu_uuid')) and
                runtime['tf32'] is False and runtime['cpu_blas_threads'] == 1, 'CUDA runtime identity missing')
        require(q.get('status') == 'CUDA_QUALIFICATION_PASS' and q.get('protocol_sha256') == protocol_sha
                and q.get('source_sha256') == e.get('source_sha256') == fit_receipt.get('source_sha256')
                and q.get('runtime') == e.get('runtime') == fit_receipt.get('runtime'), 'CUDA qualification lineage mismatch')
        require(set(e.get('source_sha256', {})) == {'context_normal_gpu.py', 'run_context_normal_gpu.py'}, 'CUDA source scope')
        for value in e['source_sha256'].values(): digest(value)
        check_artifacts(qp.parent, q['artifacts'])
        require(q['feature_sha256'] == fit_receipt['feature_sha256'], 'CUDA qualification feature identity')
        require(q.get('GT_read') is False and q.get('test_features_read') is False
                and q.get('new_encoder_forwards') == 0, 'CUDA qualification scope')
        parallel_fit_lineage(root,e,fit_receipt)
    if cuda_predict:
        require(e.get('threads') == 1 and type(e.get('max_gpu_reserved_bytes')) is int
                and e['max_gpu_reserved_bytes'] > 0, 'CUDA prediction resource limits')
        expected = {'run_context_normal_predict.py','context_normal_gpu.py',
                    'run_context_normal_gpu.py','run_context_normal_export.py'}
        require(set(e.get('source_sha256',{})) == expected, 'Prediction source scope')
        for name, value in e['source_sha256'].items():
            require(sha(Path(__file__).with_name(name)) == value, 'Prediction source identity')
        pin = e.get('qualification_receipt',{})
        require(set(pin) == {'path','sha256'} and Path(pin['path']).is_absolute()
                and sha(pin['path']) == pin['sha256'], 'Prediction qualification pin')
        q = read(pin['path'])
        require(q['status'] == 'CUDA_PREDICT_QUALIFICATION_PASS' and q['protocol_sha256'] == protocol_sha
                and q['source_sha256'] == e['source_sha256'] and q['runtime'] == e['runtime']
                and q['fit_receipt_sha256'] == e['fit_receipt_sha256'] and q['GT_read'] is False
                and q['test_features_read'] is False and q['new_encoder_forwards'] == 0,
                'Prediction qualification lineage')
        check_artifacts(Path(pin['path']).parent,q['artifacts'])
        parity = read(Path(pin['path']).parent/'parity.json')
        rows = parity['records']
        require(parity['status'] == 'PASS' and len(rows) == 36 and
                len({(x['class_name'],x['image_id'],x['arm']) for x in rows}) == 36 and
                all(x['class_name'] in CLASSES and x['arm'] in NEW_ARMS and x['queries'] == 32
                    and x['support_equal'] is True and x['donor_identity_equal'] is True
                    and x['valid_reasons_equal'] is True and 0 <= x['max_abs_error'] <= 2e-5 for x in rows),
                'Prediction qualification checks')
        for name in ('export_execution','export_audit'):
            pin = e[name]
            require(set(pin) == {'path','sha256'} and Path(pin['path']).is_absolute()
                    and sha(pin['path']) == pin['sha256'], 'Controller lineage pin')
        audit = read(e['export_audit']['path'])
        require(audit['status'] == 'PASS' and audit['arrays_verified'] == 3840
                and audit['bundle_sha256'] == e['test_bundle_sha256'], 'Full export audit')
    if stage == 'predict':
        for name in ('export_receipt','parity_receipt','export_preflight_receipt'):
            pin = e.get(name)
            require(isinstance(pin,dict) and set(pin)=={'path','sha256'} and
                    Path(pin['path']).is_absolute(), 'Export receipt lineage pin missing')
            digest(pin['sha256'])
    return e


def baseline_metadata(protocol, baseline_root):
    """Read only frozen producer roles/scores/thresholds; never evaluation/GT."""
    check_artifacts(baseline_root, protocol['baseline_metadata_sha256'])
    manifest = read(Path(baseline_root)/'assets/manifest.json')
    parent = read(Path(baseline_root)/'score_receipt.json')
    require(tuple(manifest['class_order']) == CLASSES and set(parent['groups']) == {f'{c}_s{s}' for c in CLASSES for s in SEEDS}, 'Baseline population changed')
    result, raw_hashes = {}, {}
    for cls in CLASSES:
        spec = manifest['classes'][cls]
        sets = [set(spec[r]) for r in ('normal_fit', 'normal_threshold', 'test')]
        require(len(sets[0]) == len(sets[1]) == 50 and all(not a & b for a,b in itertools.combinations(sets,2)), 'Role overlap/count')
        for seed in SEEDS:
            name = f'{cls}_s{seed}'; folder = Path(baseline_root)/'groups'/name
            binding = parent['groups'][name]
            require(binding['receipt'] == f'groups/{name}/score_receipt.json' and sha(folder/'score_receipt.json') == binding['sha256'], 'Group receipt identity')
            receipt = read(folder/'score_receipt.json')
            require(receipt['status'] == 'SCORES_SEALED' and receipt['protocol_sha256'] == protocol['baseline_metadata_sha256']['protocol.json'] and receipt['source_sha256'] == parent['source_sha256'], 'Group source identity')
            check_artifacts(folder, {n:receipt['artifacts'][n] for n in ('index.json','scores.json','parameters.json')})
            raw_hashes[name] = receipt['artifacts']['rawmaps.npy']
            index, scores, params = [read(folder/(n+'.json')) for n in ('index','scores','parameters')]
            expected = {(role,'clean',i) for role in ('normal_fit','normal_threshold') for i in spec[role]}
            expected |= {('test',condition,i) for condition in CONDITIONS for i in spec['test']}
            require(len(index) == len(scores) == len(expected), 'Baseline record count')
            seen, calibration = set(), []
            for n,(r,s) in enumerate(zip(index,scores)):
                require(set(r) == {'class_name','condition','group','image','seed'} and set(s) == set(r)|{'index','scores'}, 'Baseline label-free schema')
                require(all(s[k] == v for k,v in r.items()) and s['index'] == n and r['class_name'] == cls and r['seed'] == seed, 'Baseline row identity')
                ident = r['group'],r['condition'],r['image']
                require(ident in expected and ident not in seen, 'Baseline duplicate/unexpected row'); seen.add(ident)
                value = s['scores']['HiFusion']; require(finite(value), 'Nonfinite HF score')
                if r['group'] == 'normal_threshold': calibration.append(value)
                if r['group'] == 'test':
                    tau = params['arms']['HiFusion']['threshold']; require(finite(tau), 'Nonfinite image threshold')
                    result[key(r)] = dict(HF_score=value,image_threshold=tau,G_HF=value>tau,
                        pixel_threshold=protocol['pixel_thresholds']['values'][name]['HF'])
            require(seen == expected and sorted(calibration)[48] == params['arms']['HiFusion']['threshold'], 'Baseline rank49/coverage')
    require(len(result) == 11520 and sum(len(manifest['classes'][c]['test']) for c in CLASSES) == 960, 'Baseline full cohort')
    return manifest, result, raw_hashes


def read_fit(fit_root, protocol_sha, expected_receipt_sha, manifest):
    require(sha(Path(fit_root)/'receipt.json') == expected_receipt_sha, 'Fit receipt SHA')
    receipt = read(Path(fit_root)/'receipt.json')
    require(receipt['status'] == 'FIT_COMPLETE_NOT_EVALUATED' and receipt['protocol_sha256'] == protocol_sha,
            'Fit status/protocol')
    require(receipt['test_features_read'] is False and receipt['GT_read'] is False and receipt['new_encoder_forwards'] == 0, 'Invalid fit role boundary')
    check_artifacts(fit_root, receipt['artifacts'])
    execution_profile(fit_root, receipt['artifacts'], protocol_sha, 'fit')
    thresholds = read(Path(fit_root)/'thresholds.json'); permutations = read(Path(fit_root)/'permutations.json')
    require(set(thresholds) == set(permutations) == set(CLASSES), 'Fit class coverage')
    for cls in CLASSES:
        ids = set(manifest['classes'][cls]['normal_fit']); item = thresholds[cls]
        require(set(permutations[cls]) == ids and {r['image_id'] for r in item['per_image']} == ids and len(item['per_image']) == 50, 'Fit image coverage')
        require(set(item['arms']) == set(NEW_ARMS), 'Fit arm coverage')
        for perm in permutations[cls].values(): require(sorted(perm) == list(range(3136)), 'Invalid permutation')
        for arm in NEW_ARMS:
            t = item['arms'][arm]
            for field in ('t_ctr','t_ctx'):
                if arm == 'CenterNormal' and field == 't_ctx':
                    require(t[field] is None, 'Center-only context threshold'); continue
                values = [r['arms'][arm][field] for r in item['per_image']]
                require(all(finite(v) and v >= 0 for v in values) and t[field] == sorted(values)[47], 'Outer per-image q95 mismatch')
    require(len(receipt['feature_sha256']) == 300, 'Full normal fit payload seals missing')
    for value in receipt['feature_sha256'].values(): digest(value)
    return thresholds, permutations, receipt['source_groups'], receipt['feature_sha256']


def verify_witness(w, original):
    require(type(w['eligible']) is bool and type(w['positive_pixels']) is int and 0 <= w['positive_pixels'] <= 448**2, 'Witness validity/size')
    cells = [tuple(c) for c in w['cells']]
    require(cells == sorted(set(cells)) and all(len(c)==3 and all(type(x) is int for x in c) and
            0<=c[0]<4 and 0<=c[1]<32 and 0<=c[2]<32 for c in cells), 'Invalid witness cells/order')
    if not original:
        require(w['eligible'] is False and w['reason']=='baseline_negative' and not cells and w['witness_pixels']==0, 'Negative HF witness')
    elif not w['positive_pixels']:
        require(w['eligible'] is False and w['reason']=='pixel_positive_empty' and not cells and w['witness_pixels']==0, 'Empty-mask gate fallback')
    else:
        require(type(w['witness_pixels']) is int and max(2007,w['positive_pixels']) <= w['witness_pixels'] <= 448**2 and finite(w['top_cutoff']), 'Positive witness union')
        invalid = [list(c) for c in cells if not (2<=c[1]<=29 and 2<=c[2]<=29)]
        require(w['invalid_cells']==invalid and type(w['unmapped_pixels']) is int and w['unmapped_pixels']>=0, 'Witness boundary declaration')
        reason = 'unmapped_witness' if w['unmapped_pixels'] else ('incomplete_ring' if invalid else 'valid')
        require(w['reason']==reason and w['eligible'] == (reason=='valid') and (cells or not w['eligible']), 'Witness fallback state')
    return cells


def match_support(row, thresholds, fit_ids, groups, permutations):
    require(set(row)==MATCH_FIELDS and row['arm'] in NEW_ARMS, 'Match schema')
    no_labels(row); arm=row['arm']; cell=tuple(row['cell'])
    require(len(cell)==3 and all(type(x) is int for x in cell) and 0<=cell[0]<4 and all(2<=x<=29 for x in cell[1:]), 'Match cell')
    require(type(row['valid']) is bool and type(row['supported']) is bool, 'Match booleans')
    if not row['valid']:
        require(row['supported'] is False and row['R'] is None and row['C'] is None, 'Invalid match must abstain')
        return False
    require(row['reason']=='valid' and len(row['donors'])==2, 'Valid match donor count')
    ds=row['donors']; require(len({d['group_id'] for d in ds})==2, 'Same-group two donors')
    for d in ds:
        require(d['image_id'] in fit_ids and d['group_id']==groups[d['image_id']] and d['paired_center_valid'] is True, 'Donor role/group')
        address=(d['tile'],d['row'],d['col']); paired=(d['center_tile'],d['center_row'],d['center_col'])
        require(all(type(x) is int for x in address+paired) and 0<=address[0]<4 and 0<=paired[0]<4 and
                all(2<=x<=29 for x in address[1:]+paired[1:]), 'Donor center location')
        require(all(finite(d[k]) and d[k]>=0 for k in ('d_ctx','d_ctr','selection_distance')), 'Donor distances')
        require(d['selection_distance']==d['d_ctr' if arm=='CenterNormal' else 'd_ctx'], 'Selection used wrong distance')
        if arm=='ShuffledPair':
            index=address[0]*784+(address[1]-2)*28+address[2]-2
            target=permutations[d['image_id']][index]
            require(paired==(target//784,(target%784)//28+2,target%28+2), 'Broken frozen center permutation')
        else: require(paired==address, 'Same-position center was changed')
    require(ds==sorted(ds,key=lambda d:(d['selection_distance'],d['image_id'],d['tile'],d['row'],d['col'])), 'Donor ordering')
    require(finite(row['R']) and row['R']==max(d['d_ctr'] for d in ds), 'Center residual max')
    ok=row['R']<=thresholds['t_ctr']
    if arm=='CenterNormal': require(row['C'] is None, 'Center-only C must be unused')
    else:
        require(finite(row['C']) and row['C']==max(d['d_ctx'] for d in ds), 'Context residual max')
        ok=ok and row['C']<=thresholds['t_ctx']
    require(row['supported'] is bool(ok), 'Supported flag differs from strict thresholds')
    return bool(ok)


def check_decision_group(rows, baseline, support, feature_sha):
    require(len(rows)==12 and [(r['seed'],r['arm']) for r in rows]==[(s,a) for s in SEEDS for a in ARMS], 'Twelve-row decision group coverage/order')
    result={}
    for seed in SEEDS:
        rr=[r for r in rows if r['seed']==seed]; ref=rr[0]; b=baseline[key(ref)]
        cells=verify_witness(ref['witness'],b['G_HF'])
        for r in rr:
            require(set(r)==DECISION_FIELDS, 'Decision schema'); no_labels(r)
            require(group_key(r)==group_key(ref), 'Mixed query group')
            require(all(type(r[k]) is bool for k in ('G_HF','V','G_new','raw_heatmap_unchanged')), 'Decision booleans')
            require(all(r[k]==b[k] for k in ('G_HF','HF_score','image_threshold','pixel_threshold')), 'Original HF prediction/score changed')
            require(r['raw_heatmap_unchanged'] is True and r['final_binary_map']=='G_new * original_HF_pixel_mask', 'Raw-map/final-mask semantics')
            require(r['feature_file_sha256']==feature_sha, 'Query feature identity')
            for name in ('HF_map_sha256','witness_sha256'): digest(r[name])
            require(r['witness']==ref['witness'] and r['HF_map_sha256']==ref['HF_map_sha256'], 'Witness/map differs by arm')
            require(r['witness_sha256']==hashlib.sha256(json.dumps(r['witness'],sort_keys=True,separators=(',',':')).encode()).hexdigest(), 'Witness payload hash')
            if r['arm']=='HF': expected=False; reason='original_HF'
            elif not b['G_HF'] or not ref['witness']['eligible'] or not cells:
                expected=False; reason=ref['witness']['reason']
            else:
                expected=all(support[r['arm']].get(c,False) for c in cells)
                reason='all_witnesses_supported' if expected else 'unsupported_or_missing_cell'
            require(r['V'] is expected and r['G_new'] is bool(b['G_HF'] and not expected) and r['reason']==reason, 'Veto algebra/evidence/reason mismatch')
        result[key(ref)]=dict(predictions={r['arm']:r['G_new'] for r in rr}, baseline=b['G_HF'],
                             positive_pixels=ref['witness']['positive_pixels'], witness_eligible=ref['witness']['eligible'],
                             witness_reason=ref['witness']['reason'])
    return result


def evaluator_identity(protocol, protocol_sha, amendment_path=None, amendment_sha=None):
    actual = sha(__file__)
    if amendment_path is None:
        require(amendment_sha is None and protocol['evaluation_source_sha256'] == actual, 'Frozen evaluator source changed')
        return None
    require(amendment_sha and sha(amendment_path) == amendment_sha, 'Evaluator amendment SHA mismatch')
    a = read(amendment_path)
    require(a.get('schema') == 'context-normal-evaluator-amendment-v1' and
            a.get('protocol_sha256') == protocol_sha and a.get('prior_evaluator_sha256') == protocol['evaluation_source_sha256']
            and a.get('effective_evaluator_sha256') == actual and
            a.get('scope') in ('qualified_cuda_fit_lineage_only', 'qualified_cuda_fit_and_predict_lineage_only'),
            'Evaluator amendment scope/identity')
    return amendment_sha


def prepared_witnesses(e, p, baseline, raw_hashes):
    """Authenticate label-free CPU preparation and its exact prediction inputs."""
    pin = e['baseline_witness_receipt']
    require(set(pin)=={'path','sha256'} and Path(pin['path']).is_absolute()
            and sha(pin['path'])==pin['sha256'], 'Baseline witness pin')
    path=Path(pin['path']);rec=read(path)
    require(rec['status']=='HF_WITNESSES_SEALED' and rec['protocol_sha256']==e['protocol_sha256']
            and rec['source_sha256']==e['source_sha256']['run_context_normal_predict.py']
            and rec['test_bundle_sha256']==e['test_bundle_sha256'] and rec['GT_read'] is False
            and rec['raw_maps_verified'] is True and rec['normal_pixel_rank49_parity'] is True
            and rec['observations']==11520 and rec['baseline_metadata_sha256']==p['baseline_metadata_sha256'],
            'Baseline witness provenance')
    require(set(rec['artifacts'])=={'observations.jsonl.gz','execution.json'},'Preparation artifact scope')
    check_artifacts(path.parent,rec['artifacts'])
    execution=read(path.parent/'execution.json')
    require(sha(path.parent/'execution.json')==rec['execution_sha256'] and execution['authorized'] is True
            and execution['stage']=='prepare' and execution['device']=='cpu' and execution['threads']==1
            and execution['source_sha256']==rec['source_sha256'],'Preparation execution')
    result={}
    for row in lines(path.parent/'observations.jsonl.gz'):
        no_labels(row);k=(row['class_name'],row['seed'],row['condition'],row['image_id'])
        require(k in baseline and k not in result,'Preparation observation identity')
        b=baseline[k]
        require(row['score']==b['HF_score'] and all(row[f]==b[f] for f in ('image_threshold','pixel_threshold','G_HF')),
                'Preparation HF baseline changed')
        require(row['raw_map_file_sha256']==raw_hashes[f'{k[0]}_s{k[1]}'],'Preparation raw map identity')
        digest(row['HF_map_sha256']);result[k]=row
    require(set(result)==set(baseline),'Preparation full cohort')
    return result


def authenticate_predictions(protocol_path, protocol_sha, prediction_root, fit_root, test_bundle, baseline_root,
                             amendment_path=None, amendment_sha=None):
    """Complete GT-free seal/coverage/evidence validation before legacy GT access."""
    require(sha(protocol_path)==protocol_sha, 'Experiment protocol hash')
    p=read(protocol_path)
    require(p['schema']=='context-normal-experiment-v1' and tuple(p['arms'])==ARMS and
            tuple(p['scope']['classes'])==CLASSES and tuple(p['scope']['seeds'])==SEEDS and tuple(p['scope']['conditions'])==CONDITIONS, 'Fixed experiment scope')
    require(p['scope']['test_image_count']==960 and p['scope']['normal_fit_per_class']==50, 'Fixed cohort size')
    evaluator_identity(p, protocol_sha, amendment_path, amendment_sha)
    require(p['evaluation_reader_sha256']==sha(Path(legacy.__file__)) and p['evaluation_sidecar_protocol_sha256']==legacy.PROTOCOL_SHA256, 'Frozen evaluator/sidecar identity')
    for name,value in p['runner_source_sha256'].items():
        require(Path(name).name==name and sha(Path(__file__).with_name(name))==value, 'Frozen runner source changed')
    receipt=read(Path(prediction_root)/'receipt.json')
    require(receipt['status']=='PREDICTIONS_SEALED_NOT_EVALUATED' and receipt['protocol_sha256']==protocol_sha and
            receipt['GT_read'] is False and receipt['metrics_computed'] is False and receipt['new_encoder_forwards']==0, 'Predictions not sealed before GT')
    require(receipt['decisions']==46080 and receipt['unique_image_conditions']==3840, 'Full decision matrix not sealed')
    require(set(receipt['artifacts'])=={'decisions.jsonl.gz','matches.jsonl.gz','execution.json'}, 'Unexpected prediction artifacts')
    check_artifacts(prediction_root,receipt['artifacts'])
    execution = execution_profile(prediction_root,receipt['artifacts'],protocol_sha,'predict')
    require(execution['test_bundle_sha256']==receipt['test_bundle_sha256'] and
            execution['fit_receipt_sha256']==receipt['fit_receipt_sha256'], 'Execution input pins differ')
    manifest,base,raw_hashes=baseline_metadata(p,baseline_root)
    prepared = prepared_witnesses(execution,p,base,raw_hashes) if execution.get('schema')=='context-normal-cuda-predict-execution-v1' else None
    thresholds,perms,source_groups,fit_feature_seals=read_fit(fit_root,protocol_sha,receipt['fit_receipt_sha256'],manifest)
    require(sha(test_bundle)==receipt['test_bundle_sha256'] and receipt['normal_bundle_sha256']==p['normal_bundle_sha256'], 'Feature bundle identity')
    t=read(test_bundle)
    require(t['schema']=='context-normal-H-bundle-v1' and t['weight_sha256']==p['weight_sha256'] and
            t['source_protocol_sha256']==p['baseline_metadata_sha256']['protocol.json'], 'Test feature lineage')
    require(t['protocol_sha256']==protocol_sha and t['exporter_sha256']==p['feature_export']['exporter_sha256'] and
            t['source_code_sha256']==p['test_feature_source_code_sha256'], 'Test exporter/source identity')
    features={(x['class_name'],x['image_id'],x['condition']):x for x in t['images']}
    expected=[(c,i,d) for c in CLASSES for i in sorted(manifest['classes'][c]['test']) for d in CONDITIONS]
    require(len(t['images'])==len(features)==3840 and set(features)==set(expected), 'Test feature metadata cohort')
    for r in features.values():
        require(r['role']=='test' and r['source_image_file_sha256']==p['source_image_sha256'][r['image_id']], 'Test role/RGB identity')
        digest(r['H']['sha256'])
    require(len(receipt['feature_sha256'])==4140 and all(receipt['feature_sha256'].get(path)==value
            for path,value in fit_feature_seals.items()), 'Prediction did not seal every fit/test feature')
    remaining=collections.Counter(value for path,value in receipt['feature_sha256'].items() if path not in fit_feature_seals)
    require(remaining==collections.Counter(r['H']['sha256'] for r in features.values()), 'Prediction test feature seals differ from bundle')
    decisions=iter(lines(Path(prediction_root)/'decisions.jsonl.gz'))
    matches=iter(lines(Path(prediction_root)/'matches.jsonl.gz')); next_match=next(matches,None)
    compact={}; match_count=0
    for g in expected:
        rows=list(itertools.islice(decisions,12)); require(len(rows)==12 and all(group_key(r)==g for r in rows), 'Decision query ordering/coverage')
        if prepared is not None:
            for row in rows:
                original=prepared[(row['class_name'],row['seed'],row['condition'],row['image_id'])]
                require(row['witness']==original['witness'] and row['HF_map_sha256']==original['HF_map_sha256'],
                        'Prediction changed prepared HF witnesses/map')
        supports={a:{} for a in NEW_ARMS}
        union=set(tuple(c) for r in rows if r['witness']['eligible'] for c in r['witness']['cells'])
        while next_match is not None and group_key(next_match)==g:
            m=next_match; require(m['feature_file_sha256']==features[g]['H']['sha256'], 'Match feature identity')
            a=m['arm']; c=tuple(m['cell']); require(a in NEW_ARMS and c in union and c not in supports[a], 'Unexpected/duplicate match')
            supports[a][c]=match_support(m,thresholds[g[0]]['arms'][a],set(manifest['classes'][g[0]]['normal_fit']),source_groups,perms[g[0]])
            match_count+=1; next_match=next(matches,None)
        require(all(set(v)==union for v in supports.values()), 'Missing witness match evidence')
        compact.update(check_decision_group(rows,base,supports,features[g]['H']['sha256']))
    require(next(decisions,None) is None and next_match is None and match_count==receipt['match_records'], 'Extra/missing sealed records')
    require(len(compact)==11520 and set(compact)==set(base), 'Observation coverage')
    return dict(protocol=p,receipt=receipt,receipt_sha256=sha(Path(prediction_root)/'receipt.json'),
                observations=compact,baseline=base,raw_map_file_sha256=raw_hashes,
                GT_free_seal_verified=True,match_records_verified=match_count)


def legacy_after_seal(repo_root, sealed):
    require(sealed.get('GT_free_seal_verified') is True, 'GT reader called before complete seal validation')
    protocol,verified,ext=legacy.verify_inputs(Path(repo_root))
    require(protocol['source']['root_score_receipt_sha256']==sealed['protocol']['baseline_metadata_sha256']['score_receipt.json'], 'GT sidecar baseline source changed')
    observations=legacy.load_observations(Path(repo_root),protocol,ext)
    require(set(observations)==set(sealed['observations']), 'GT/decision observation identity')
    for k,r in observations.items():
        d=sealed['observations'][k]
        require(r['baseline'] is d['baseline'] and r['baseline']==sealed['baseline'][k]['G_HF'], 'Legacy HF decision mismatch')
        require(r['pixel_positive']==bool(d['positive_pixels']), 'Legacy HF pixel-support mismatch')
        r['predictions']=d['predictions']
        r['positive_pixels']=d['positive_pixels']
        r['witness_eligible']=d['witness_eligible'];r['witness_reason']=d['witness_reason']
    failures,_,_,_=legacy.prior_diagnosis(Path(repo_root),protocol,observations)
    selected={legacy.key(r) for r in failures}; originals={r['image'] for r in failures}
    require(len(selected)==242 and len(originals)==64, 'Frozen failure cohort changed')
    return observations,selected,originals,verified


SUM_FIELDS=('TP','FP','FN','TN','small_images','small_image_TP','only_small_images','only_small_TP',
            'small_components','gated_small_hits','gated_small_coverage_sum','all_components','gated_all_hits','gated_all_coverage_sum',
            'pixel_background_count','pixel_foreground_count','raw_pixel_FP','gated_pixel_FP','raw_pixel_TP','gated_pixel_TP')


def binary_pixel_counts(rows, arm):
    """Disjoint sealed GT components plus full-mask count suffice; no new maps."""
    total = dict.fromkeys(('pixel_background_count','pixel_foreground_count','raw_pixel_FP',
                          'gated_pixel_FP','raw_pixel_TP','gated_pixel_TP'), 0)
    for r in rows:
        foreground = sum(c['area'] for c in r['components'])
        true_pixels = sum(c['hits']['HF'] for c in r['components'])
        positive = r['positive_pixels']; background = 448**2 - foreground
        require(type(positive) is int and 0 <= true_pixels <= foreground <= 448**2 and
                true_pixels <= positive <= true_pixels + background, 'Inconsistent binary pixel counts')
        false_pixels = positive - true_pixels; gate = int(r['predictions'][arm])
        for name, value in dict(pixel_background_count=background,pixel_foreground_count=foreground,
                raw_pixel_FP=false_pixels,gated_pixel_FP=gate*false_pixels,
                raw_pixel_TP=true_pixels,gated_pixel_TP=gate*true_pixels).items():
            total[name] += value
    den = total['pixel_background_count']
    return dict(total,raw_background_pixel_fpr=total['raw_pixel_FP']/den if den else None,
                gated_background_pixel_fpr=total['gated_pixel_FP']/den if den else None)


def summaries(cells,conditions=CONDITIONS):
    output=[]
    for scope in ('all4',)+tuple(conditions):
        for arm in ARMS:
            rr=[r for r in cells if r['method']==arm and (scope=='all4' or r['condition']==scope)]
            require(rr and all(r['fpr'] is not None and r['recall'] is not None for r in rr), 'Undefined primary metric cell')
            total={f:sum(r[f] for r in rr) for f in SUM_FIELDS}
            def ratio(num,den): return total[num]/total[den] if total[den] else None
            output.append(dict(scope=scope,method=arm,cells=len(rr),**total,
                macro_fpr=statistics.mean(r['fpr'] for r in rr),macro_recall=statistics.mean(r['recall'] for r in rr),
                small_image_recall=ratio('small_image_TP','small_images'),only_small_image_recall=ratio('only_small_TP','only_small_images'),
                gated_small_hit_rate=ratio('gated_small_hits','small_components'),
                gated_small_mean_coverage=ratio('gated_small_coverage_sum','small_components'),
                raw_background_pixel_fpr=ratio('raw_pixel_FP','pixel_background_count'),
                gated_background_pixel_fpr=ratio('gated_pixel_FP','pixel_background_count')))
    return output


def evaluate_counts(observations,prior242,prior64,conditions=CONDITIONS):
    by_cell=collections.defaultdict(list); changes=[]; losses=[]; cross=collections.defaultdict(list)
    for k,r in sorted(observations.items()):
        by_cell[k[:3]].append(r); stats=legacy.component_stats(r['components']); base=r['predictions']['HF']
        require(base==r['baseline'], 'HF prediction changed during join')
        memberships={'all':True,'prior242':k in prior242,'prior64_all_observations':r['image'] in prior64,'all_small':stats['has_small']}
        for arm in NEW_ARMS:
            pred=r['predictions'][arm]; require(not pred or base, 'New alarm introduced')
            revoked=base and not pred
            entry=dict(class_name=k[0],seed=k[1],condition=k[2],image=k[3],arm=arm,label=r['label'],
                       baseline_prediction=int(base),prediction=int(pred),revoked=int(revoked),
                       new_FN=int(revoked and r['label']==1),FP_removed=int(revoked and r['label']==0),
                       has_small=int(stats['has_small']),only_small=int(stats['only_small']),
                       new_small_FN=int(revoked and bool(r['label']) and stats['has_small']),
                       pixel_positive=int(r['pixel_positive']),stratum=r['stratum'],
                       witness_eligible=r.get('witness_eligible'),witness_reason=r.get('witness_reason'),
                       lost_small_hits=int(revoked)*stats['small_hits'],
                       lost_small_coverage_sum=int(revoked)*stats['small_coverage_sum'],
                       prior242=int(k in prior242),prior64=int(r['image'] in prior64))
            changes.append(entry)
            for cohort,member in memberships.items():
                if member: cross[arm,cohort].append(entry)
            if revoked:
                for c in r['components']:
                    if c['small'] and c['hits']['HF']>0:
                        losses.append(dict(class_name=k[0],seed=k[1],condition=k[2],image=k[3],arm=arm,
                            component_id=c['component_id'],area=c['area'],baseline_hit_pixels=c['hits']['HF'],
                            candidate_hit_pixels=0,coverage_lost=c['hits']['HF']/c['area'],prior242=int(k in prior242),prior64=int(r['image'] in prior64)))
    cells=[]
    for (cls,seed,condition),rr in sorted(by_cell.items()):
        for arm in ARMS:
            eligible=sum(bool(r.get('witness_eligible')) for r in rr)
            revoked=sum(r['predictions']['HF'] and not r['predictions'][arm] for r in rr)
            cells.append(dict(class_name=cls,seed=seed,condition=condition,method=arm,
                              witness_eligible_observations=eligible,
                              all_witnesses_supported_observations=revoked if arm!='HF' else None,
                              all_witnesses_supported_fraction=revoked/eligible if arm!='HF' and eligible else None,
                              witness_reason_counts=dict(collections.Counter(r.get('witness_reason','synthetic_unspecified') for r in rr)),
                              **binary_pixel_counts(rr,arm),
                              **legacy.binary_metrics(rr,[r['predictions'][arm] for r in rr])))
    summary=summaries(cells,conditions); ss={(r['scope'],r['method']):r for r in summary}; gates={}
    for arm in NEW_ARMS:
        rr=[r for r in changes if r['arm']==arm]
        checks=dict(total_FP_strictly_reduced=ss['all4',arm]['FP']<ss['all4','HF']['FP'],
            each_condition_macro_FPR_nonincrease=all(ss[c,arm]['macro_fpr']<=ss[c,'HF']['macro_fpr']+1e-12 for c in conditions),
            each_condition_macro_recall_nondecrease=all(ss[c,arm]['macro_recall']>=ss[c,'HF']['macro_recall']-1e-12 for c in conditions),
            zero_new_any_small_FN=not any(r['new_small_FN'] for r in rr),
            zero_lost_original_small_component_hits=not any(r['lost_small_hits'] for r in rr),
            small_component_coverage_nondecrease=not any(r['lost_small_coverage_sum']>0 for r in rr))
        gates[arm]=dict(status='POINT_SCREEN_PASS' if all(checks.values()) else 'NO_GO',checks=checks,
            new_FN=sum(r['new_FN'] for r in rr),new_small_FN=sum(r['new_small_FN'] for r in rr),
            FP_removed=sum(r['FP_removed'] for r in rr),lost_small_hits=sum(r['lost_small_hits'] for r in rr),
            lost_small_coverage_sum=sum(r['lost_small_coverage_sum'] for r in rr))
    cohorts=[]
    for arm in NEW_ARMS:
        for cohort in ('all','prior242','prior64_all_observations','all_small'):
            rr=cross[arm,cohort]
            cohorts.append(dict(arm=arm,cohort=cohort,observations=len(rr),unique_images=len({r['image'] for r in rr}),
                revoked=sum(r['revoked'] for r in rr),revoked_unique_images=len({r['image'] for r in rr if r['revoked']}),
                new_FN=sum(r['new_FN'] for r in rr),new_FN_unique_images=len({r['image'] for r in rr if r['new_FN']}),
                new_small_FN=sum(r['new_small_FN'] for r in rr),new_small_FN_unique_images=len({r['image'] for r in rr if r['new_small_FN']}),
                FP_removed=sum(r['FP_removed'] for r in rr),FP_removed_unique_images=len({r['image'] for r in rr if r['FP_removed']}),
                lost_small_hits=sum(r['lost_small_hits'] for r in rr)))
    return dict(cells=cells,summary=summary,changes=changes,lost_small_components=losses,cohorts=cohorts,gates=gates)


def bootstrap(observations,classes=CLASSES,conditions=CONDITIONS):
    """Reuse frozen baseline intervals; primary controls use the identical draws."""
    plan=dict(bootstrap=dict(draws=2000,seed=20261023),scope=dict(classes=list(classes),conditions=list(conditions)))
    output=[]
    for arm in NEW_ARMS:
        rows={k:dict(r,baseline=r['predictions']['HF'],candidate=r['predictions'][arm]) for k,r in observations.items()}
        output.extend(dict(x,comparison=arm+' minus HF',confidence=.95) for x in legacy.bootstrap_intervals(rows,plan))
    ids=collections.defaultdict(set); stat={}
    for r in observations.values():
        ids[r['class_name'],r['label']].add(r['image'])
        if r['label']==0:
            item=stat.setdefault((r['class_name'],r['image']),[0,0,0])
            item[0]+=int(r['predictions'][PRIMARY])-int(r['predictions']['CenterNormal'])
            item[1]+=int(r['predictions'][PRIMARY])-int(r['predictions']['ShuffledPair']);item[2]+=1
    ids={k:sorted(v) for k,v in ids.items()}; rng=random.Random(20261023); samples=[[],[]]
    for _ in range(2000):
        weights={s:collections.Counter(rng.choices(ids[s],k=len(ids[s]))) for s in sorted(ids)}
        numerator={c:[0,0] for c in classes};denominator={c:0 for c in classes}
        for (cls,image),(da,db,n) in stat.items():
            weight=weights[cls,0].get(image,0)
            numerator[cls][0]+=weight*da;numerator[cls][1]+=weight*db;denominator[cls]+=weight*n
        for i in (0,1): samples[i].append(statistics.mean(numerator[c][i]/denominator[c] for c in classes))
    for i,control in enumerate(('CenterNormal','ShuffledPair')):
        output.append(dict(comparison=PRIMARY+' minus '+control,scope='all4',metric='macro_fpr_delta',
            confidence=.975,draws=2000,lower=legacy.quantile(samples[i],.0125),upper=legacy.quantile(samples[i],.9875),
            unit='fraction',resampling_unit='original image; class/label stratified; shared seed/condition weights',
            multiplicity='two primary contrasts, Bonferroni nominal family alpha .05'))
    return output


def mechanism_status(result,intervals,conditions=CONDITIONS):
    if intervals is None: return dict(status='NOT_ASSESSED_CI_STAGE_REQUIRED',bootstrap_status='NOT_RUN')
    ss={(r['scope'],r['method']):r for r in result['summary']}
    checks={}
    for control in ('CenterNormal','ShuffledPair'):
        rr=[r for r in intervals if r['comparison']==PRIMARY+' minus '+control and r['scope']=='all4' and r['metric']=='macro_fpr_delta']
        require(len(rr)==1 and rr[0]['confidence']==.975,'Missing primary interval')
        checks[control]=dict(CI_upper_below_zero=rr[0]['upper']<0,
            every_condition_nonpositive=all(ss[c,PRIMARY]['macro_fpr']<=ss[c,control]['macro_fpr']+1e-12 for c in conditions),
            no_more_new_FN=result['gates'][PRIMARY]['new_FN']<=result['gates'][control]['new_FN'])
    passes=result['gates'][PRIMARY]['status']=='POINT_SCREEN_PASS' and all(all(x.values()) for x in checks.values())
    return dict(status='DEVELOPMENT_PARETO_SCREEN_PASS' if passes else 'INCONCLUSIVE_MECHANISM_NOT_ESTABLISHED',
                comparisons=checks,bootstrap_status='COMPUTED',generalization='NOT_ASSESSED')


def evaluate(args):
    start=time.monotonic()
    require(not args.output.exists(),'Never overwrite evaluation output')
    amendment_path, amendment_sha = getattr(args, 'source_amendment', None), getattr(args, 'source_amendment_sha256', None)
    sealed=authenticate_predictions(args.protocol,args.protocol_sha256,args.predictions,args.fit_root,args.test_bundle,args.baseline_root,
                                    amendment_path, amendment_sha)
    # No GT-reader call can precede successful completion of the entire seal.
    if args.check_seal:
        args.output.mkdir(parents=True)
        legacy.write_json(args.output/'receipt.json',dict(status='GT_FREE_PREDICTION_SEAL_VERIFIED',protocol_sha256=args.protocol_sha256,
            prediction_receipt_sha256=sealed['receipt_sha256'],decisions_verified=46080,GT_read=False,
            raw_hf_maps_recomputed=False,method_evaluated=False, evaluator_amendment_sha256=amendment_sha))
        return
    observations,prior242,prior64,verified=legacy_after_seal(args.repo_root,sealed)
    result=evaluate_counts(observations,prior242,prior64)
    require(len(result['cells'])==288 and len(result['summary'])==20,'Full evaluation coverage')
    old=legacy.read_csv(Path(args.repo_root)/legacy.OLD/'results/cells.csv')
    old_hf={(r['class_name'],int(r['seed']),r['condition']):r for r in old if r['method']=='HiFusion'}
    require(len(old_hf)==72,'Old HF metric coverage')
    for r in result['cells']:
        if r['method']=='HF':
            for field,value in old_hf[r['class_name'],r['seed'],r['condition']].items():
                if field not in r or field in ('class_name','seed','condition','method'): continue
                if value=='': require(r[field] is None,'HF replay undefined denominator '+field)
                else: legacy.close(r[field],float(value),'HF replay '+field)
    intervals=bootstrap(observations) if args.bootstrap else None
    mechanism=mechanism_status(result,intervals)
    args.output.mkdir(parents=True)
    for filename,rows in [('cells.csv',result['cells']),('summary.csv',result['summary']),('paired_changes.csv.gz',result['changes']),
                          ('lost_small_components.csv.gz',result['lost_small_components']),('cohort_intersections.csv',result['cohorts'])]:
        fields=('class_name seed condition image arm component_id area baseline_hit_pixels candidate_hit_pixels coverage_lost prior242 prior64').split() if filename=='lost_small_components.csv.gz' else None
        legacy.write_csv(args.output/filename,rows,fields=fields)
    legacy.write_json(args.output/'gates.json',result['gates'])
    legacy.write_json(args.output/'mechanism.json',mechanism)
    if intervals is not None: legacy.write_json(args.output/'bootstrap.json',intervals)
    legacy.write_json(args.output/'receipt.json',dict(status='EVALUATED_POST_SEAL',protocol_sha256=args.protocol_sha256,
        evaluator_sha256=sha(__file__), evaluator_amendment_sha256=amendment_sha,
        legacy_reader_sha256=sha(legacy.__file__),prediction_receipt_sha256=sealed['receipt_sha256'],
        prediction_artifacts_sha256=sealed['receipt']['artifacts'],decisions_verified=46080,observations=11520,
        export_receipt_chain_replayed_by_evaluator=False,
        export_lineage='Producer verified the full chain; exact execution profile with receipt pins is retained as a hashed prediction artifact.',
        cells=288,summary_rows=20,old_HF_cells_reproduced=72,prior_failure_observations=242,prior_failure_unique_images=64,
        sidecar_sha256=verified,GT_read_after_complete_prediction_seal=True,raw_hf_maps_recomputed=False,
        raw_map_identity='Pinned producer/source-map seals, unchanged hash per observation across four arms, unchanged original readouts/component statistics; no fresh raw-map byte traversal.',
        continuous_metrics='New arms AUROC/AP NOT_DEFINED; original continuous HF maps/scores unchanged.',
        bootstrap_status='COMPUTED' if args.bootstrap else 'NOT_RUN',mechanism=mechanism['status'],
        primary_point_screen=result['gates'][PRIMARY],new_model_predictions=0,new_encoder_forwards=0,new_gpu_jobs=0,
        artifacts={p.name:sha(p) for p in args.output.iterdir() if p.is_file()},seconds=time.monotonic()-start))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('protocol','predictions','fit-root','test-bundle','baseline-root','repo-root','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--protocol-sha256',required=True)
    p.add_argument('--source-amendment',type=Path)
    p.add_argument('--source-amendment-sha256')
    mode=p.add_mutually_exclusive_group(required=True);mode.add_argument('--check-seal',action='store_true');mode.add_argument('--run',action='store_true')
    p.add_argument('--bootstrap',action='store_true')
    args=p.parse_args();require(not args.bootstrap or args.run,'--bootstrap requires explicit --run')
    evaluate(args)


if __name__=='__main__': main()
