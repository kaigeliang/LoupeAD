#!/usr/bin/env python3
"""Independent normal-view replay and paired-response necessity-check consumer.

No producer imports. Geometry, RGB edits, input normalization, encoder replay,
normal-derived correspondence labels, fit/screen heads and scoring are rebuilt.
This is an exposed-normal source-identity proxy, never an anomaly benchmark.
"""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback
import warnings

import numpy as np

CLASSES = ('candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'pipe_fryum')
SITES = ((10, 10), (10, 21), (21, 10), (21, 21))
PROBES = ('contrast', 'rotate')
THIN = ('d00', 'd11', 'nq', 'nr', 'norm_gap', 'rgb_gap')
HEADS = {'Bthin': THIN, 'P': THIN+('S',), 'Bfull': THIN+('d10', 'd01')}
SCALARS = ('multiview', 'static', 'norm_gap')
RANK_TOL = 1e-10


def need(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def ahash(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def save(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def table(path, rows):
    need(bool(rows), 'Empty table: '+str(path))
    with Path(path).open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def selections(course):
    rows = course['samples']
    need(len({r['image'] for r in rows}) == len(rows), 'Duplicate course identity')
    result = []
    for cls in CLASSES:
        candidates = sorted([r for r in rows if r['class_name'] == cls and r['role'] == 'train' and r['label'] == 0],
                            key=lambda r: (hashlib.sha256(r['image'].encode()).hexdigest(), r['image']))
        need(len(candidates) >= 8, 'Insufficient normal sources')
        for rank, row in enumerate(candidates[:8]):
            name = row['image']
            need(row['mask'] is None and '/Normal/' in name and '/Anomaly/' not in name, 'Non-normal source')
            need(not Path(name).is_absolute() and '..' not in Path(name).parts, 'Unsafe source path')
            result.append(dict(key=hashlib.sha256(name.encode()).hexdigest()[:20], image=name, class_name=cls,
                               source_role='train', role='fit' if rank < 4 else 'screen', normal_selection_rank=rank,
                               label=0, mask=None))
    return result


def locations(view):
    return list(SITES) if view == 'x' else [(31-col, row) for row, col in SITES]


def rotate(a):
    return np.ascontiguousarray(a.transpose(1, 0, 2)[::-1])


def rebuild_views(original):
    need(original.shape == (448, 448, 3) and original.dtype == np.uint8, 'Original RGB schema')
    transformed = np.rint(rotate(original).astype(np.float64)*.8+16).astype(np.uint8)
    bases = {'x': original, 'g': transformed}
    values, means = [], np.empty((2, 4, 3), np.float64)
    for vi, view in enumerate(('x', 'g')):
        for slot, (y, x) in enumerate(locations(view)):
            means[vi, slot] = bases[view][y*14:(y+1)*14, x*14:(x+1)*14].astype(np.float64).sum(axis=(0, 1))/196.
    recipes = [(view, 'none', -1) for view in ('x', 'g')]
    recipes += [(view, probe, slot) for view in ('x', 'g') for slot in range(4) for probe in PROBES]
    for index, (view, probe, slot) in enumerate(recipes):
        base = bases[view]; rgb = base.copy(); box = None
        if slot >= 0:
            y, x = locations(view)[slot]; box = [14*y, 14*x, 14*(y+1), 14*(x+1)]
            y0, x0, y1, x1 = box; patch = base[y0:y1, x0:x1]
            if probe == 'contrast':
                mean = patch.astype(np.float64).sum(axis=(0, 1))/196.
                replacement = np.rint((patch.astype(np.float64)+mean[None, None, :])*.5).astype(np.uint8)
            else:
                replacement = rotate(patch)
            rgb[y0:y1, x0:x1] = replacement
        delta = rgb.astype(np.int64)-base.astype(np.int64)
        mask = np.any(delta != 0, axis=-1); outside = mask.copy()
        if box is not None:
            outside[box[0]:box[2], box[1]:box[3]] = False
        need(not outside.any(), 'Outside-patch mutation')
        record = dict(index=index, view_id=view+'__base' if slot < 0 else view+'__s'+str(slot)+'_'+probe,
                      view=view, probe=probe, slot=slot, rgb448_sha256=ahash(rgb), patch_yx_yx=box,
                      delta_squared_sum_uint8=int(np.sum(delta*delta)), changed_pixels=int(mask.sum()),
                      outside_patch_exact=True, rgb_min=int(rgb.min()), rgb_max=int(rgb.max()),
                      token_indices=[32*y+x for y, x in locations(view)])
        values.append((record, rgb))
    return values, means


def unit(raw):
    value = raw.astype(np.float64)
    length = np.linalg.norm(value, axis=-1, keepdims=True)
    need(np.isfinite(value).all() and (length > 0).all(), 'Zero/non-finite feature')
    return value/length


def pair_values(q0, q1, r0, r1, qr, rr):
    sq = lambda x: float(np.dot(x, x))
    u, v = q1-q0, r1-r0
    values = dict(d00=sq(q0-r0), d11=sq(q1-r1), d10=sq(q1-r0), d01=sq(q0-r1),
                  nq=sq(u), nr=sq(v), S=sq(u-v), cross_dot=float(np.dot(u, v)),
                  rgb_gap=float(np.linalg.norm((qr-rr)/255.)))
    values['norm_gap'] = abs(values['nq']-values['nr'])
    values['S_reconstructed'] = values['nq']+values['nr']+values['d11']+values['d00']-values['d10']-values['d01']
    need(abs(values['S']-values['S_reconstructed']) <= 1e-10, 'Full cross-view algebra identity')
    return values


def pairs(samples, features, means):
    rows = []
    for role in ('fit', 'screen'):
        for cls in CLASSES:
            group = [s for s in samples if s['role'] == role and s['class_name'] == cls]
            need(len(group) == 4, 'Four-source class/role block required')
            for q in group:
                qf = unit(features[q['key']])
                for r in group:
                    rf = unit(features[r['key']])
                    for slot in range(4):
                        for pi, probe in enumerate(PROBES):
                            qi, ri = 2+2*slot+pi, 10+2*slot+pi
                            metric = pair_values(qf[0, slot], qf[qi, slot], rf[1, slot], rf[ri, slot],
                                                 means[q['key']][0, slot], means[r['key']][1, slot])
                            row = dict(role=role, class_name=cls, query_image=q['image'], reference_image=r['image'],
                                       query_key=q['key'], reference_key=r['key'], site_index=slot, probe=probe,
                                       same_source=int(q['image'] == r['image']), **metric)
                            row.update(score_static=-metric['d00'], score_multiview=-(metric['d00']+metric['d11'])/2,
                                       score_norm_gap=-metric['norm_gap'], score_query_norm=-metric['nq'],
                                       score_reference_norm=-metric['nr'], score_S=-metric['S'], score_S_reconstructed=-metric['S_reconstructed'])
                            rows.append(row)
    need(len(rows) == 1536 and sum(r['same_source'] for r in rows) == 384, 'Pair denominator')
    return rows


def fit_heads(rows):
    from sklearn.linear_model import LogisticRegression
    from sklearn.exceptions import ConvergenceWarning
    fitted = {}
    train = [r for r in rows if r['role'] == 'fit']; y = np.array([r['same_source'] for r in train])
    per_image = Counter(r['query_image'] for r in train)
    weights = np.array([len(train)/(len(per_image)*per_image[r['query_image']]) for r in train])
    for name, columns in HEADS.items():
        x = np.array([[r[k] for k in columns] for r in train], np.float64)
        mean, sd = x.mean(axis=0), x.std(axis=0); sd[sd == 0] = 1.
        model = LogisticRegression(C=1., solver='lbfgs', max_iter=1000, tol=1e-9, class_weight='balanced', random_state=17)
        with warnings.catch_warnings():
            warnings.simplefilter('error', ConvergenceWarning)
            model.fit((x-mean)/sd, y, sample_weight=weights)
        all_x = np.array([[r[k] for k in columns] for r in rows], np.float64)
        scores = model.decision_function((all_x-mean)/sd)
        for row, score in zip(rows, scores):
            row['score_'+name] = float(score)
        fitted[name] = dict(columns=list(columns), mean=mean.tolist(), scale=sd.tolist(),
                            coef=model.coef_.tolist(), intercept=model.intercept_.tolist(), classes=model.classes_.tolist(),
                            n_iter=model.n_iter_.tolist(), fit_rows=len(train), fit_source_images=len(per_image),
                            sample_weight_min=float(weights.min()), sample_weight_max=float(weights.max()),
                            sklearn_parameters=dict(C=1., penalty='l2', solver='lbfgs', max_iter=1000, tol=1e-9, class_weight='balanced', random_state=17),
                            supervision='normal-derived same-source correspondence labels; not anomaly labels')
    return fitted


def ranking(delta):
    return 1. if delta > RANK_TOL else 0. if delta < -RANK_TOL else .5


def comparisons(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row['role'], row['class_name'], row['query_image'], row['site_index'], row['probe'])].append(row)
    names = ('static', 'multiview', 'norm_gap', 'query_norm', 'reference_norm', 'S', 'S_reconstructed', *HEADS)
    result = []
    for identity, group in grouped.items():
        pos = [r for r in group if r['same_source'] == 1]
        neg = [r for r in group if r['same_source'] == 0]
        need(len(pos) == 1 and len(neg) == 3, 'Invalid source-identity comparison')
        positive = pos[0]
        for negative in neg:
            row = dict(role=identity[0], class_name=identity[1], query_image=identity[2], site_index=identity[3], probe=identity[4],
                       reference_image=negative['reference_image'])
            for name in names:
                row['rank_'+name] = ranking(positive['score_'+name]-negative['score_'+name])
            need(row['rank_S'] == row['rank_S_reconstructed'], 'Algebra reconstruction changed pairwise rank')
            result.append(row)
    need(len(result) == 1152, 'Comparison denominator')
    return result


def aggregate(rows, metric):
    image_values = defaultdict(list); labels = {}
    for row in rows:
        image_values[row['query_image']].append(row[metric]); labels[row['query_image']] = row['class_name']
    per_image = {key: float(np.mean(value)) for key, value in image_values.items()}
    by_class = defaultdict(list)
    for key, value in per_image.items(): by_class[labels[key]].append(value)
    per_class = {key: float(np.mean(value)) for key, value in by_class.items()}
    return dict(macro=float(np.mean(list(per_class.values()))) if per_class else None, per_class=per_class,
                per_image=per_image, source_images=len(per_image), comparisons=len(rows))


def matched_support(rows, comparison_rows):
    covars = ('d00', 'rgb_gap', 'nq', 'nr')
    fit = np.array([[r[k] for k in covars] for r in rows if r['role'] == 'fit'], np.float64)
    scale = fit.std(axis=0)
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row['role'], row['class_name'], row['query_image'], row['site_index'], row['probe'])].append(row)
    selected, coverage = [], []
    for identity, group in grouped.items():
        pos = next(r for r in group if r['same_source'])
        candidates = []
        for neg in (r for r in group if not r['same_source']):
            delta = np.abs(np.array([neg[k]-pos[k] for k in covars]))
            nonzero = scale > 0
            standard = np.zeros(4, np.float64)
            standard[nonzero] = delta[nonzero]/scale[nonzero]
            if np.all(delta[~nonzero] <= 1e-12) and np.all(standard[nonzero] <= .5):
                candidates.append((float(np.dot(standard, standard)), neg['reference_image']))
        candidates.sort()
        selected_reference = candidates[0][1] if candidates else None
        coverage.append(dict(role=identity[0], class_name=identity[1], query_image=identity[2], site_index=identity[3], probe=identity[4],
                             admissible_negatives=len(candidates), matched=int(bool(candidates)), selected_reference=selected_reference,
                             standardized_squared_distance=candidates[0][0] if candidates else None))
        if candidates:
            selected.extend(r for r in comparison_rows if (r['role'], r['class_name'], r['query_image'], r['site_index'], r['probe']) == identity
                            and r['reference_image'] == selected_reference)
    return selected, coverage, dict(covariates=list(covars), fit_population_sd=scale.tolist(), max_per_coordinate_scaled_gap=.5,
                                   zero_sd_absolute_tolerance=1e-12, selection='minimum standardized squared L2; lexical reference-image tie')


def class_bootstrap_delta(rows, left, right):
    altered = [dict(r, delta=r['rank_'+left]-r['rank_'+right]) for r in rows]
    agg = aggregate(altered, 'delta')
    if set(agg['per_class']) != set(CLASSES):
        return dict(**agg, ci95=None, resamples=0)
    values = np.array([agg['per_class'][c] for c in CLASSES], np.float64)
    indexes = np.array(list(itertools.product(range(6), repeat=6)))
    means = values[indexes].mean(axis=1)
    ci = np.quantile(means, [.025, .975], method='linear').tolist()
    return dict(**agg, ci95=ci, resamples=len(means))


def evaluate(rows):
    fitted = fit_heads(rows)
    comps = comparisons(rows); fit = [r for r in comps if r['role'] == 'fit']; screen = [r for r in comps if r['role'] == 'screen']
    scalar_fit = {name: aggregate(fit, 'rank_'+name)['macro'] for name in SCALARS}
    best_scalar = max(SCALARS, key=lambda name: scalar_fit[name])
    matched, coverage, matching = matched_support(rows, comps)
    hard = [r for r in matched if r['role'] == 'screen']
    eligible_images = {r['query_image'] for r in hard}; eligible_classes = {r['class_name'] for r in hard}
    support_ok = len(eligible_images) >= 12 and eligible_classes == set(CLASSES)
    controls = ['Bthin', 'Bfull', best_scalar]
    deltas = {control: class_bootstrap_delta(screen, 'P', control) for control in controls}
    probes = {probe: {control: class_bootstrap_delta([r for r in screen if r['probe'] == probe], 'P', control)
                      for control in controls} for probe in PROBES}
    hard_deltas = {control: class_bootstrap_delta(hard, 'P', control) for control in controls}
    static_perfect = all(r['rank_static'] == 1 for r in screen)
    gain_ok = all(d['macro'] > .02 and d['ci95'][0] > 0 for d in deltas.values())
    probe_ok = all(d['macro'] > 0 for values in probes.values() for d in values.values())
    hard_ok = support_ok and all(d['macro'] is not None and d['macro'] > 0 for d in hard_deltas.values())
    if static_perfect:
        decision = 'INCONCLUSIVE_STOP_NO_HEADROOM'
    elif not support_ok:
        decision = 'INCONCLUSIVE_STOP_INSUFFICIENT_COMPARABLE_SUPPORT'
    elif gain_ok and probe_ok and hard_ok:
        decision = 'QUALIFIED_FIXED_READOUT_FOR_REAL_SCREEN'
    else:
        decision = 'NO_ADDED_VALUE_ON_NORMAL_PROXY'
    ranking_results = {role: {name: aggregate([r for r in comps if r['role'] == role], 'rank_'+name)
                              for name in ('static', 'multiview', 'norm_gap', 'query_norm', 'reference_norm', 'S', 'S_reconstructed', *HEADS)}
                       for role in ('fit', 'screen')}
    summary = dict(status='COMPLETE', decision=decision, primary_candidate='P', fixed_controls=controls,
                   fit_selected_scalar=best_scalar, fit_scalar_ranks=scalar_fit, best_scalar_tie_order=list(SCALARS),
                   pair_rows=len(rows), comparison_rows=len(comps), screen_source_images=24, screen_classes=6,
                   rankings=ranking_results, primary_deltas=deltas, per_probe_deltas=probes, matched_deltas=hard_deltas,
                   matching=matching, matched_screen_images=len(eligible_images), matched_screen_classes=sorted(eligible_classes),
                   matched_screen_comparisons=len(hard), gates=dict(static_perfect=static_perfect, comparable_support=support_ok,
                                                                   full_gain_and_ci=gain_ok, both_probe_gain=probe_ok, matched_positive_gain=hard_ok),
                   maximum_algebra_absolute_error=max(abs(r['S']-r['S_reconstructed']) for r in rows),
                   reconstructed_score_ranking_exact=True, paired_rank_deadband=RANK_TOL,
                   bootstrap='Exact 6^6 class-resampling percentile interval; descriptive six-class diagnostic, not final inference.',
                   normal_correspondence_heads_fitted=3, encoder_training_updates=0, anomaly_images_read=0, masks_read=0,
                   scientific_scope='Known same-source correspondence under a fixed rotation/photometric view versus different-source same-class pairs. Negatives are normal source-identity mismatches, not anomalies.',
                   limitations=['Selected normal train images are previously exposed development; this fit/screen split is source-disjoint only within this check.',
                                'A fitted correspondence head is normal-derived supervision and must not be called training-free.',
                                'Different-source normal background or content may be semantically equivalent; the known source-identity negative is not a certified invalid normal match.',
                                'S lies in the full cross-view distance and one-sided norm span; head differences can arise from parameterization/regularization.',
                                'Qualification does not establish external normal correspondence, real defect utility, a false-alarm guarantee, novelty or CVPR GO.',
                                'Fixed sites may lie on background; no favorable sites or edit strengths were selected from results.'])
    return summary, fitted, comps, coverage


def normalized_tensor(rgb):
    import torch
    value = torch.from_numpy(np.moveaxis(rgb, -1, 0).copy()).to(torch.float32)/255.
    mean = torch.tensor([.485, .456, .406], dtype=torch.float32)[:, None, None]
    std = torch.tensor([.229, .224, .225], dtype=torch.float32)[:, None, None]
    return (value-mean)/std


def audit(args):
    started = time.monotonic()
    p, manifest, pf, bundle = (read(x) for x in (args.protocol, args.manifest, args.preflight, args.bundle))
    need(p['status'] == 'FROZEN_BEFORE_EXECUTION' and bundle['status'] == 'PASS', 'Unsealed protocol/bundle')
    need(sha(__file__) == p['auditor_source_sha256'], 'Auditor source not frozen')
    need(sha(args.source_root/'scripts/research/probe_paired_response.py') == p['producer_source_sha256'] == bundle['producer_source_sha256'], 'Producer source not frozen')
    need(manifest['counts'] == pf['counts'] == bundle['counts'] and all(p['counts'][k] == v for k, v in manifest['counts'].items()), 'Count contract')
    need(manifest['status'] == 'NORMAL_INPUTS_PREFLIGHT_COMPLETE' and pf['status'] == 'CPU_PREFLIGHT_COMPLETE', 'Preflight status')
    need(pf['model_forwards'] == 0 and pf['anomaly_images_read'] == pf['masks_read'] == 0, 'Preflight scope')
    need(pf['producer_source_sha256'] == p['producer_source_sha256'] and pf['manifest_sha256'] == p['manifest_sha256'], 'Preflight source binding')
    need(p['dataset']['classes'] == list(CLASSES) and p['views']['sites_yx'] == [list(v) for v in SITES], 'Dataset/slot protocol')
    need(p['views']['probes'] == list(PROBES) and p['views']['base_views'] == ['x', 'g'], 'View/probe protocol')
    need(p['heads']['Bthin'] == list(THIN) and all(p['heads'][k] == list(v) for k, v in HEADS.items()), 'Head covariates protocol')
    need(p['numerical']['rank_deadband'] == RANK_TOL and p['numerical']['algebra_atol'] == 1e-10 and p['numerical']['zero_SD_equality_atol'] == 1e-12, 'Ranking numerical protocol')
    need(p['evaluation']['bootstrap_replicates'] == 46656, 'Bootstrap protocol')
    expected_fit = dict(estimator='sklearn LogisticRegression', C=1., penalty='l2', solver='lbfgs', class_weight='balanced', max_iter=1000, tol=1e-9, random_state=17)
    need(all(p['heads']['fit'][k] == v for k, v in expected_fit.items()), 'Head fitting protocol')
    bindings = {'protocol': (args.protocol, sha(args.protocol)), 'manifest': (args.manifest, p['manifest_sha256']),
                'preflight': (args.preflight, p['preflight_sha256']),
                'course_manifest': (args.source_root/'research/outputs/course_p1p2/manifest.json', p['course_manifest_sha256']),
                'source_snapshots': (args.source_root/'research/course/source_snapshots.json', p['source_snapshots_sha256']),
                'materialization': (args.project_root/'data/visa_course/materialization.json', p['materialization_sha256']),
                'weights': (args.project_root/'weights/dinov2_vits14_pretrain.pth', p['weights_sha256'])}
    for name, (path, expected) in bindings.items():
        need(sha(path) == expected, 'Input binding: '+name)
        if name in ('protocol', 'manifest', 'preflight'): need(bundle[name+'_sha256'] == expected, 'Bundle binding: '+name)
    need(manifest['course_manifest_sha256'] == p['course_manifest_sha256'] and manifest['materialization_sha256'] == p['materialization_sha256'], 'Manifest source binding')
    need(bundle['configuration'] == manifest['configuration'], 'View configuration binding')
    configuration = manifest['configuration']
    expected_configuration = dict(classes=list(CLASSES), image_side=448, grid=[32, 32], patch_side=14, source_sites_yx=[list(v) for v in SITES], view_sites_yx={v: [list(s) for s in locations(v)] for v in ('x', 'g')}, views_per_image=18)
    need(all(configuration[k] == v for k, v in expected_configuration.items()), 'View configuration geometry')
    source_checks = {}
    for relative, h in p['original_source_sha256'].items():
        path = args.project_root/relative; need(sha(path) == h, 'Original source changed'); source_checks[str(path)] = h
    for package, entry in read(bindings['source_snapshots'][0]).items():
        if package in ('AnomalyDINO', 'dinov2'):
            for relative, h in entry['files'].items():
                if relative.endswith('.py'):
                    path = args.project_root/'third_party'/package/relative
                    need(sha(path) == h, 'Third party source changed'); source_checks[str(path)] = h
    receipts_path = args.bundle.parent/'input_hashes.json'; need(sha(receipts_path) == bundle['input_hashes_sha256'], 'Input receipt hash')
    receipts = read(receipts_path)
    need(receipts['anomaly_images_read'] == receipts['masks_read'] == 0, 'Producer image scope')
    file_receipts = {r['path']: r['sha256'] for r in receipts['files']}
    need(len(file_receipts) == len(receipts['files']), 'Duplicate receipt source')
    for path, h in [*bindings.values(), *((Path(path), h) for path, h in source_checks.items())]:
        need(file_receipts[str(path)] == h, 'Receipt membership')
    samples = selections(read(bindings['course_manifest'][0]))
    need(len(samples) == 48 and len({r['image'] for r in samples}) == 48, 'Source denominator')
    need({r['image'] for r in samples if r['role'] == 'fit'}.isdisjoint({r['image'] for r in samples if r['role'] == 'screen'}), 'Fit/screen source overlap')
    originals = {r['path']: r for r in read(bindings['materialization'][0])['files']}
    manifest_samples = {r['key']: r for r in manifest['samples']}; produced = {r['key']: r for r in bundle['samples']}
    need(len(manifest_samples) == len(produced) == 48 and set(manifest_samples) == set(produced) == {r['key'] for r in samples}, 'Bundle selection')
    need(p['numerical']['feature_atol'] == 2e-5 and p['numerical']['tf32'] is False, 'Numerical contract')
    need(bundle['forward_images'] == 864 and bundle['normal_images_read'] == 48 and bundle['anomaly_images_read'] == bundle['masks_read'] == bundle['training_updates'] == 0, 'Producer scope/count')
    need(bundle['elapsed_seconds'] <= p['budget']['max_wall_seconds_per_stage'] and bundle['gpu_peak_allocated_bytes'] <= p['budget']['max_gpu_bytes'], 'Producer resource cap')
    os.environ['XFORMERS_DISABLED'] = '1'; os.environ['PYTHONDONTWRITEBYTECODE'] = '1'; sys.dont_write_bytecode = True
    import torch
    from PIL import Image
    import PIL
    import sklearn
    device = torch.device(args.device)
    need(str(device) == 'cuda:0' and torch.cuda.is_available(), 'Declared CUDA backend')
    torch.set_num_threads(1); torch.manual_seed(17)
    torch.set_float32_matmul_precision('highest'); torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False; torch.backends.cudnn.benchmark = False
    torch.cuda.set_per_process_memory_fraction(min(1., p['budget']['max_gpu_bytes']/torch.cuda.get_device_properties(device).total_memory), device)
    torch.cuda.reset_peak_memory_stats(device)
    sys.path[:0] = [str(args.project_root/'scripts/p1'), str(args.project_root/'third_party/dinov2'), str(args.project_root/'third_party/AnomalyDINO')]
    from run_diagnostic import load_frozen_model
    wrapper = load_frozen_model(str(device), {'smaller_edge': 448})
    count = 0; checks = []; features = {}; means = {}; input_hashes = set()

    def budget():
        need(time.monotonic()-started <= p['budget']['max_wall_seconds_per_stage'], 'Auditor wall cap')
        need(count <= p['budget']['auditor_max_forward_images'], 'Auditor forward cap')
        need(torch.cuda.max_memory_allocated(device) <= p['budget']['max_gpu_bytes'], 'Auditor GPU cap')
        need(sum(x.stat().st_size for x in args.out.rglob('*') if x.is_file()) <= p['budget']['max_output_bytes_per_stage'], 'Auditor output cap')

    with torch.inference_mode():
        for selected in samples:
            key = selected['key']; m, b = manifest_samples[key], produced[key]
            need(all(m[k] == v for k, v in selected.items()), 'Manifest selected identity')
            need(all(b[k] == selected[k] for k in ('key', 'image', 'class_name', 'role')), 'Produced selected identity')
            path = args.project_root/'data/visa_course/raw'/selected['image']; h = sha(path); input_hashes.add(h)
            need(h == m['image_sha256'] == b['image_sha256'] == originals[selected['image']]['sha256'], 'Normal image binding')
            need(path.stat().st_size == m['image_bytes'] == originals[selected['image']]['bytes'], 'Normal image size')
            image = Image.open(path).convert('RGB')
            need(list(image.size) == m['native_size_wh'], 'Native image geometry')
            rgb = np.array(image.resize((448, 448), Image.Resampling.BILINEAR))
            need(ahash(rgb) == m['rgb448_sha256'], 'Resized RGB hash')
            views, rebuilt_means = rebuild_views(rgb)
            records = [v[0] for v in views]
            need(records == m['views'] == b['views'], 'Independent view reconstruction')
            need(rebuilt_means.tolist() == m['base_patch_rgb_mean'], 'Independent patch means')
            relative = Path(b['npz']); need(not relative.is_absolute() and '..' not in relative.parts, 'Unsafe NPZ path')
            archive_path = args.bundle.parent/relative; need(sha(archive_path) == b['npz_sha256'], 'NPZ binding')
            with np.load(archive_path, allow_pickle=False) as archive:
                need(set(archive.files) == {'features', 'base_patch_rgb_mean', 'source_sites_yx', 'view_token_indices'}, 'NPZ schema')
                saved = archive['features']; mu = archive['base_patch_rgb_mean']
                need(saved.shape == (18, 4, 384) and saved.dtype == np.float32 and np.isfinite(saved).all(), 'Feature schema')
                need(ahash(saved) == b['features_sha256'], 'Feature raw hash')
                need(np.array_equal(mu, rebuilt_means) and mu.dtype == np.float64, 'Saved patch means')
                need(np.array_equal(archive['source_sites_yx'], np.array(SITES, np.int64)), 'Saved source slots')
                need(np.array_equal(archive['view_token_indices'], np.array([r['token_indices'] for r in records], np.int64)), 'Saved view slots')
            maxabs = 0.
            for record, view_rgb in views:
                budget(); need(count < p['budget']['auditor_max_forward_images'], 'Remaining replay budget')
                count += 1
                fresh = wrapper.extract_features(normalized_tensor(view_rgb))
                need(fresh.shape == (1024, 384) and fresh.dtype == np.float32, 'Fresh feature schema')
                delta = float(np.max(np.abs(fresh[record['token_indices']].astype(np.float64)-saved[record['index']].astype(np.float64))))
                need(np.isfinite(delta) and delta <= p['numerical']['feature_atol'], 'Fresh encoder replay mismatch')
                maxabs = max(maxabs, delta)
            features[key], means[key] = saved, mu
            checks.append(dict(key=key, image=selected['image'], npz_sha256=b['npz_sha256'], rgb_views_rebuilt=18,
                               reencoded_views=18, feature_maxabs=maxabs, rgb_and_geometry_exact=True))
            budget()
    need(len(input_hashes) == 48 and count == 864, 'Final unique input/replay denominator')
    expected_normal_receipts = [dict(image=s['image'], image_path=str(args.project_root/'data/visa_course/raw'/s['image']), image_sha256=manifest_samples[s['key']]['image_sha256'], image_bytes=manifest_samples[s['key']]['image_bytes'], role=s['role']) for s in samples]
    need(receipts['normal_images'] == expected_normal_receipts, 'Normal input receipt scope')
    rows = pairs(samples, features, means)
    summary, heads, comps, coverage = evaluate(rows)
    summary.update(utc=datetime.now(timezone.utc).isoformat(), protocol_sha256=sha(args.protocol),
                   bundle_sha256=sha(args.bundle), auditor_source_sha256=sha(__file__))
    for name, values in [('pair_scores.csv', rows), ('pairwise_comparisons.csv', comps), ('matching_coverage.csv', coverage)]:
        table(args.out/name, values)
    save(args.out/'fitted_heads.json', heads)
    save(args.out/'summary.json', summary)
    budget()
    return dict(status='PASS', utc=datetime.now(timezone.utc).isoformat(), protocol_sha256=sha(args.protocol),
                bundle_sha256=sha(args.bundle), producer_source_sha256=p['producer_source_sha256'], auditor_source_sha256=sha(__file__),
                manifest_sha256=sha(args.manifest), preflight_sha256=sha(args.preflight),
                output_sha256={f.name: sha(f) for f in args.out.iterdir() if f.is_file()},
                source_images=48, model_forwards=count, normal_images_read=48, anomaly_images_read=0, masks_read=0,
                encoder_training_updates=0, normal_correspondence_heads_fitted=3, original_source_files_verified=len(source_checks),
                fresh_replay_checks=checks, maximum_feature_absolute_error=max(c['feature_maxabs'] for c in checks),
                rgb_geometry_mean_reconstruction_exact=True, maximum_algebra_absolute_error=summary['maximum_algebra_absolute_error'],
                csv_rows=dict(pair_scores=1536, pairwise_comparisons=1152, matching_coverage=384),
                decision=summary['decision'], elapsed_seconds=time.monotonic()-started,
                gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                versions=dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__, cuda=torch.version.cuda,
                              pillow=PIL.__version__, sklearn=sklearn.__version__),
                independence=['Same-AI independent implementation; not human validation.',
                              'No producer imports; independent normal selection, rotation, RGB edits, input tensor and full fresh encoder replay.',
                              'The original frozen model loader and PIL/Torch primitives are deliberately shared.',
                              'First independent consumer fits normal-derived correspondence heads and computes all protocol readouts.'])


def self_test():
    rng = np.random.default_rng(17)
    raw = rng.integers(0, 256, (448, 448, 3), dtype=np.uint8)
    before = raw.copy(); views, means = rebuild_views(raw)
    need(np.array_equal(raw, before) and len(views) == 18 and means.shape == (2, 4, 3), 'View fixture')
    for record, rgb in views:
        need(ahash(rgb) == record['rgb448_sha256'], 'RGB hash fixture')
    for _ in range(12):
        f = unit(rng.normal(size=(4, 12)).astype(np.float32))
        vals = pair_values(*f, np.zeros(3), np.ones(3))
        need(abs(vals['S']-(vals['nq']+vals['nr']-2*vals['cross_dot'])) < 1e-10, 'Pair algebra fixture')
    need(ranking(0) == .5 and ranking(1e-11) == .5 and ranking(1e-9) == 1 and ranking(-1e-9) == 0, 'Tie ranking fixture')
    toy = [dict(query_image=c+str(i), class_name=c, rank_P=1., rank_Bthin=0.) for c in CLASSES for i in range(2)]
    boot = class_bootstrap_delta(toy, 'P', 'Bthin')
    need(boot['ci95'] == [1., 1.] and boot['resamples'] == 46656 and boot['macro'] == 1., 'Exact cluster bootstrap fixture')
    synthetic_samples, synthetic_features, synthetic_means = [], {}, {}
    for role in ('fit', 'screen'):
        for cls in CLASSES:
            for i in range(4):
                key = role+'_'+cls+'_'+str(i)
                synthetic_samples.append(dict(key=key, image=key, class_name=cls, role=role))
                synthetic_features[key] = rng.normal(size=(18, 4, 384)).astype(np.float32)
                synthetic_means[key] = rng.uniform(0, 255, (2, 4, 3))
    synthetic_rows = pairs(synthetic_samples, synthetic_features, synthetic_means)
    summary, heads, comp, coverage = evaluate(synthetic_rows)
    need(len(synthetic_rows) == 1536 and len(comp) == 1152 and len(coverage) == 384, 'Full scorer fixture counts')
    need(set(heads) == set(HEADS) and all(h['fit_rows'] == 768 and h['fit_source_images'] == 24 for h in heads.values()), 'Fit-only head fixture')
    need(summary['fit_selected_scalar'] in SCALARS and summary['matched_screen_images'] <= 24, 'Control/coverage fixture')
    need(all(r['rank_query_norm'] == .5 for r in comp), 'Query-only response is constant within query comparisons')
    return dict(status='PASS', scientific_images_opened=0, model_forwards=0,
                checks=['immutable original', '18 independent RGB views', 'four mapped slot means', 'exact RGB hashes',
                        'four-cross-view algebra', 'one-sided/cross-term decomposition', 'rank deadband', 'exact class bootstrap', 'complete 1536-pair/1152-comparison scorer', 'fit-only correspondence heads', 'conditional-support coverage', 'query-only rank negative control'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('protocol', 'manifest', 'preflight', 'bundle', 'source-root', 'project-root', 'out'):
        parser.add_argument('--'+name, type=Path)
    parser.add_argument('--device', default='cuda:0'); parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test()))
    else:
        need(all(getattr(args, k) is not None for k in ('protocol', 'manifest', 'preflight', 'bundle', 'source_root', 'project_root', 'out')), 'Missing audit inputs')
        out = args.out.resolve()
        for source in (args.source_root, args.project_root, args.protocol.parent, args.manifest.parent, args.preflight.parent, args.bundle.parent):
            root = source.resolve()
            need(out != root and out not in root.parents and root not in out.parents, 'Output overlaps protected source/input')
        need(not out.exists(), 'Refusing existing output directory'); out.mkdir(parents=True, exist_ok=False)
        try:
            result = audit(args); result['self_test'] = self_test()
            save(out/'audit.json', result)
            print(json.dumps({k: result[k] for k in ('status', 'decision', 'model_forwards', 'maximum_feature_absolute_error', 'maximum_algebra_absolute_error', 'elapsed_seconds', 'gpu_peak_allocated_bytes')}))
        except Exception as error:
            save(out/'failure.json', dict(status='FAILED', auditor_source_sha256=sha(__file__), exception=repr(error), traceback=traceback.format_exc()))
            raise
