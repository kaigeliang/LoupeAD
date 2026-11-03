#!/usr/bin/env python3
"""Independent cached-feature and image-pair audit of the sealed match signals.

No producer/evaluator imports and no encoder. Uses the declared FP32 CUDA GEMM
shape and reduction primitives, but independently constructs LOO identities,
column order statistics, paired neighbor coordinates, and image-pair AUROC.
The --self-test path uses synthetic arrays only. Outputs are exclusive-create.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import time
import traceback

import numpy as np

SCOPES = ('TARGET458', 'ALL_WINNERS')
SIGNALS = ('excess_loo_occupancy', 'reverse_midrank', 'ring_contradiction', 'ring_mean')


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def bound_npz(bundle, entry):
    base = Path(bundle).resolve().parent
    path = (base / entry['npz']).resolve()
    need(base in path.parents, 'NPZ escapes bundle directory')
    need(sha(path) == entry['npz_sha256'], 'NPZ digest differs: ' + str(path))
    return path


class Compare:
    def __init__(self):
        self.counts, self.errors = Counter(), Counter()

    def eq(self, actual, expected, context):
        scope = context.split('/')[0]
        if isinstance(expected, dict):
            need(isinstance(actual, dict) and set(actual) == set(expected), context + ': keys')
            for key, value in expected.items():
                self.eq(actual[key], value, context + '/' + str(key))
            return
        if isinstance(expected, list):
            need(isinstance(actual, list) and len(actual) == len(expected), context + ': list')
            for i, value in enumerate(expected):
                self.eq(actual[i], value, context + '/' + str(i))
            return
        if expected is None:
            need(actual is None or actual == '', context + ': expected NA')
        elif isinstance(expected, (bool, np.bool_)):
            need(actual is bool(expected) or actual == str(bool(expected)), context + ': boolean')
        elif isinstance(expected, (int, np.integer)):
            need(not isinstance(actual, (bool, np.bool_)), context + ': bool count')
            parsed = int(actual)
            need(parsed == expected and (isinstance(actual, str) or actual == parsed), context + ': integer')
        elif isinstance(expected, (float, np.floating)):
            error = abs(float(actual) - float(expected))
            self.errors[scope] = max(self.errors[scope], error)
            need(math.isfinite(float(actual)) and error <= 1e-12, context + f': error {error}')
        else:
            need(actual == expected, context + ': value')
        self.counts[scope] += 1

    def array(self, actual, expected, context):
        scope = context.split('/')[0]
        need(actual.shape == expected.shape and actual.dtype == expected.dtype, context + ': shape/dtype')
        if np.issubdtype(expected.dtype, np.floating):
            need(np.array_equal(np.isnan(actual), np.isnan(expected)), context + ': NA support')
            finite = ~np.isnan(expected)
            need(np.isfinite(actual[finite]).all() and np.isfinite(expected[finite]).all(), context + ': infinity')
            error = float(np.max(np.abs(actual[finite].astype(float)-expected[finite].astype(float)), initial=0))
            self.errors[scope] = max(self.errors[scope], error)
            need(error <= 1e-12, context + f': error {error}')
        else:
            need(np.array_equal(actual, expected), context + ': values')
        self.counts[scope] += actual.size


def stable_winner(distances, indices):
    """Stable sorting exposes the first and second original-reference identities."""
    order = np.argsort(distances, axis=0, kind='stable')
    ref = order[0].astype(np.int64)
    q = np.arange(distances.shape[1])
    return distances[ref, q], ref, indices[ref, q], order


def count_pairs(refs, tokens, nrefs, width):
    result = np.zeros((nrefs, width), np.int64)
    np.add.at(result, (np.asarray(refs).ravel(), np.asarray(tokens).ravel()), 1)
    return result


def leave_one_counts(distances, indices, width):
    _, first, _, order = stable_winner(distances, indices)
    q = np.arange(distances.shape[1])
    # Removing any nonwinning reference leaves the winner unchanged. Removing
    # the winner exposes the second stable reference, including exact ties.
    refs = np.stack([np.where(first == removed, order[1], first)
                     for removed in range(len(distances))]).astype(np.int64)
    need(not np.any(refs == np.arange(len(distances))[:, None]), 'LOO retained excluded image')
    tokens = indices[refs, q[None, :]]
    return count_pairs(refs, tokens, len(distances), width)


def occupancy(query_counts, normal_counts, refs, tokens):
    # Both denominators are exactly 7169 and cancel. math.log is independent
    # of the producer's two NumPy logarithms of normalized counts.
    return np.array([math.log(int(query_counts[r, t])+.5)-math.log(int(normal_counts[r, t])+.5)
                     for r, t in zip(refs, tokens)], np.float64)


def column_ranks(similarity, positions, tokens):
    """CPU order statistics of distinct columns; exact FP32 ties include self."""
    unique, inverse = np.unique(tokens, return_inverse=True)
    columns = similarity[:, unique.tolist()].cpu().numpy()
    ordered = np.sort(columns, axis=0, kind='stable')
    result = np.empty(len(positions), np.float64)
    for i, (position, col) in enumerate(zip(positions, inverse)):
        own = columns[position, col]
        left = int(np.searchsorted(ordered[:, col], own, side='left'))
        right = int(np.searchsorted(ordered[:, col], own, side='right'))
        need(right > left, 'Self missing from its own column')
        result[i] = ((len(columns)-right) + (right-left-1)/2)/(len(columns)-1)
    return result


def neighbors(similarity, positions, tokens, d1, grid=32):
    """Enumerate paired coordinates and forbid crossing a rotation block."""
    import torch
    offsets = [(r, c) for r in (-1, 0, 1) for c in (-1, 0, 1) if (r, c) != (0, 0)]
    support = np.zeros(len(positions), np.uint8)
    qrows, rrows, full = [], [], []
    for j, (q, t) in enumerate(zip(positions, tokens)):
        qr, qc = divmod(int(q), grid)
        block, local = divmod(int(t), grid*grid)
        rr, rc = divmod(local, grid)
        pairs = []
        for dr, dc in offsets:
            if all(0 <= value < grid for value in (qr+dr, qc+dc, rr+dr, rc+dc)):
                pairs.append(((qr+dr)*grid+qc+dc, block*grid*grid+(rr+dr)*grid+rc+dc))
        support[j] = len(pairs)
        if len(pairs) == 8:
            full.append(j); qrows.append([p[0] for p in pairs]); rrows.append([p[1] for p in pairs])
    mean = np.full(len(positions), np.nan, np.float32)
    if full:
        qidx = torch.tensor(qrows, dtype=torch.long, device=similarity.device)
        ridx = torch.tensor(rrows, dtype=torch.long, device=similarity.device)
        # Same declared FP32 arithmetic primitive; coordinate construction and
        # support above are independent. Float64 summation would change ULPs.
        mean[full] = torch.clamp(1-similarity[qidx, ridx], min=0).mean(1).cpu().numpy()
    return {'ring_support': support, 'ring_valid': support == 8,
            'ring_mean': mean, 'ring_contradiction': mean-np.asarray(d1, np.float32)}


def matrix(query, bank, budget):
    import torch
    blocks = []
    for start in range(0, len(query), 512):
        blocks.append(torch.mm(query[start:start+512], bank.transpose(0, 1)))
        budget()
    return torch.cat(blocks)


def normal_reference_counts(banks, canonical, budget):
    refs, tokens, distances = [], [], []
    for omitted, query in enumerate(canonical):
        members = [r for r in range(len(banks)) if r != omitted]
        values, identities = [], []
        for r in members:
            sim = matrix(query, banks[r], budget)
            peak, where = sim.max(1)
            values.append((1-peak).clamp_min(0).cpu().numpy())
            identities.append(where.cpu().numpy())
            del sim
        d, r, t, _ = stable_winner(np.stack(values), np.stack(identities))
        r = np.asarray(members, np.int64)[r]
        need(not np.any(r == omitted), 'Normal source image self-match')
        refs.append(r); tokens.append(t); distances.append(d)
    refs, tokens = np.stack(refs), np.stack(tokens)
    return dict(normal_counts=count_pairs(refs, tokens, len(banks), len(banks[0])),
                loo_reference_indices=refs, loo_token_indices=tokens,
                loo_distances=np.stack(distances))


def query_arrays(query, banks, old, old_ids, keep, normal_counts, budget):
    d1, refs, tokens, _ = stable_winner(old, old_ids)
    counts = leave_one_counts(old, old_ids, len(banks[0]))
    result = dict(d1=d1, keep=keep, winner_reference_indices=refs,
                  winner_token_indices=tokens, query_loo_counts=counts,
                  excess_loo_occupancy=occupancy(counts, normal_counts, refs, tokens),
                  reverse_midrank=np.empty(len(query), np.float64),
                  ring_valid=np.zeros(len(query), bool), ring_support=np.zeros(len(query), np.uint8),
                  ring_mean=np.full(len(query), np.nan, np.float32),
                  ring_contradiction=np.full(len(query), np.nan, np.float32))
    fresh_d, fresh_t = [], []
    for r, bank in enumerate(banks):
        sim = matrix(query, bank, budget)
        value, where = sim.max(1)
        fresh_d.append((1-value).clamp_min(0).cpu().numpy())
        fresh_t.append(where.cpu().numpy())
        selected = np.flatnonzero(refs == r)
        if len(selected):
            result['reverse_midrank'][selected] = column_ranks(sim, selected, tokens[selected])
            for name, array in neighbors(sim, selected, tokens[selected], d1[selected]).items():
                result[name][selected] = array
        del sim
        budget()
    fd, fr, ft, _ = stable_winner(np.stack(fresh_d), np.stack(fresh_t))
    return result, dict(distance_maxabs=float(np.max(np.abs(fd.astype(float)-d1))),
                        winner_reference_indices_exact=bool(np.array_equal(fr, refs)),
                        winner_token_indices_exact=bool(np.array_equal(ft, tokens)))


def image_pair_auc(positive, negative):
    """Average explicit image-pair U-statistics, using sorted negative tokens."""
    if not positive or not negative:
        return None
    ordered = [np.sort(np.asarray(v, np.float64), kind='stable') for v in negative]
    values = []
    for p in positive:
        p = np.asarray(p, np.float64)
        need(len(p) > 0 and np.isfinite(p).all(), 'Bad positive AUC image')
        for n in ordered:
            need(len(n) > 0 and np.isfinite(n).all(), 'Bad negative AUC image')
            credit2 = np.searchsorted(n, p, side='left') + np.searchsorted(n, p, side='right')
            values.append(int(np.sum(credit2, dtype=np.int64))/(2*len(p)*len(n)))
    return math.fsum(values)/(len(positive)*len(negative))


def fractions(values):
    pooled = sorted(float(x) for array in values for x in array)
    if not pooled:
        a = b = c = None
    else:
        need(all(math.isfinite(x) and 0 < x <= 1 for x in pooled), 'Invalid fraction summary')
        a, c = pooled[0], pooled[-1]
        n = len(pooled)
        b = pooled[n//2] if n % 2 else math.fsum(pooled[n//2-1:n//2+1])/2
    return dict(positive_gt_fraction_min=a, positive_gt_fraction_median=b, positive_gt_fraction_max=c)


def coverage_for(case, arrays, fraction, ref, token):
    fraction = np.asarray(fraction, np.float64).ravel()
    need(fraction.shape == (1024,) and np.isfinite(fraction).all(), 'GT fraction geometry/finite')
    need(np.all((fraction >= 0) & (fraction <= 1)), 'GT fraction outside [0,1] without amendment')
    need(type(case['label']) is int and case['label'] in (0, 1), 'Invalid label')
    need(bool(fraction.any()) == bool(case['label']), 'GT support and label differ')
    keep = arrays['keep'].ravel()
    masks = [keep & (arrays['winner_reference_indices'] == ref) & (arrays['winner_token_indices'] == token), keep]
    rows, items = [], []
    for scope, mask in zip(SCOPES, masks):
        candidate = mask & (fraction > 0) if case['label'] else mask.copy()
        for name in SIGNALS:
            valid = np.isfinite(arrays[name])
            if name in SIGNALS[2:]:
                valid &= arrays['ring_valid']
            chosen = candidate & valid
            positive = fraction[chosen] if case['label'] else np.empty(0)
            row = {key: case[key] for key in ('key', 'image', 'class_name', 'seed', 'label')}
            row.update(scope=scope, signal=name, source_tokens=1024, kept_tokens=int(np.count_nonzero(keep)),
                       scope_matching_tokens=int(np.count_nonzero(mask)), class_candidate_tokens=int(np.count_nonzero(candidate)),
                       valid_scope_tokens=int(np.count_nonzero(mask & valid)), invalid_scope_tokens=int(np.count_nonzero(mask & ~valid)),
                       invalid_class_candidate_tokens=int(np.count_nonzero(candidate & ~valid)),
                       positive_tokens=int(np.count_nonzero(chosen)) if case['label'] else 0,
                       negative_tokens=0 if case['label'] else int(np.count_nonzero(chosen)),
                       excluded_anomaly_non_gt_tokens=int(np.count_nonzero(mask & (fraction == 0))) if case['label'] else 0,
                       zero_scope_matches=not bool(mask.any()), zero_class_candidates=not bool(candidate.any()),
                       zero_valid_class_support=not bool(chosen.any()), contributes_auc_class=bool(chosen.any()),
                       positive_gt_fraction_summary='pooled_tokens_within_this_image', **fractions([positive]))
            rows.append(row)
            items.append(dict(key=case['key'], label=case['label'], scope=scope, signal=name,
                              scores=arrays[name][chosen].astype(float), d1=arrays['d1'][chosen].astype(float), fraction=positive))
    return rows, items


def bounded_fraction(raw, amendment):
    raw = np.asarray(raw, np.float64)
    need(np.isfinite(raw).all() and np.all(raw >= 0), 'Negative/nonfinite raw GT fraction')
    record = dict(raw_min=float(raw.min()), raw_max=float(raw.max()),
                  below_zero=int(np.count_nonzero(raw < 0)), above_one=int(np.count_nonzero(raw > 1)))
    if amendment is None:
        need(np.all(raw <= 1), 'Raw GT fraction above one without explicit amendment')
        corrected = raw.copy()
    else:
        epsilon = amendment['gt_fraction_upper_tolerance']
        need(epsilon == float(np.finfo(np.float32).eps), 'Unexpected GT representation bound')
        need(np.all(raw <= 1+epsilon), 'GT fraction exceeds bounded representation repair')
        corrected = np.minimum(raw, 1.)
    need(np.array_equal(raw > 0, corrected > 0), 'GT positive support changed')
    record['positive_support_unchanged'] = True
    return corrected, record


def metrics_for(cases, coverage, observations):
    result = []
    for scope in SCOPES:
        for name in SIGNALS:
            records = [r for r in coverage if r['scope'] == scope and r['signal'] == name]
            items = [r for r in observations if r['scope'] == scope and r['signal'] == name]
            pos = [r for r in items if r['label'] == 1 and len(r['scores'])]
            neg = [r for r in items if r['label'] == 0 and len(r['scores'])]
            auc = image_pair_auc([r['scores'] for r in pos], [r['scores'] for r in neg])
            baseline = image_pair_auc([r['d1'] for r in pos], [r['d1'] for r in neg])
            if pos and neg:
                status = 'DEFINED'
            elif pos:
                status = 'NO_NEGATIVE_SUPPORT'
            elif neg:
                status = 'NO_POSITIVE_SUPPORT'
            else:
                status = 'NO_POSITIVE_OR_NEGATIVE_SUPPORT'
            row = dict(scope=scope, role='primary' if scope == SCOPES[0] else 'auxiliary', signal=name,
                       direction='higher_is_more_suspicious', auc_status=status, source_images=len(cases),
                       source_anomalous_images=sum(c['label'] for c in cases), source_normal_images=sum(1-c['label'] for c in cases),
                       contributing_positive_images=len(pos), contributing_negative_images=len(neg),
                       positive_tokens=sum(len(r['scores']) for r in pos), negative_tokens=sum(len(r['scores']) for r in neg),
                       auroc_image_equal=auc, d1_auroc_same_support=baseline, auroc_minus_d1=None if auc is None else auc-baseline,
                       weighting='uniform_image_then_uniform_valid_token_within_each_class',
                       positive_gt_fraction_summary='pooled_valid_positive_tokens_not_image_weighted',
                       **fractions([r['fraction'] for r in pos]))
            for label, prefix in ((1, 'anomalous'), (0, 'normal')):
                group = [r for r in records if r['label'] == label]
                for field, source in [('images_zero_scope_matches', 'zero_scope_matches'),
                                      ('images_zero_class_candidates', 'zero_class_candidates'),
                                      ('images_zero_valid_support', 'zero_valid_class_support'),
                                      ('invalid_candidate_tokens', 'invalid_class_candidate_tokens')]:
                    row[prefix+'_'+field] = sum(r[source] for r in group)
            result.append(row)
    return result


def check_csv(path, rows, keys, comparison, scope):
    with Path(path).open(newline='') as stream:
        saved = list(csv.DictReader(stream))
    index = {tuple(r[k] for k in keys): r for r in saved}
    wanted = {tuple(str(r[k]) for k in keys): r for r in rows}
    need(len(index) == len(saved) and len(wanted) == len(rows) and set(index) == set(wanted), scope + ': identities')
    for key, row in wanted.items():
        comparison.eq(index[key], row, scope+'/'+str(key))
    return len(rows)


def audit(args):
    import torch
    import torch.nn.functional as F
    started = time.monotonic()
    p, parent, fm, phase_a, bundle = [read(path) for path in
                                    (args.protocol, args.parent_bundle, args.feature_manifest, args.phase_a_audit, args.signal_bundle)]
    compare = Compare()
    audit_amendment = read(args.audit_amendment) if args.audit_amendment else None
    if audit_amendment:
        need(audit_amendment['kind'] == 'evaluate_verified_saved_signal_scalars', 'Unsupported audit amendment')
        compare.eq(audit_amendment['amended_auditor_sha256'], sha(__file__), 'audit_amendment/source')
        compare.eq(audit_amendment['comparison_atol'], 1e-12, 'audit_amendment/tolerance')
        compare.eq(audit_amendment['modified_scientific_inputs'], False, 'audit_amendment/inputs')
        for key in ('previous_audit_source', 'previous_failure_receipt', 'diagnosis'):
            record = audit_amendment[key]
            compare.eq(sha(record['path']), record['sha256'], 'audit_amendment/'+key)
        previous = read(audit_amendment['previous_failure_receipt']['path'])
        diagnosis = read(audit_amendment['diagnosis']['path'])
        compare.eq(previous['status'], 'FAILED', 'audit_amendment/previous_status')
        compare.eq(diagnosis['first_audit_failure_sha256'], audit_amendment['previous_failure_receipt']['sha256'], 'audit_amendment/diagnostic_failure')
        compare.eq(diagnosis['first_audit_source_sha256'], audit_amendment['previous_audit_source']['sha256'], 'audit_amendment/diagnostic_source')
    producer = args.source_root/'scripts/research/extract_match_signals.py'
    original_evaluator = args.source_root/'scripts/research/evaluate_match_signals.py'
    evaluator = args.evaluator_source or original_evaluator
    need(sha(producer) == p['source_sha256'], 'Producer source SHA differs')
    need(sha(original_evaluator) == p['evaluation']['source_sha256'], 'Original evaluator source SHA differs')
    amendment = read(args.evaluation_amendment) if args.evaluation_amendment else None
    if amendment is None:
        need(sha(evaluator) == sha(original_evaluator), 'Unbound amended evaluator')
    else:
        fixed = dict(schema_version=1, kind='gt_fraction_upper_rounding', original_protocol_sha256=sha(args.protocol),
                     original_evaluator_sha256=sha(original_evaluator), amended_evaluator_sha256=sha(evaluator),
                     producer_sha256=sha(producer), signal_bundle_sha256=sha(args.signal_bundle),
                     parent_bundle_sha256=sha(args.parent_bundle), gt_fraction_upper_tolerance=float(np.finfo(np.float32).eps),
                     operation='clip_upper_to_one', reject_negative=True, require_positive_support_unchanged=True)
        for key, value in fixed.items():
            compare.eq(amendment[key], value, 'amendment/'+key)
    need(p['status'] == 'FROZEN_BEFORE_EXECUTION' and p['gate']['verified_before_execution'] is True, 'Protocol not frozen/gated')
    need(sha(args.parent_bundle) == p['bundle_sha256'] == p['evaluation']['parent_bundle_sha256'], 'Parent hash')
    need(sha(args.feature_manifest) == p['feature_manifest_sha256'], 'Feature manifest hash')
    need(sha(args.phase_a_audit) == p['phase_a_audit_sha256'], 'Phase A audit hash')
    need(parent['status'] == phase_a['status'] == bundle['status'] == 'PASS', 'Input status')
    compare.eq(phase_a['protocol_sha256'], p['phase_a_protocol_sha256'], 'binding/phase_a_protocol')
    compare.eq(phase_a['parent_bundle_sha256'], p['bundle_sha256'], 'binding/phase_a_parent')
    compare.eq(phase_a['feature_manifest_sha256'], p['feature_manifest_sha256'], 'binding/phase_a_features')
    compare.eq(phase_a['recomputed_summary']['stage_B_gate'], 'QUALIFIED_PENDING_INDEPENDENT_AUDIT', 'binding/gate')
    for key, value in dict(source_sha256=sha(producer), protocol_sha256=sha(args.protocol),
                           parent_bundle_sha256=sha(args.parent_bundle), feature_manifest_sha256=sha(args.feature_manifest),
                           phase_a_audit_sha256=sha(args.phase_a_audit)).items():
        compare.eq(bundle[key], value, 'binding/'+key)
    keys = p['case_keys']; lookup = {c['key']: c for c in parent['cases']}
    need(len(lookup) == len(parent['cases']) and len(set(keys)) == len(keys), 'Duplicate cases')
    cases = [lookup[k] for k in keys]
    need([c['key'] for c in bundle['cases']] == keys, 'Signal case order')
    cfg = p['evaluation']
    compare.eq(len(cases), cfg['cases'], 'binding/case_count')
    need(len({c['image'] for c in cases}) == len(cases), 'Repeated original image')
    compare.eq(sum(c['label'] for c in cases), cfg['anomalous'], 'binding/anomalous')
    compare.eq(sum(1-c['label'] for c in cases), cfg['normal'], 'binding/normal')
    compare.eq(list(SCOPES), cfg['scopes'], 'binding/scopes'); compare.eq(list(SIGNALS), cfg['signals'], 'binding/signals')
    need(p['target_reference_index'] == 5 and p['focal_token_id'] == 458, 'Target identity')
    refs, angles = cases[0]['references'], p['angles']
    need(angles == list(range(0, 360, 45)) and len(refs) == len(set(refs)) == 8, 'Reference/angle identities')
    need(all(c['references'] == refs and c['angles'] == angles for c in cases), 'Case reference mismatch')
    features = {(r['image'], r['angle']): r for r in fm['features']}
    required = {(c['image'], 0) for c in cases} | {(r, a) for r in refs for a in angles}
    need(len(features) == len(fm['features']) and set(features) == required, 'Feature views differ')
    inputs = read(args.signal_bundle.parent/'input_hashes.json')
    compare.eq(sha(args.signal_bundle.parent/'input_hashes.json'), bundle['input_hashes_sha256'], 'binding/input_hashes')
    feature_hashes, case_hashes = [], []
    for identity, record in sorted(features.items()):
        path = Path(record['path'])
        need(path.is_absolute() and sha(path) == record['sha256'], 'Feature hash: '+str(identity))
        feature_hashes.append(dict(image=identity[0], angle=identity[1], path=str(path), sha256=record['sha256']))
    for c in cases:
        path = bound_npz(args.parent_bundle, c)
        case_hashes.append(dict(key=c['key'], path=str(path), npz_sha256=c['npz_sha256'],
                                metadata_sha256=hashlib.sha256(json.dumps(c, sort_keys=True, separators=(',', ':')).encode()).hexdigest()))
    compare.eq(inputs, dict(features=feature_hashes, cases=case_hashes), 'input_hashes')
    device = torch.device(args.device)
    need(device.type in ('cuda', 'cpu'), 'CPU/CUDA only')
    torch.set_num_threads(1); torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    if device.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(min(1., (2 << 30)/torch.cuda.get_device_properties(device).total_memory), device)
        torch.cuda.reset_peak_memory_stats(device)

    def budget():
        need(time.monotonic()-started <= 600, '600-second audit budget')
        if device.type == 'cuda':
            need(torch.cuda.max_memory_allocated(device) <= 2 << 30, '2-GiB audit budget')

    loaded = set()

    def feature(identity):
        with np.load(features[identity]['path'], allow_pickle=False) as z:
            raw, grid = z['features'], z['grid']
        need(raw.shape == (1024, 384) and raw.dtype == np.float32 and np.isfinite(raw).all() and grid.tolist() == [32, 32], 'Feature schema')
        loaded.add(identity)
        return raw

    coverage, observations, parity, evaluation_inputs, gt_ranges = [], [], [], [], []
    with torch.inference_mode():
        banks, canonical = [], []
        for image in refs:
            raw = [feature((image, a)) for a in angles]
            banks.append(F.normalize(torch.as_tensor(np.concatenate(raw), device=device), dim=1))
            canonical.append(F.normalize(torch.as_tensor(raw[0], device=device), dim=1))
        normal = normal_reference_counts(banks, canonical, budget)
        normal_path = bound_npz(args.signal_bundle, bundle['normal_counts'])
        with np.load(normal_path, allow_pickle=False) as saved:
            need(set(saved.files) == set(normal), 'Normal archive fields')
            for name, array in normal.items():
                compare.array(saved[name], array, 'normal/'+name)
        need(normal['normal_counts'].sum() == 8192 and np.all(normal['normal_counts'].sum(1) <= 7168), 'Normal opportunities')
        for case, entry, original in zip(cases, bundle['cases'], case_hashes):
            compare.eq(entry['image'], case['image'], 'identity/image')
            signal_path = bound_npz(args.signal_bundle, entry)
            with np.load(original['path'], allow_pickle=False) as z:
                old, ids, keep = z['distances_by_ref'], z['indices_by_ref'], z['keep']
            need(old.shape == ids.shape == (8, 1024) and old.dtype == np.float32 and ids.dtype == np.int64, 'Old NN schema')
            need(np.isfinite(old).all() and np.all((ids >= 0) & (ids < 8192)), 'Old NN values')
            need(keep.shape == (32, 32) and keep.dtype == np.bool_, 'Keep schema')
            query = F.normalize(torch.as_tensor(feature((case['image'], 0)), device=device), dim=1)
            arrays, fresh = query_arrays(query, banks, old, ids, keep, normal['normal_counts'], budget)
            need(fresh['distance_maxabs'] <= p['numerical']['distance_atol'] and fresh['winner_reference_indices_exact'] and fresh['winner_token_indices_exact'], 'Fresh K8 parity '+case['key'])
            parity.append(dict(key=case['key'], **fresh))
            with np.load(signal_path, allow_pickle=False) as saved:
                need(set(saved.files) == set(arrays), 'Signal archive fields')
                for name, array in arrays.items():
                    compare.array(saved[name], array, 'signals/'+case['key']+'/'+name)
                verified_saved = {name: saved[name] for name in arrays}
            need(arrays['query_loo_counts'].sum() == 8192 and np.all(arrays['query_loo_counts'].sum(1) <= 7168), 'Query opportunities')
            # Signal recomputation above reads no GT. Only this consumer stage
            # opens GT to independently reconstruct descriptive evaluation.
            with np.load(original['path'], allow_pickle=False) as z:
                fraction, gt, endpoint = z['gt_frac32'], z['gt448'], z['d8_pre']
            compare.array(arrays['d1'], endpoint.reshape(1024), 'endpoint/'+case['key'])
            need(gt.shape == (448, 448) and fraction.shape == (32, 32) and bool(gt.any()) == bool(case['label']), 'GT geometry/label')
            fraction, range_record = bounded_fraction(fraction, amendment)
            gt_ranges.append(dict(key=case['key'], image=case['image'], raw_minimum=range_record['raw_min'],
                                  raw_maximum=range_record['raw_max'], raw_above_one=range_record['above_one'],
                                  raw_below_zero=range_record['below_zero'], raw_nonfinite=0,
                                  corrected_minimum=float(fraction.min()), corrected_maximum=float(fraction.max()),
                                  positive_support_unchanged=range_record['positive_support_unchanged'],
                                  upper_tolerance=float(np.finfo(np.float32).eps) if amendment else 0.))
            # Evaluation's exact ties are defined by the sealed expression's
            # stored scalars. An equivalent log expression agrees to 1e-15 but
            # may break/reorder those ties; independently verified arrays are
            # therefore evaluated using their original SHA-bound scalar values.
            rows, items = coverage_for(case, verified_saved, fraction, p['target_reference_index'], p['focal_token_id'])
            coverage.extend(rows); observations.extend(items)
            evaluation_inputs.append(dict(key=case['key'], signal_npz_sha256=entry['npz_sha256'], parent_npz_sha256=case['npz_sha256']))
            budget()
    need(loaded == required, 'Not all 224 declared features loaded')
    compare.eq(bundle['parity'], parity, 'parity')
    for key, expected in dict(feature_files_hashed=len(required), feature_files_loaded=len(required), model_forwards=0, training_updates=0).items():
        compare.eq(bundle[key], expected, 'binding/'+key)
    metrics = metrics_for(cases, coverage, observations)
    summary = read(args.evaluation_dir/'summary.json')
    expected = dict(status='COMPLETE', source_sha256=sha(evaluator), protocol_sha256=sha(args.protocol),
                    signal_bundle_sha256=sha(args.signal_bundle), parent_bundle_sha256=sha(args.parent_bundle),
                    phase_a_audit_sha256=sha(args.phase_a_audit), source_images=len(cases), source_anomalous_images=cfg['anomalous'],
                    source_normal_images=cfg['normal'], scopes=list(SCOPES), signals=list(SIGNALS), metric_records=8,
                    coverage_records=len(cases)*8, target_reference_index=5, target_token_id=458,
                    model_forwards=0, training_updates=0, threshold_searches=0, sign_selection=False,
                    dataset_role='exposed_development', metrics=metrics, input_case_hashes=evaluation_inputs,
                    normal_counts_npz_sha256=bundle['normal_counts']['npz_sha256'], formula_audit_status='NOT_PERFORMED_BY_THIS_EVALUATOR')
    for name, value in expected.items():
        compare.eq(summary[name], value, 'summary/'+name)
    if amendment:
        representation = dict(operation='clip_upper_to_one_in_memory_only', upper_tolerance=float(np.finfo(np.float32).eps),
                              cases_checked=len(cases), raw_minimum=min(r['raw_minimum'] for r in gt_ranges),
                              raw_maximum=max(r['raw_maximum'] for r in gt_ranges),
                              images_with_upper_overshoot=sum(r['raw_above_one'] > 0 for r in gt_ranges),
                              tokens_with_upper_overshoot=sum(r['raw_above_one'] for r in gt_ranges),
                              positive_support_unchanged=True, source_arrays_overwritten=False, records=gt_ranges)
        compare.eq(summary['evaluation_amendment_sha256'], sha(args.evaluation_amendment), 'amendment/summary_binding')
        compare.eq(summary['evaluation_amendment'], amendment, 'amendment/summary_copy')
        compare.eq(summary['gt_fraction_representation'], representation, 'amendment/representation')
    rows = {}
    for name, table, identity in [('metrics.csv', metrics, ('scope', 'signal')),
                                  ('coverage.csv', coverage, ('key', 'scope', 'signal'))]:
        compare.eq(sha(args.evaluation_dir/name), summary['output_sha256'][name], 'binding/'+name)
        rows[name] = check_csv(args.evaluation_dir/name, table, identity, compare, name)
    budget()
    return dict(status='PASS', utc=datetime.now(timezone.utc).isoformat(), audit_source_sha256=sha(__file__),
                protocol_sha256=sha(args.protocol), producer_sha256=sha(producer), evaluator_sha256=sha(evaluator),
                parent_bundle_sha256=sha(args.parent_bundle), feature_manifest_sha256=sha(args.feature_manifest),
                phase_a_audit_sha256=sha(args.phase_a_audit), signal_bundle_sha256=sha(args.signal_bundle),
                evaluation_summary_sha256=sha(args.evaluation_dir/'summary.json'),
                evaluation_amendment_sha256=sha(args.evaluation_amendment) if amendment else None,
                audit_amendment_sha256=sha(args.audit_amendment) if audit_amendment else None,
                audit_amendment=audit_amendment,
                metrics_input='sha_bound_saved_signal_values_after_independent_formula_check',
                original_evaluator_sha256=sha(original_evaluator), feature_files_hashed=len(required),
                feature_files_loaded=len(loaded), source_images=len(cases), csv_rows=rows, model_forwards=0, training_updates=0,
                numerical_atol=1e-12, endpoint_atol=p['numerical']['distance_atol'], maximum_absolute_error=dict(compare.errors),
                comparison_elements=dict(compare.counts), fresh_K8_maximum_distance_error=max(r['distance_maxabs'] for r in parity),
                recomputed_metrics=metrics, raw_gt_fraction_ranges=gt_ranges,
                elapsed_seconds=time.monotonic()-started,
                gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else 0,
                versions=dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__, cuda=torch.version.cuda),
                method=['Same-AI independent implementation, not a human audit.',
                        'No producer/evaluator imports; zero encoder and training.',
                        'Normal LOO omits whole source image and all rotations before similarities are computed.',
                        'Query LOO uses stable first/second reference order, counts via indexed addition.',
                        'S1 cancels equal denominators; S2 uses sorted distinct CPU columns with exact FP32 ties.',
                        'Ring coordinates independently enumerated; declared FP32 GEMM and mean primitives shared intentionally.',
                        'AUROC averages explicit positive-image/negative-image pair U-statistics; paired d1 has identical support.'],
                limitations=['Old per-reference query distances are sealed inputs, not a new full encoder recomputation.',
                             'All cases are exposed development data; target discovery used GT.',
                             'This validates formulas/provenance, not incremental information, generalization, or a learned method.'])


def self_test():
    import torch
    distances = np.array([[.1, .4], [.2, .1], [.3, .2]], np.float32)
    ids = np.array([[0, 1], [1, 0], [0, 1]], np.int64)
    need(leave_one_counts(distances, ids, 2).tolist() == [[2, 0], [2, 1], [0, 1]], 'LOO fixture')
    tied = np.zeros((3, 2), np.float32)
    need(leave_one_counts(tied, ids, 2).tolist() == [[2, 2], [1, 1], [0, 0]], 'Stable reference ties')
    count = np.ones((3, 2), np.int64)
    need(np.array_equal(occupancy(count, count, [0, 1], [0, 1]), [0, 0]), 'S1 equality')
    sim = torch.tensor([[.8, .2], [.8, .1], [.1, .3]], dtype=torch.float32)
    need(np.array_equal(column_ranks(sim, [0, 1, 2], [0, 0, 1]), [.25, .25, 0]), 'Column midrank ties')
    need(column_ranks(torch.ones((3, 2)), [1], [0])[0] == .5, 'All ties')
    ring = neighbors(torch.full((9, 18), .2), [4, 0, 0], [13, 13, 17], np.full(3, .3, np.float32), grid=3)
    need(ring['ring_support'].tolist() == [8, 3, 0] and np.isnan(ring['ring_mean'][1:]).all(), 'Ring rotation boundaries')
    banks = [torch.eye(2), torch.tensor([[0., 1.], [1., 0.]]), torch.eye(2)]
    normal = normal_reference_counts(banks, [torch.eye(2)]*3, lambda: None)
    need(normal['normal_counts'].sum() == 6 and not np.any(normal['loo_reference_indices'] == np.arange(3)[:, None]), 'Whole-image exclusion')
    need(image_pair_auc([np.array([0., 2.]), np.array([2.])], [np.array([1.])]) == .75, 'Image equality')
    need(image_pair_auc([np.ones(7)], [np.ones(2)]) == .5 and image_pair_auc([], [np.ones(1)]) is None, 'Ties/empty AUC')
    rng = np.random.default_rng(381)
    for _ in range(12):
        pos = [rng.integers(0, 4, n) for n in (1, 3, 5)]
        neg = [rng.integers(0, 4, n) for n in (2, 4)]
        brute = np.mean([np.mean((p[:, None] > n[None, :]) + .5*(p[:, None] == n[None, :])) for p in pos for n in neg])
        need(abs(image_pair_auc(pos, neg)-brute) < 1e-14, 'Pair AUC brute force')
    comp = Compare(); comp.eq('1', 1, 'count')
    for bad in (True, 1.9):
        try:
            comp.eq(bad, 1, 'count')
        except ValueError:
            pass
        else:
            raise AssertionError('Noninteger accepted')
    comp.array(np.array([1., np.nan]), np.array([1., np.nan]), 'nan')
    try:
        comp.array(np.array([1., 0.]), np.array([1., np.nan]), 'nan')
    except ValueError:
        pass
    else:
        raise AssertionError('Changed NA support accepted')
    raw = np.array([0., .2, 1.+float(np.finfo(np.float32).eps)/2])
    corrected, ranges = bounded_fraction(raw, dict(gt_fraction_upper_tolerance=float(np.finfo(np.float32).eps)))
    need(corrected.tolist() == [0., .2, 1.] and ranges['above_one'] == 1 and ranges['positive_support_unchanged'], 'Upper-only bounded repair')
    for bad in (np.array([-.00000000001]), np.array([np.nan]), np.array([1.000001])):
        try:
            bounded_fraction(bad, dict(gt_fraction_upper_tolerance=float(np.finfo(np.float32).eps)))
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid fraction accepted')
    coverage, observations, cases = [], [], []
    for key, label, token in [('p', 1, 458), ('n', 0, 458), ('zero', 0, 459)]:
        case = dict(key=key, image=key, class_name='synthetic', seed=17, label=label)
        arrays = dict(keep=np.ones((32, 32), bool), winner_reference_indices=np.full(1024, 5, np.int64),
                      winner_token_indices=np.full(1024, token, np.int64), d1=np.arange(1024, dtype=np.float32)/1024,
                      excess_loo_occupancy=np.full(1024, label, np.float64), reverse_midrank=np.full(1024, label, np.float64),
                      ring_mean=np.full(1024, label, np.float32), ring_contradiction=np.full(1024, label, np.float32),
                      ring_valid=np.ones(1024, bool))
        arrays['ring_valid'][0] = False
        arrays['ring_mean'][0] = arrays['ring_contradiction'][0] = np.nan
        fraction = np.zeros(1024)
        if label:
            fraction[:2] = [.1, .9]
        rows, items = coverage_for(case, arrays, fraction, 5, 458)
        coverage.extend(rows); observations.extend(items); cases.append(case)
    metrics = metrics_for(cases, coverage, observations)
    row = next(r for r in metrics if r['scope'] == 'TARGET458' and r['signal'] == 'ring_mean')
    need(row['source_normal_images'] == 2 and row['contributing_negative_images'] == 1 and row['normal_images_zero_scope_matches'] == 1, 'Zero-match normal denominator')
    need(row['positive_tokens'] == 1 and row['negative_tokens'] == 1023 and row['auroc_image_equal'] == 1, 'Ring support/coverage')
    need(abs(row['d1_auroc_same_support']-.5/1023) < 1e-14, 'Paired d1 support')
    need(len(coverage) == 24 and len(metrics) == 8, 'Complete coverage/metric matrix')
    return dict(status='PASS', scientific_cases_opened=0, model_forwards=0, checks=15)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source-root', 'protocol', 'feature-manifest', 'parent-bundle', 'phase-a-audit', 'signal-bundle', 'evaluation-dir', 'output'):
        parser.add_argument('--'+name, type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--evaluation-amendment', type=Path)
    parser.add_argument('--evaluator-source', type=Path)
    parser.add_argument('--audit-amendment', type=Path)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test())); return
    need(all(getattr(args, key) is not None for key in ('source_root', 'protocol', 'feature_manifest', 'parent_bundle', 'phase_a_audit', 'signal_bundle', 'evaluation_dir', 'output')), 'All paths required')
    need(not args.output.exists(), 'Refusing existing output')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        result = audit(args)
        result['self_test'] = self_test()
        save(args.output, result)
        print(json.dumps({key: result[key] for key in ('status', 'elapsed_seconds', 'csv_rows', 'maximum_absolute_error', 'gpu_peak_allocated_bytes')}))
    except Exception as error:
        save(args.output, dict(status='FAILED', audit_source_sha256=sha(__file__), exception=repr(error), traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
