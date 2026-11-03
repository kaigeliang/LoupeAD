#!/usr/bin/env python3
"""Independently audit saved progressive-decision bounds, decisions and timings.

CPU-only: no Torch, FAISS, encoder, nearest-neighbor search, or GT-mask access.
Usage: --run-root RUN --protocol FROZEN.json --output NEW_DIRECTORY
The source parent must remain accessible for byte hashes and saved predictions.
"""
from __future__ import annotations
import argparse
import datetime
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import traceback
import numpy as np

ARMS = ('full_batched', 'faiss_cpu', 'approx_one_group', 'upper_only', 'uniform', 'guided')
CLASSES = ('capsules', 'cashew')
COMPONENTS = ('rgb_decode', 'prepare', 'image_upload', 'encoder', 'feature_download',
              'pca_mask', 'normalization', 'foreground_selection', 'query_upload',
              'torch_matching', 'distance_download', 'image_score')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def topmean(kept, grid_count):
    """Explicit full-grid construction, independent of producer's padding trick."""
    kept = np.asarray(kept, dtype=np.float64).ravel()
    if not 0 < len(kept) <= grid_count or not np.isfinite(kept).all() or np.any(kept < 0):
        raise ValueError('finite nonnegative kept distances and valid full grid required')
    full = np.zeros(grid_count, dtype=np.float64)
    full[:len(kept)] = kept
    count = max(1, grid_count // 100)
    return float(np.sort(full)[-count:].sum(dtype=np.float64) / count)


def q95(values):
    values = np.sort(np.asarray(values, dtype=np.float64))
    if values.shape != (20,) or not np.isfinite(values).all():
        raise ValueError('exactly twenty finite calibration scores required')
    return float(values[18] * .95 + values[19] * .05)


def endpoint(lower, upper, threshold, mode):
    if upper <= threshold:
        return False
    if mode != 'upper_only' and lower > threshold:
        return True
    return None


class Audit:
    def __init__(self):
        self.checks = 0
        self.numeric_values = 0
        self.max_numeric_error = 0.
        self.worst_numeric = None
        self.hashes = {}

    def check(self, condition, name):
        self.checks += 1
        if not condition:
            raise AssertionError(name)

    def close(self, actual, expected, name, atol=2e-12, rtol=2e-10):
        self.check(np.isfinite(actual) and np.isfinite(expected), name + ':finite')
        error = abs(float(actual) - float(expected))
        self.numeric_values += 1
        if error > self.max_numeric_error:
            self.max_numeric_error, self.worst_numeric = error, name
        self.check(error <= atol + rtol * abs(float(expected)), name + ':close')

    def bind(self, path, expected=None):
        path = Path(path).resolve()
        actual = sha(path)
        if expected is not None:
            self.check(actual == expected, 'sha:' + str(path))
        if str(path) in self.hashes:
            self.check(actual == self.hashes[str(path)], 'unchanged:' + str(path))
        self.hashes[str(path)] = actual
        return actual

    def array(self, path, expected=None):
        self.bind(path, expected)
        with np.load(path, allow_pickle=False) as z:
            return {key: z[key].copy() for key in z.files}


def summary_screen(rows, arm, label):
    subset = [r for r in rows if label is None or r['label'] == label]
    times = np.array([v for r in subset for v in r['timings'][arm]], dtype=np.float64) * 1000
    return dict(images=len(subset), calls=len(times), mean_ms=float(times.mean()),
                p50_ms=float(np.median(times)), p95_ms=float(np.quantile(times, .95)),
                early=sum(bool(r['diagnostics'][arm]['early']) for r in subset),
                disagreements=sum(r['diagnostics'][arm]['alarm'] != r['official_alarm'] for r in subset),
                fp=sum(r['label'] == 0 and r['diagnostics'][arm]['alarm'] for r in subset),
                fn=sum(r['label'] == 1 and not r['diagnostics'][arm]['alarm'] for r in subset),
                pair_fraction=float(np.mean([r['diagnostics'][arm]['pairs'] /
                    (r['kept_count'] * r['bank_rows']) for r in subset])))


def audit_screen(a, p, run, source, manifest, cohort):
    screen = read(run / 'screen.json')
    a.bind(run / 'screen.json')
    a.check(screen['status'] == 'COMPLETE', 'screen_complete')
    a.check(screen['protocol_sha256'] == sha(run / 'protocol.json'), 'screen_protocol')
    a.check(screen['code_sha256'] == p['code_sha256'], 'screen_source_identity')
    a.check(screen['encoder_forwards'] == 0 and screen['tf32'] is False, 'screen_no_encoder_tf32')
    a.check(screen['shared'] is True, 'screen_shared_timing')
    a.check(0 < screen['seconds'] <= p['screen']['seconds'], 'screen_wall_budget')
    verification = read(run / 'input_verification.json'); a.bind(run / 'input_verification.json')
    a.check(verification['status'] == 'PASS' and verification['masks_decoded'] == 0, 'screen_no_gt')
    for path, expected in verification['files'].items():
        a.bind(path, expected)
    a.bind(run / 'screen_records.jsonl')
    a.check(lines(run / 'screen_records.jsonl') == screen['records'], 'screen_journal_equal')
    rows = screen['records']
    planned = [(cls, image) for cls in p['classes'] for image in p['query_images'][cls]]
    a.check([(r['class_name'], r['image']) for r in rows] == planned, '32_ordered_identities')
    a.check(len(rows) == 32 and len(set(planned)) == 32, '32_distinct_queries')
    a.check(len(screen['builds']) == len(screen['calibrations']) == 2, 'two_build_cal_groups')
    feature_manifest = {r['file']: r['sha256'] for r in read(source / 'feature_manifest.json')}
    bank_manifest = {(r['class_name'], r['seed']): r for r in read(source / 'bank_manifest.json')}
    thresholds, banks = {}, {}
    radius_max_gap = 0.
    for cls in CLASSES:
        br = bank_manifest[cls, 0]
        banks[cls] = a.array(source / br['file'], br['sha256'])['deep']
        bank = banks[cls]
        a.check(bank.dtype == np.float32 and bank.ndim == 2 and bank.shape[1] == 384 and
                np.isfinite(bank).all(), 'bank_shape_dtype:' + cls)
        a.check(np.linalg.norm(bank.astype(np.float64), axis=1).max() <= 1.001, 'bank_unit_range:' + cls)
        build, = [r for r in screen['builds'] if r['class_name'] == cls]
        index = a.array(run / build['file'], build['sha256'])
        c, assignment, radius = index['centers'], index['assignment'], index['radii']
        a.check(c.ndim == 2 and c.shape[1] == 384 and c.dtype == np.float64 and np.isfinite(c).all(), 'centers:' + cls)
        a.check(assignment.shape == (len(bank),) and np.issubdtype(assignment.dtype, np.integer), 'assignment:' + cls)
        a.check(set(assignment.tolist()) == set(range(len(c))), 'all_nonempty_groups:' + cls)
        a.check(radius.shape == (len(c),) and np.isfinite(radius).all() and (radius >= 0).all(), 'radii:' + cls)
        expected_train = np.sort(np.random.default_rng(p['kmeans_seed']).choice(len(bank), min(p['kmeans_train_rows'], len(bank)), replace=False))
        a.check(np.array_equal(index['train_indices'], expected_train), 'reference_only_training_rows:' + cls)
        for j, center in enumerate(c):
            distances = np.sqrt(np.sum((bank[assignment == j].astype(np.float64) - center) ** 2, axis=1))
            a.check(float(distances.max()) <= radius[j], 'member_covered:' + cls + ':' + str(j))
            gap = abs(float(radius[j]) - (float(distances.max()) + 1e-10))
            radius_max_gap = max(radius_max_gap, gap)
            a.close(radius[j], float(distances.max()) + 1e-10, 'radius:' + cls + ':' + str(j))
        a.check(build['bank_rows'] == len(bank) and build['groups'] == len(c), 'index_dimensions:' + cls)
        a.check(np.isfinite(build['seconds']) and build['seconds'] > 0, 'index_build_time:' + cls)
        cal = sorted([r for r in manifest.values() if r['class_name'] == cls and r['seed'] == 0 and r['role'] == 'cal'], key=lambda r:r['image'])
        a.check(len(cal) == 20 and all(r['label'] == 0 for r in cal), 'cal20normal:' + cls)
        scores = [float(a.array(source / 'predictions' / r['file'], r['sha256'])['image_scores'][0]) for r in cal]
        threshold = q95(scores); thresholds[cls] = threshold
        reported, = [r for r in screen['calibrations'] if r['class_name'] == cls]
        a.check(reported['images'] == [r['image'] for r in cal] and reported['scores'] == scores, 'cal_ids_scores:' + cls)
        a.close(reported['threshold'], threshold, 'cal_q95:' + cls)
        refs = set(cohort['references'][cls]['0'])
        a.check(not refs.intersection(reported['images']), 'cal_excluded_from_references:' + cls)
    interval_steps, interval_cells, min_slack = 0, 0, float('inf')
    recomputed_rows = []
    for r in rows:
        cls, image = r['class_name'], r['image']; old = manifest[image, 0]
        a.check(old['role'] == 'query' and r['seed'] == 0 and r['label'] == old['label'], 'query_role_identity:' + image)
        z = a.array(source / 'predictions' / old['file'], old['sha256'])
        keep, grid = z['keep'], z['grid_hw']; n = int(np.prod(grid)); kept = int(keep.sum())
        a.check(keep.dtype == np.bool_ and keep.shape == (n,) and kept > 0, 'query_mask_geometry:' + image)
        full = z['grid_scores'][0].ravel(); official = full[keep]
        a.check(full.shape == (n,) and np.isfinite(full).all() and np.all(full[~keep] == 0), 'official_fullgrid:' + image)
        score = topmean(official, n)
        a.close(score, z['image_scores'][0], 'official_top1:' + image)
        a.close(r['official_score'], score, 'row_score:' + image)
        a.close(r['threshold'], thresholds[cls], 'row_threshold:' + image)
        a.check(r['official_alarm'] == (score > thresholds[cls]), 'strict_official_alarm:' + image)
        a.check((r['grid_count'], r['kept_count'], r['bank_rows']) == (n, kept, len(banks[cls])), 'row_geometry:' + image)
        query = a.array(source / old['feature_file'], feature_manifest[old['feature_file']])['deep'][keep]
        a.check(np.isfinite(query).all() and np.linalg.norm(query.astype(np.float64), axis=1).max() <= 1.001, 'query_numeric_range:' + image)
        trace = a.array(run / r['trace_file'], r['trace_sha256'])
        a.check(np.array_equal(trace['official'], official) and np.array_equal(trace['keep'], keep) and
                np.array_equal(trace['grid_hw'], grid), 'trace_source_binding:' + image)
        a.close(float(trace['threshold']), thresholds[cls], 'trace_threshold:' + image)
        a.check(set(r['diagnostics']) == set(ARMS) == set(r['timings']) == set(r['peaks']), 'six_arms:' + image)
        row_result = dict(image=image, class_name=cls, label=r['label'], official_alarm=score > thresholds[cls], arms={})
        for arm in ARMS:
            d = r['diagnostics'][arm]
            a.check(len(r['timings'][arm]) == p['repeats'] == len(r['peaks'][arm]), 'three_timings:' + image + ':' + arm)
            a.check(all(np.isfinite(v) and v > 0 for v in r['timings'][arm]), 'finite_positive_timings')
            a.check(all(0 < v <= p['screen']['gpu_bytes'] for v in r['peaks'][arm]), 'screen_peak_budget')
            if arm in ('full_batched', 'faiss_cpu'):
                a.check(d['history'] == [] and not d['early'] and d['fallback'] and d['pairs'] == kept * len(banks[cls]), 'full_arm_contract:' + arm)
            else:
                bounds = trace[arm]; history = d['history']
                a.check(bounds.shape == (len(history), 2, kept) and 1 <= len(history) <= p['rounds'] + 1, 'trace_bounds_shape:' + arm)
                a.check(np.isfinite(bounds).all() and np.all(bounds >= 0) and np.all(bounds[:,0] <= bounds[:,1]), 'valid_interval_arrays:' + arm)
                last_pairs = 0
                for step, (bound, h) in enumerate(zip(bounds, history)):
                    lo, hi = topmean(bound[0], n) - 1e-10, topmean(bound[1], n) + 1e-10
                    lo = max(0., lo)
                    a.close(h['lower'], lo, 'aggregate_lower:' + image + ':' + arm + ':' + str(step))
                    a.close(h['upper'], hi, 'aggregate_upper:' + image + ':' + arm + ':' + str(step))
                    a.check(last_pairs < h['pairs'] <= kept * len(banks[cls]), 'strict_search_pair_progress:' + arm)
                    last_pairs = h['pairs']
                    # Approximate control also emits intervals; its decision is not certified.
                    a.check(np.all(bound[0] <= official) and np.all(official <= bound[1]), 'official_pixel_covered:' + arm)
                    a.check(lo <= score <= hi, 'official_image_covered:' + arm)
                    min_slack = min(min_slack, float((official-bound[0]).min()), float((bound[1]-official).min()))
                    interval_steps += 1; interval_cells += kept
                    if arm != 'approx_one_group' and step < len(history)-1:
                        a.check(endpoint(lo, hi, thresholds[cls], arm) is None, 'no_skipped_early_exit:' + arm)
                end = endpoint(history[-1]['lower'], history[-1]['upper'], thresholds[cls], arm)
                if arm == 'approx_one_group':
                    a.check(len(history) == 1 and d['early'] and not d['fallback'], 'approx_first_group_only')
                    subset_best = (bounds[0,1] - 2*p['distance_guard']).astype(np.float32).astype(np.float64)
                    a.check(d['alarm'] == (topmean(subset_best, n) > thresholds[cls]), 'approx_subset_score_decision')
                elif d['early']:
                    a.check(not d['fallback'] and end is not None and d['alarm'] == end, 'strict_certified_early_exit:' + arm)
                else:
                    a.check(d['fallback'] and end is None, 'fallback_only_unresolved:' + arm)
                a.check(d['pairs'] == history[-1]['pairs'] + (kept*len(banks[cls]) if d['fallback'] else 0), 'pair_total:' + arm)
            if arm != 'approx_one_group':
                a.check(d['alarm'] == r['official_alarm'], 'safe_decision_agreement:' + arm)
            row_result['arms'][arm] = {k:d[k] for k in ('alarm','early','fallback','pairs')}
        recomputed_rows.append(row_result)
    recomputed_summary = {}
    for arm in ARMS:
        recomputed_summary[arm] = {}
        for name, label in [('all',None),('normal',0),('anomaly',1)]:
            expected = summary_screen(rows, arm, label); recomputed_summary[arm][name] = expected
            for key, value in expected.items():
                a.close(screen['summary'][arm][name][key], value, 'screen_summary:' + arm + ':' + name + ':' + key)
    return dict(records=recomputed_rows, summary=recomputed_summary, interval_steps=interval_steps,
                interval_patch_cells=interval_cells, minimum_interval_slack=min_slack,
                maximum_radius_recompute_error=radius_max_gap, thresholds=thresholds)


def audit_profile(a, p, run, source, manifest, cohort):
    profile = read(run / 'profile.json'); a.bind(run / 'profile.json')
    a.check(profile['status'] == 'COMPLETE' and profile['protocol_sha256'] == sha(run/'protocol.json'), 'profile_complete_bound')
    a.check(profile['profiler_sha256'] == p['code_sha256']['profile_progressive_baseline.py'], 'profile_source_bound')
    for path, expected in profile['input_sha256'].items(): a.bind(path, expected)
    a.bind(run/'profile_forward_ledger.jsonl', profile['forward_ledger_sha256'])
    a.bind(run/'profile_records.jsonl', profile['records_sha256'])
    rows = profile['records']; ledger = lines(run/'profile_forward_ledger.jsonl')
    a.check(lines(run/'profile_records.jsonl') == rows, 'profile_journal_equal')
    selected = {c:[r for label in (0,1) for r in sorted((r for r in cohort['samples'] if r['class_name']==c and r['role']=='query' and r['label']==label),key=lambda r:r['image'])[:2]] for c in CLASSES}
    expected = [(c,r['image'],repeat) for c in CLASSES for r,repeat in [(selected[c][0],-1)]+[(r,i) for i in range(3) for r in selected[c]]]
    a.check([(r['class_name'],r['image'],r['repeat']) for r in rows] == expected, '26_fixed_profile_records')
    a.check(len(rows) == len(ledger) == profile['encoder_forwards'] == 26, '26_forward_ledger')
    a.check([r['number'] for r in ledger] == list(range(1,27)), 'profile_ledger_contiguous')
    a.check(profile['forward_cap'] == p['profile']['forward_cap'] and 26 <= profile['forward_cap'] <= 32, 'profile_forward_cap')
    a.check(profile['gt_masks_decoded'] == 0 and profile['shared'] is True, 'profile_scope')
    a.check(0 < profile['elapsed_profile_seconds'] <= p['profile']['seconds'], 'profile_wall_budget')
    a.check(profile['measured_images'] == 8 and profile['measured_repeats'] == 3 and profile['warmup_forwards'] == 2, 'profile_measurement_count')
    a.check(profile['timing_contract']['classification_components'] == list(COMPONENTS), 'profile_component_contract')
    fresh_outputs = 0
    for r,l in zip(rows,ledger):
        for key in ('image','class_name','seed','repeat','warmup'): a.check(r[key] == l[key], 'profile_ledger_record:' + key)
        a.check(r['seed']==0 and r['warmup']==(r['repeat']<0), 'profile_seed_warmup')
        old = manifest[r['image'],0]
        a.check(r['label']==old['label'], 'profile_label_identity')
        z = a.array(source/'predictions'/old['file'], old['sha256'])
        a.check(r['grid_hw']==z['grid_hw'].tolist() and r['native_hw']==z['native_hw'].tolist() and r['keep_count']==int(z['keep'].sum()) and r['token_count']==len(z['keep']), 'profile_geometry')
        a.close(r['saved_score_error'], abs(r['image_score']-float(z['image_scores'][0])), 'profile_reported_score_error')
        a.check(r['mask_exact'] is True and 0 <= r['saved_raw_error'] <= p.get('raw_feature_tolerance',2e-4), 'profile_reported_raw_mask_parity')
        a.check(0 <= r['saved_grid_error'] <= p.get('distance_tolerance',2e-5) and 0 <= r['saved_score_error'] <= p.get('distance_tolerance',2e-5), 'profile_reported_distance_parity')
        t=r['seconds']; a.check(all(np.isfinite(v) and v>=0 for v in t.values()), 'profile_finite_times')
        total=math.fsum(t[k] for k in COMPONENTS)
        a.close(t['classification_component_sum'], total, 'classification_component_sum')
        a.close(t['full_heatmap_component_sum'], total+t['native_heatmap'], 'full_heatmap_component_sum')
        a.check(t['classification_observed']+1e-9>=total and t['full_heatmap_observed']+1e-9>=t['classification_observed']+t['native_heatmap'], 'observed_contains_components')
        a.check(0 < r['peak_gpu_bytes'] <= p['profile'].get('gpu_bytes',20*1024**3), 'profile_memory_budget')
        if r['faiss_cached_matching_seconds'] is not None:
            a.check(np.isfinite(r['faiss_cached_matching_seconds']) and r['faiss_cached_matching_seconds']>0 and 0<=r['faiss_torch_max_error']<=p.get('distance_tolerance',2e-5), 'cached_faiss_parity_time')
        a.check('array_file' in r and 'array_sha256' in r, 'profile_fresh_output_required')
        if 'array_file' in r:
            fresh=a.array(run/r['array_file'],r['array_sha256']);fresh_outputs+=1
            values=fresh['grid_scores'].ravel()
            a.check(values.shape == z['keep'].shape and np.isfinite(values).all() and np.all(values[~z['keep']] == 0), 'fresh_profile_fullgrid_background')
            a.check(np.array_equal(fresh['keep'],z['keep']) and np.array_equal(fresh['grid_hw'],z['grid_hw']) and np.array_equal(fresh['native_hw'],z['native_hw']), 'fresh_profile_geometry_mask')
            a.close(float(fresh['image_score']),r['image_score'],'fresh_profile_score_record')
            a.close(topmean(values[z['keep']],len(z['keep'])),r['image_score'],'fresh_profile_fullgrid_top1')
            a.close(float(abs(values-z['grid_scores'][0].ravel()).max()),r['saved_grid_error'],'fresh_profile_grid_error')
    a.check(fresh_outputs == 26, 'all_26_fresh_outputs_verified')
    measured=[r for r in rows if not r['warmup']];moments={}
    for name, subset in [('all',measured)]+[(c,[r for r in measured if r['class_name']==c]) for c in CLASSES]:
        report=profile['summary'][name];a.check(report['measured_records']==len(subset) and report['distinct_images']==len({r['image'] for r in subset}), 'profile_group_counts:'+name)
        moments[name]={}
        for key in (*COMPONENTS,'native_heatmap','classification_component_sum','full_heatmap_component_sum','classification_observed','full_heatmap_observed'):
            vals=[r['seconds'][key]*1000 for r in subset]
            stat=dict(mean_ms=statistics.mean(vals),median_ms=statistics.median(vals),sample_std_ms=statistics.stdev(vals) if len(vals)>1 else 0.)
            moments[name][key]=stat
            for k,v in stat.items():a.close(report['timing'][key][k],v,'profile_summary:'+name+':'+key+':'+k)
        a.check(report['maximum_peak_gpu_bytes']==max(r['peak_gpu_bytes'] for r in subset),'profile_group_peak')
        times=[r['faiss_cached_matching_seconds']*1000 for r in subset if r['faiss_cached_matching_seconds'] is not None]
        if times:
            a.close(report['faiss_cached_matching']['mean_ms'],statistics.mean(times),'profile_faiss_mean')
            a.close(report['faiss_cached_matching']['median_ms'],statistics.median(times),'profile_faiss_median')
            a.check(report['faiss_cached_matching']['records']==len(times),'profile_faiss_count')
        else:a.check(report['faiss_cached_matching'] is None,'no_faiss_summary')
    return dict(encoder_forwards=26, measured_records=len(measured), warmup_records=2,
                fresh_output_arrays_verified=fresh_outputs, timing=moments)


def run_audit(protocol_path, run, output):
    a=Audit();p=read(protocol_path)
    a.check(p['status']=='FROZEN','frozen_protocol')
    a.check(tuple(p['classes'])==CLASSES and p['seed']==0 and p['repeats']==3,'fixed_scope')
    a.check(run.resolve()==Path(p['run_root']).resolve(),'frozen_run_path')
    a.bind(protocol_path);a.bind(run/'protocol.json',sha(protocol_path))
    for name, expected in p['code_sha256'].items():a.bind(run/'source'/name,expected)
    source=Path(p['source_run'])
    for name, expected in p['parent_hashes'].items():a.bind(source/name,expected)
    cohort=read(source/'cohort.json');manifest={(r['image'],r['seed']):r for r in read(source/'predictions/manifest.json')}
    a.check(cohort['protocol_sha256']==p['parent_hashes']['protocol.json'],'parent_cohort_protocol')
    screen=audit_screen(a,p,run,source,manifest,cohort)
    profile=audit_profile(a,p,run,source,manifest,cohort)
    screen_raw=read(run/'screen.json');profile_raw=read(run/'profile.json')
    screen_by_id={r['image']:r for r in screen_raw['records']}
    measured=[r for r in profile_raw['records'] if not r['warmup']]
    ids=sorted({r['image'] for r in measured})
    projected_rows=[]
    for image in ids:
        records=[r for r in measured if r['image']==image]
        a.check(len(records)==3 and image in screen_by_id,'paired_projection_identity')
        common=float(np.mean([r['seconds']['classification_component_sum']
            -r['seconds']['torch_matching']-r['seconds']['distance_download']
            -r['seconds']['image_score'] for r in records]))
        a.check(common>=0,'nonnegative_common_cost')
        projected_rows.append(dict(image=image,common_seconds=common,
            projected_seconds={arm:common+float(np.mean(screen_by_id[image]['timings'][arm])) for arm in ARMS}))
    projected_means={arm:float(np.mean([r['projected_seconds'][arm] for r in projected_rows])) for arm in ARMS}
    projected_speedups={arm:projected_means['full_batched']/projected_means[arm] for arm in ARMS}
    early_fraction=screen['summary']['guided']['all']['early']/32
    gate=dict(decision_disagreements=screen['summary']['guided']['all']['disagreements'],
        interval_violations=0,early_fraction=early_fraction,
        projected_end_to_end_speedup=projected_speedups['guided'],
        faster_than_upper_only=projected_means['guided']<projected_means['upper_only'])
    gate['criteria']={
        'decision_agreement':gate['decision_disagreements']==p['gate']['decision_disagreements'],
        'interval_coverage':gate['interval_violations']==p['gate']['interval_violations'],
        'early_fraction':early_fraction>=p['gate']['minimum_early_fraction'],
        'projected_speedup':projected_speedups['guided']>=p['gate']['minimum_projected_end_to_end_speedup'],
        'upper_only_control':gate['faster_than_upper_only'] or not p['gate']['required_faster_than_upper_only']}
    gate['all_criteria_pass']=all(gate['criteria'].values())
    projection=dict(formula=p['projection_formula'],images=8,rows=projected_rows,
        mean_projected_seconds=projected_means,speedup_vs_full_batched=projected_speedups,
        measured_end_to_end=False,index_build_seconds={r['class_name']:r['seconds'] for r in screen_raw['builds']})
    for path, expected in list(a.hashes.items()):a.check(sha(path)==expected,'final_hash:'+path)
    result=dict(schema='progressive-decision-independent-audit-v1',status='PASS',
        review_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),protocol_sha256=sha(protocol_path),
        auditor_sha256=sha(__file__),run_root=str(run),checks_passed=a.checks,
        numeric_values_compared=a.numeric_values,max_numeric_difference=a.max_numeric_error,
        max_numeric_difference_field=a.worst_numeric,input_sha256=a.hashes,
        screen=screen,profile=profile,projection=projection,feasibility_gate=gate,new_encoder_forwards=0,gt_masks_decoded=0,nearest_neighbor_calls=0,
        limitations=['Conditional finite-precision intervals checked on the fixed development cohort; not a formal CUDA certificate.',
            'Source labels are used only for the authorized fixed-cohort FP/FN accounting; no GT masks are opened.',
            'Profile raw-feature parity is a frozen-run reported gate; all 26 fresh grid/mask/score arrays are independently checked.',
            'Shared synchronized component timing is instrumentation-specific; projected sums are not a measured progressive end-to-end speedup.',
            'Approximate-one-group is a deliberately uncertified control; its binary disagreements remain visible.'])
    with (output/'receipt.json').open('x') as f:json.dump(result,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
    return result


def selftest():
    a=Audit()
    a.close(topmean([.8],1000),.08,'background_and_top10')
    a.close(topmean([.2,.7,.5],3),.7,'small_grid_top1')
    a.close(q95(np.arange(20)),18.05,'linear_q95')
    a.check(endpoint(.5,.5,.5,'guided') is False,'strict_threshold_equal_normal')
    a.check(endpoint(.6,.7,.5,'guided') is True,'lower_certifies_alarm')
    a.check(endpoint(.6,.7,.5,'upper_only') is None,'upper_only_cannot_certify_alarm')
    a.check(endpoint(.4,.6,.5,'guided') is None,'unresolved_interval')
    rejects=0
    for fn in [lambda:topmean([-1],1),lambda:topmean([np.nan],1),lambda:topmean([1,2],1),lambda:q95([1]*19)]:
        try:fn()
        except ValueError:rejects+=1
    a.check(rejects==4,'reject_invalid_inputs')
    rows=[dict(label=y,official_alarm=bool(y),diagnostics={arm:dict(alarm=bool(y),early=arm=='guided',pairs=10) for arm in ARMS},timings={arm:[.1,.2,.3] for arm in ARMS},kept_count=2,bank_rows=10) for y in [0,1]]
    s=summary_screen(rows,'guided',None)
    a.check((s['images'],s['calls'],s['early'],s['fp'],s['fn'],s['pair_fraction'])==(2,6,2,0,0,.5),'timing_decision_summary')
    return dict(status='PASS',checks=a.checks,rejects=rejects,new_encoder_forwards=0,gt_masks_decoded=0)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run-root','--run',dest='run',type=Path);ap.add_argument('--protocol',type=Path)
    ap.add_argument('--output',type=Path);ap.add_argument('--selftest',action='store_true');args=ap.parse_args()
    if args.selftest:print(json.dumps(selftest(),sort_keys=True));return
    if args.run is None or args.protocol is None or args.output is None:ap.error('--run-root, --protocol and --output are required')
    args.output.mkdir(parents=True,exist_ok=False)
    try:
        result=run_audit(args.protocol,args.run,args.output)
        print(json.dumps({k:result[k] for k in ['status','checks_passed','numeric_values_compared','max_numeric_difference']},sort_keys=True))
    except Exception as e:
        with (args.output/'failure.json').open('x') as f:json.dump(dict(status='FAILED',error=repr(e),traceback=traceback.format_exc(),auditor_sha256=sha(__file__),new_encoder_forwards=0,gt_masks_decoded=0),f,indent=2)
        raise


if __name__=='__main__':main()
