#!/usr/bin/env python3
"""Frozen independent CPU evaluation of crop6-v1. No torch, encoder, or GPU use.
Run --self-test, --freeze-plan before scores exist; --run only after score sealing.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import time
import numpy as np
from scipy.ndimage import label as connected_components

ARMS = ('W_same_readout', 'HiCrop', 'LoCrop', 'HiFusion', 'LoFusion')
ALL_ARMS = ('AD_P',) + ARMS
MAP_ARMS = ('W', 'H', 'L', 'HF', 'LF')
ARM_MAP = dict(zip(ARMS, MAP_ARMS))
CLASSES = ('candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'pipe_fryum')
SEEDS = (17, 29, 43)
CONDITIONS = ('clean', 'dim_070', 'bright_130', 'shift_12_m8')
TEST_COUNTS = {'candle': 200, 'capsules': 160, 'cashew': 150, 'chewinggum': 150, 'fryum': 150, 'pipe_fryum': 150}
EPS = 1e-6
TOP_COUNT = 2007
HIST_BINS = (65536, 131072)
HIST_TOL = .001
BOOTSTRAPS = 2000
BOOT_SEED = 20261023

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text())

def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')

def as_rows(value):
    if isinstance(value, list):
        return value
    for key in ('rows', 'records', 'index'):
        if key in value:
            return value[key]
    raise ValueError('Expected list or rows/records/index wrapper')

def require(condition, message):
    if not condition:
        raise ValueError(message)

def rank_threshold(values):
    a = np.asarray(values, dtype=np.float64)
    require(a.shape == (50,) and np.isfinite(a).all(), 'Need exactly50 finite threshold normals')
    return float(np.sort(a)[48])

def robust_fit(values):
    a = np.asarray(values, dtype=np.float64)
    require(a.shape == (50,) and np.isfinite(a).all(), 'Need exactly50 finite fit normals')
    q25, med, q75 = np.quantile(a, [.25, .5, .75])
    iqr = float(q75 - q25)
    require(iqr > EPS * max(1., float(np.max(np.abs(a)))), 'Degenerate normal IQR; no epsilon rescue')
    return {'median': float(med), 'iqr': iqr}

def p_scores(top, maxima, fit_indices):
    pt = robust_fit(top[fit_indices])
    pm = robust_fit(maxima[fit_indices])
    values = np.maximum((top - pt['median']) / pt['iqr'], (maxima - pm['median']) / pm['iqr'])
    return values, {'top': pt, 'max': pm}

def readout(scores):
    a = np.asarray(scores, dtype=np.float64).ravel()
    require(a.size == 448 * 448 and np.isfinite(a).all(), 'Map must be finite448x448')
    return float(np.partition(a, a.size - TOP_COUNT)[-TOP_COUNT:].mean()), float(a.max())

def rank_metrics(y, scores):
    """Exact grouped tie-aware ROC AUC and noninterpolated average precision."""
    y = np.asarray(y, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    require(y.shape == scores.shape and np.isfinite(scores).all(), 'Bad rank input')
    pos = int(y.sum()); neg = int((~y).sum())
    require(pos > 0 and neg > 0, 'Both image labels required')
    order = np.argsort(-scores, kind='mergesort')
    s, yy = scores[order], y[order]
    ends = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp, fp = np.cumsum(yy)[ends], np.cumsum(~yy)[ends]
    dtp = np.diff(np.r_[0, tp])
    ap = np.sum((dtp / pos) * tp / (tp + fp))
    auc = np.sum(np.diff(np.r_[0, fp / neg]) * (np.r_[0, tp / pos][:-1] + tp / pos) * .5)
    return {'auroc': float(auc), 'ap': float(ap)}

def detection_metrics(y, scores, threshold):
    y = np.asarray(y, dtype=bool)
    pred = np.asarray(scores) > threshold
    tp, fp = int(pred[y].sum()), int(pred[~y].sum())
    return {**rank_metrics(y, scores), 'recall': tp / int(y.sum()),
            'fpr': fp / int((~y).sum()), 'TP': tp, 'FN': int(y.sum()) - tp,
            'FP': fp, 'TN': int((~y).sum()) - fp, 'threshold': float(threshold)}

def transitions(y, candidate, baseline):
    y = np.asarray(y, dtype=bool)
    return {'rescued_FN': int(np.sum(y & candidate & ~baseline)),
            'lost_TP': int(np.sum(y & ~candidate & baseline)),
            'removed_FP': int(np.sum(~y & ~candidate & baseline)),
            'new_FP': int(np.sum(~y & candidate & ~baseline))}

class PixelHistogram:
    """Streaming shared-range uniform bins; region PRO weights each8-connected region equally."""
    def __init__(self, lo, hi, bins):
        self.lo, self.hi, self.bins = float(lo), float(hi), bins
        self.positive = np.zeros(bins, dtype=np.int64)
        self.negative = np.zeros(bins, dtype=np.int64)
        self.region_mass = np.zeros(bins, dtype=np.float64)
        self.regions = 0
    def add(self, scores, gt, region_weights, regions):
        a = np.asarray(scores, dtype=np.float64)
        scale = (self.bins - 1) / (self.hi - self.lo) if self.hi > self.lo else 0
        idx = np.clip(((a - self.lo) * scale).astype(np.int64), 0, self.bins - 1)
        self.positive += np.bincount(idx[gt], minlength=self.bins)
        self.negative += np.bincount(idx[~gt], minlength=self.bins)
        if regions:
            self.region_mass += np.bincount(idx[gt], weights=region_weights, minlength=self.bins)
            self.regions += regions
    def result(self):
        active = (self.positive + self.negative) > 0
        pos, neg = self.positive[active][::-1], self.negative[active][::-1]
        mass = self.region_mass[active][::-1]
        tp, fp = np.cumsum(pos), np.cumsum(neg)
        require(len(tp) > 0 and tp[-1] > 0 and fp[-1] > 0 and self.regions > 0, 'Pixel classes/regions absent')
        tpr, fpr = np.r_[0., tp / tp[-1]], np.r_[0., fp / fp[-1]]
        pro = np.r_[0., np.cumsum(mass) / self.regions]
        def aupro(limit):
            dx = np.diff(fpr)
            keep = (dx > 0) & (fpr[:-1] < limit)
            x0, x1, y0 = fpr[:-1][keep], np.minimum(fpr[1:][keep], limit), pro[:-1][keep]
            y1 = y0 + np.diff(pro)[keep] * (x1 - x0) / dx[keep]
            return float(np.sum((x1 - x0) * (y0 + y1) * .5) / limit)
        return {'pixel_auroc': float(np.sum(np.diff(fpr) * (tpr[:-1] + tpr[1:]) * .5)),
                'pixel_ap': float(np.sum((pos / tp[-1]) * tp / (tp + fp))),
                'aupro_005': aupro(.05), 'aupro_030': aupro(.30),
                'regions': int(self.regions), 'anomaly_pixels': int(tp[-1]), 'normal_pixels': int(fp[-1]),
                'histogram_bins': self.bins, 'score_bin_width': (self.hi - self.lo) / (self.bins - 1)}

def components(gt):
    cc, number = connected_components(gt, np.ones((3, 3), dtype=np.uint8))
    areas = np.bincount(cc.ravel(), minlength=number + 1)
    weights = 1. / areas[cc[gt]] if number else np.empty(0, dtype=float)
    return cc, number, areas, weights

def make_maps(raw, scales):
    w, h, low = [np.asarray(raw[j], dtype=np.float32) for j in range(3)]
    return {'W': w, 'H': h, 'L': low,
            'HF': (.5 * w / scales['W']['iqr'] + .5 * h / scales['H']['iqr']).astype(np.float32),
            'LF': (.5 * w / scales['W']['iqr'] + .5 * low / scales['L']['iqr']).astype(np.float32)}

def evaluate_pixels(rawmaps, record_indices, mask_lookup, labels, scales, pixel_thresholds):
    limits = {a: [math.inf, -math.inf] for a in MAP_ARMS}
    for index in record_indices:
        for arm, m in make_maps(rawmaps[index], scales).items():
            limits[arm][0] = min(limits[arm][0], float(m.min()))
            limits[arm][1] = max(limits[arm][1], float(m.max()))
    hists = {(arm, bins): PixelHistogram(*limits[arm], bins) for arm in MAP_ARMS for bins in HIST_BINS}
    counts = {a: dict(regions=0, hit=0, coverage=0., small_n=0, small_hit=0, small_coverage=0.,
                      normal_pixels=0, normal_hit=0, abnormal_bg_pixels=0, abnormal_bg_hit=0) for a in MAP_ARMS}
    for index in record_indices:
        gt = mask_lookup(index)
        cc, number, areas, weights = components(gt)
        for arm, m in make_maps(rawmaps[index], scales).items():
            for bins in HIST_BINS:
                hists[arm, bins].add(m, gt, weights, number)
            prediction = m > pixel_thresholds[arm]
            c = counts[arm]
            if labels[index]:
                c['abnormal_bg_pixels'] += int((~gt).sum())
                c['abnormal_bg_hit'] += int((prediction & ~gt).sum())
            else:
                c['normal_pixels'] += gt.size
                c['normal_hit'] += int(prediction.sum())
            if number:
                hits = np.bincount(cc[prediction & gt], minlength=number + 1)[1:]
                cov = hits / areas[1:]
                small = areas[1:] <= 196
                c['regions'] += number
                c['hit'] += int((hits > 0).sum())
                c['coverage'] += float(cov.sum())
                c['small_n'] += int(small.sum())
                c['small_hit'] += int((hits[small] > 0).sum())
                c['small_coverage'] += float(cov[small].sum())
    result, sensitivities = [], []
    for arm in MAP_ARMS:
        lowres = hists[arm, HIST_BINS[0]].result()
        highres = hists[arm, HIST_BINS[1]].result()
        differences = {k: abs(lowres[k] - highres[k]) for k in ('pixel_ap', 'pixel_auroc', 'aupro_005', 'aupro_030')}
        sensitivities.append({'arm': arm, 'absolute_differences': differences, 'pass': max(differences.values()) < HIST_TOL})
        c = counts[arm]
        metrics = {**highres, 'arm': arm, 'pixel_threshold': pixel_thresholds[arm],
                   'component_any_hit': c['hit'] / c['regions'], 'component_mean_coverage': c['coverage'] / c['regions'],
                   'small_components': c['small_n'],
                   'small_any_hit': c['small_hit'] / c['small_n'] if c['small_n'] else None,
                   'small_mean_coverage': c['small_coverage'] / c['small_n'] if c['small_n'] else None,
                   'normal_pixel_fpr': c['normal_hit'] / c['normal_pixels'],
                   'anomalous_background_fpr': c['abnormal_bg_hit'] / c['abnormal_bg_pixels'],
                   'counts': c, 'low_resolution_metrics': lowres}
        result.append(metrics)
    return result, sensitivities


IMAGE_KEYS = ('recall', 'fpr', 'auroc', 'ap')
PIXEL_KEYS = ('pixel_ap', 'pixel_auroc', 'aupro_005', 'aupro_030', 'component_any_hit',
              'component_mean_coverage', 'small_any_hit', 'small_mean_coverage',
              'normal_pixel_fpr', 'anomalous_background_fpr')

def csv_write(path, rows):
    keys = sorted(set().union(*(r.keys() for r in rows)))
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, keys); writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in row.items()})

def macro(rows, arms, keys):
    def mean(values):
        usable = [v for v in values if v is not None]
        return float(np.mean(usable)) if usable else None
    return {a: {k: mean([r[k] for r in rows if r['arm'] == a]) for k in keys} for a in arms}

def summarize_slice(image_rows, pixel_rows):
    return {'image': macro(image_rows, ALL_ARMS, IMAGE_KEYS),
            'pixel': macro(pixel_rows, MAP_ARMS, PIXEL_KEYS)}

def gate_for_slice(image_rows, pixel_rows):
    value = summarize_slice(image_rows, pixel_rows)
    detection = {}
    for ref in ('AD_P', 'W_same_readout'):
        a, b = value['image']['HiFusion'], value['image'][ref]
        delta = {k: a[k] - b[k] for k in IMAGE_KEYS}
        noninferior = delta['recall'] >= -1e-12 and delta['fpr'] <= 1e-12 and delta['auroc'] >= -1e-12
        strict = delta['recall'] > 1e-12 or delta['fpr'] < -1e-12 or delta['auroc'] > 1e-12
        detection[ref] = {'deltas': delta, 'noninferior': noninferior, 'strict_gain': strict, 'pass': noninferior and strict}
    a, b = value['pixel']['HF'], value['pixel']['W']
    delta = {k: None if a[k] is None or b[k] is None else a[k] - b[k] for k in PIXEL_KEYS}
    noninferior = delta['pixel_ap'] >= -1e-12 and delta['aupro_005'] >= -1e-12
    strict = delta['pixel_ap'] > 1e-12 or delta['aupro_005'] > 1e-12
    localization = {'deltas': delta, 'noninferior': noninferior, 'strict_gain': strict, 'pass': noninferior and strict}
    return {'detection': detection, 'localization': localization,
            'pass': all(v['pass'] for v in detection.values()) and localization['pass']}

def stability_analysis(image_rows, pixel_rows, histogram_pass):
    conditions = {condition: gate_for_slice([r for r in image_rows if r['condition'] == condition],
                                            [r for r in pixel_rows if r['condition'] == condition]) for condition in CONDITIONS}
    seeds = {str(seed): gate_for_slice([r for r in image_rows if r['seed'] == seed],
                                       [r for r in pixel_rows if r['seed'] == seed]) for seed in SEEDS}
    classes = {cls: gate_for_slice([r for r in image_rows if r['class_name'] == cls],
                                   [r for r in pixel_rows if r['class_name'] == cls]) for cls in CLASSES}
    cells = []
    for cls in CLASSES:
        for seed in SEEDS:
            for condition in CONDITIONS:
                def selected(r):
                    return r['class_name'] == cls and r['seed'] == seed and r['condition'] == condition
                cells.append({'class_name': cls, 'seed': seed, 'condition': condition,
                              **gate_for_slice([r for r in image_rows if selected(r)], [r for r in pixel_rows if selected(r)])})
    directions = {}
    for ref in ('AD_P', 'W_same_readout'):
        for key in IMAGE_KEYS:
            values = np.array([g['detection'][ref]['deltas'][key] for g in cells])
            oriented = -values if key == 'fpr' else values
            worst_index = int(np.argmin(oriented))
            directions['image_HiFusion_minus_' + ref + '_' + key] = {
                'better': int(np.sum(oriented > 1e-12)), 'equal': int(np.sum(np.abs(oriented) <= 1e-12)),
                'worse': int(np.sum(oriented < -1e-12)), 'worst_raw_delta': float(values[worst_index]),
                'worst_group': {k: cells[worst_index][k] for k in ('class_name', 'seed', 'condition')}}
    for key in ('pixel_ap', 'aupro_005', 'aupro_030'):
        values = np.array([g['localization']['deltas'][key] for g in cells])
        worst_index = int(np.argmin(values))
        directions['pixel_HF_minus_W_' + key] = {
            'better': int(np.sum(values > 1e-12)), 'equal': int(np.sum(np.abs(values) <= 1e-12)),
            'worse': int(np.sum(values < -1e-12)), 'worst_raw_delta': float(values[worst_index]),
            'worst_group': {k: cells[worst_index][k] for k in ('class_name', 'seed', 'condition')}}
    aggregate = gate_for_slice(image_rows, pixel_rows)
    strict_pass = histogram_pass and aggregate['pass'] and all(g['pass'] for grouping in (conditions, seeds, classes) for g in grouping.values())
    # A separate, stronger statement avoids implying all72 cells improve when only averaged slices do.
    universal_pass = strict_pass and all(g['pass'] for g in cells)
    status = ('STABLE_ACROSS_PREDEFINED_MACRO_SLICES' if strict_pass else
              'AVERAGE_GAIN_WITH_HETEROGENEITY' if histogram_pass and aggregate['pass'] and conditions['clean']['pass'] else
              'NO_GO_CURRENT_VERSION')
    return {'status': status, 'all4_macro': aggregate, 'by_condition': conditions, 'by_seed_all4': seeds,
            'by_class_all4': classes, 'cells': cells, 'cells_passing': sum(g['pass'] for g in cells),
            'cells_total': len(cells), 'metric_direction_counts_and_worst_groups': directions, 'strict_stability_pass': strict_pass,
            'all72_cells_pass': universal_pass, 'histogram_pass': histogram_pass,
            'interpretation': 'Fixed development-cohort descriptive gates, not statistical equivalence or independent confirmation.'}

def bootstrap_weighted(y, scores, threshold, weights):
    """Exact tie-aware metrics for paired multinomial bootstrap image-ID weights."""
    y = np.asarray(y, dtype=bool); scores = np.asarray(scores, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    positive_n, negative_n = w[:, y].sum(axis=1), w[:, ~y].sum(axis=1)
    require(np.all(positive_n > 0) and np.all(negative_n > 0), 'Bootstrap requires both labels')
    pred = scores > threshold
    recall = w[:, y & pred].sum(axis=1) / positive_n
    fpr = w[:, ~y & pred].sum(axis=1) / negative_n
    order = np.argsort(-scores, kind='mergesort')
    yy, ss, ww = y[order], scores[order], w[:, order]
    ends = np.r_[np.flatnonzero(np.diff(ss)), len(ss) - 1]
    tp = np.cumsum(ww * yy[None, :], axis=1)[:, ends]
    fp = np.cumsum(ww * (~yy)[None, :], axis=1)[:, ends]
    dtp = np.diff(np.c_[np.zeros(len(w)), tp], axis=1)
    ap = np.sum(np.divide(dtp, positive_n[:, None]) * np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0), axis=1)
    tpr, fpr_curve = tp / positive_n[:, None], fp / negative_n[:, None]
    auc = np.sum(np.diff(np.c_[np.zeros(len(w)), fpr_curve], axis=1) * (np.c_[np.zeros(len(w)), tpr][:, :-1] + tpr) * .5, axis=1)
    return {'recall': recall, 'fpr': fpr, 'auroc': auc, 'ap': ap}

def bootstrap(group_data):
    rng = np.random.default_rng(BOOT_SEED)
    comparisons = [('HiFusion', ref) for ref in ('AD_P', 'W_same_readout', 'LoFusion')]
    scopes = ('all4',) + CONDITIONS
    values = {scope: {arm: {k: np.zeros(BOOTSTRAPS) for k in IMAGE_KEYS} for arm in ALL_ARMS} for scope in scopes}
    scope_n = {scope: 0 for scope in scopes}
    for cls in CLASSES:
        selected = [g for g in group_data if g['class_name'] == cls]
        reference = selected[0]
        original_ids = reference['images']; y = reference['labels']
        weights = np.zeros((BOOTSTRAPS, len(y)), dtype=np.int32)
        for lab in (False, True):
            loc = np.flatnonzero(y == lab)
            weights[:, loc] = rng.multinomial(len(loc), np.repeat(1. / len(loc), len(loc)), size=BOOTSTRAPS)
        for g in selected:
            require(g['images'] == original_ids and np.array_equal(g['labels'], y), 'Bootstrap image IDs/labels must align across seeds and conditions')
            for arm in ALL_ARMS:
                metrics = bootstrap_weighted(y, g['scores'][arm], g['thresholds'][arm], weights)
                for scope in ('all4', g['condition']):
                    for key in IMAGE_KEYS:
                        values[scope][arm][key] += metrics[key]
            for scope in ('all4', g['condition']):
                scope_n[scope] += 1
    def describe(v):
        return {'low95': float(np.quantile(v, .025)), 'high95': float(np.quantile(v, .975)), 'mean_bootstrap': float(v.mean())}
    result = {}
    for scope in scopes:
        result[scope] = {f'{arm}_minus_{ref}': {key: describe((values[scope][arm][key] - values[scope][ref][key]) / scope_n[scope]) for key in IMAGE_KEYS}
                         for arm, ref in comparisons}
    return {'intervals': result, 'draws': BOOTSTRAPS, 'seed': BOOT_SEED,
            'unit': 'original image ID, class/label stratified, same multinomial weights shared across all arms/seeds/conditions',
            'limitation': 'Conditional development intervals, no selection correction; CI spanning zero does not establish equivalence; no pixel CI.'}

def plan():
    return {'status': 'FROZEN_BEFORE_RESULTS', 'created_unix': time.time(), 'source_sha256': sha256(__file__),
            'scope': {'classes': list(CLASSES), 'seeds': list(SEEDS), 'K': 4, 'conditions': list(CONDITIONS),
                      'normal_fit_each': 50, 'normal_threshold_each': 50, 'normal_calibration_condition': 'clean',
                      'test_counts': TEST_COUNTS, 'test_decisions_each_arm': 11520},
            'arms': list(ALL_ARMS), 'primary_candidate': 'HiFusion', 'map_arms': list(MAP_ARMS),
            'top_fraction': .01, 'rendered_top_count': TOP_COUNT, 'native_AD_top_count': 10,
            'fit': 'linear median/IQR from clean50 fit normals, fail degenerate IQR, no epsilon rescue',
            'AD_P': 'fresh matched native whole top10 mean plus rendered wholemax standardized separately on cleanfit50, max fusion',
            'other_image_P': 'max(cleanfit50 standardized rendered448 top1% mean, standardized rendered448max)',
            'map_fusion': 'float32 0.5*W/sW+0.5*H/sH or L/sL; s=IQR of cleanfit50 map top1% mean, no centering',
            'threshold': 'independent clean50 normals sorted index48, strict score>threshold, fixed across conditions',
            'pixel_threshold': 'independent clean50 per-map max sorted index48, strict>, fixed across conditions',
            'geometry': 'all pixel metrics share transformed original GT then nearest448; 8-connected; small<=196pixels at448',
            'evaluation_input_schema': 'sealed evaluation/index.json3840 condition/image/class_name/label/GTmetadata rows aligned with masks.npz; original labels from clean960 and checked identical across conditions',
            'shift_label_policy': 'original image label retained for detection, zero-visible-mask anomaly count explicitly reported',
            'histogram_bins': list(HIST_BINS), 'histogram_absolute_sensitivity_required_below': HIST_TOL,
            'pixel_metrics': 'pooled per class/seed/condition AP/AUROC/equal-region AUPRO(.05,.30); equalcell macro',
            'bootstrap': {'draws': BOOTSTRAPS, 'seed': BOOT_SEED, 'unit': 'original image ID class/label stratified and shared across seeds/conditions',
                          'comparisons': ['HiFusion-AD_P', 'HiFusion-W_same_readout', 'HiFusion-LoFusion'], 'scopes': ['all4'] + list(CONDITIONS)},
            'gate': {'detection': 'HiFusion Recall>=AD_P and W_same_readout, FPR<=both, AUROC>=both; at least one strict favorable metric versus each',
                     'localization': 'HF PixelAP>=W and AUPRO.05>=W, at least one strict; histogram sensitivity pass in every cell/arm',
                     'average_gain': 'clean and all4 macro pass',
                     'strict_stability': 'all4 macro, eachcondition macro, eachseedall4, eachclassall4 pass',
                     'universal_cell_claim': 'additional all72 class/seed/condition cells pass; report count even if false',
                     'numerical_comparison_tolerance': 1e-12,
                     'interpretation': 'descriptive development gates, not equivalence tests or course scoring rules'},
            'cohort_reporting': 'repeatedpilot capsules/cashew seed17 clean2cells; remaining70; fournewcropclasses48; seeds29/4348, descriptive only no selected replacement for fullscope',
            'detail_attribution': 'HiFusion versus LoFusion reported separately; HiFusion remains fixed candidate; no post-result winner switch',
            'post_result_tuning': 'not allowed in this version; no weights, masks, threshold, condition-specific recalibration, or selected cohort changes'}

def cohort_summaries(image_rows, pixel_rows):
    definitions = {
        'repeated_pilot_2cells': lambda r: r['class_name'] in ('capsules', 'cashew') and r['seed'] == 17 and r['condition'] == 'clean',
        'expansion_remaining_70cells': lambda r: not (r['class_name'] in ('capsules', 'cashew') and r['seed'] == 17 and r['condition'] == 'clean'),
        'four_classes_not_in_crop_pilot_48cells': lambda r: r['class_name'] not in ('capsules', 'cashew'),
        'seeds29_43_all_classes_48cells': lambda r: r['seed'] in (29, 43),
    }
    result = {}
    for name, select in definitions.items():
        im, px = [r for r in image_rows if select(r)], [r for r in pixel_rows if select(r)]
        result[name] = {'class_seed_condition_cells': len(im) // len(ALL_ARMS),
                        'macro': summarize_slice(im, px), 'descriptive_gate': gate_for_slice(im, px)}
    return result

def seed_spread(image_rows, pixel_rows):
    result = {}
    for condition in ('all4',) + CONDITIONS:
        selected_i = [r for r in image_rows if condition == 'all4' or r['condition'] == condition]
        selected_p = [r for r in pixel_rows if condition == 'all4' or r['condition'] == condition]
        seed_values = [summarize_slice([r for r in selected_i if r['seed'] == seed], [r for r in selected_p if r['seed'] == seed]) for seed in SEEDS]
        result[condition] = {}
        for kind, arms, keys in (('image', ALL_ARMS, IMAGE_KEYS), ('pixel', MAP_ARMS, PIXEL_KEYS)):
            result[condition][kind] = {}
            for arm in arms:
                result[condition][kind][arm] = {}
                for key in keys:
                    vals = [v[kind][arm][key] for v in seed_values]
                    result[condition][kind][arm][key] = {'mean': float(np.mean(vals)), 'sample_std': float(np.std(vals, ddof=1)), 'by_seed': dict(zip(map(str, SEEDS), vals))} if all(v is not None for v in vals) else None
    return result

def artifact_hashes(receipt):
    value = receipt.get('artifacts', receipt.get('sha256', {}))
    return {rel: item['sha256'] if isinstance(item, dict) else item for rel, item in value.items()}

def verify_files(root, receipt, required):
    hashes, verified = artifact_hashes(receipt), {}
    for rel in required:
        require(rel in hashes, 'Missing sealed artifact: ' + rel)
        actual = sha256(root / rel)
        require(actual == hashes[rel], 'Artifact hash mismatch: ' + str(root / rel))
        verified[rel] = actual
    return verified

def group_key(cls, seed):
    return f'{cls}_s{seed}'

def manifest_class(manifest, cls):
    return manifest['classes'][cls]

def reference_ids(mclass, seed):
    refs = mclass['references']
    if isinstance(refs, dict):
        return refs[str(seed)] if str(seed) in refs else refs[f's{seed}']
    raise ValueError('Manifest must bind reference IDs separately by seed')

def verify_group(root, cls, seed, manifest):
    directory = root / 'groups' / group_key(cls, seed)
    receipt = read_json(directory / 'score_receipt.json')
    require(receipt.get('status') in ('SCORES_SEALED', 'COMPLETE_SEALED', 'COMPLETE_VERIFIED'), 'Unsealed group')
    require(receipt.get('protocol_sha256') == sha256(root / 'protocol.json'), 'Group protocol differs from root protocol')
    require(receipt.get('source_sha256') == read_json(root / 'protocol.json')['source_sha256'], 'Group producer source differs from frozen protocol')
    required = ('rawmaps.npy', 'native_top.npy', 'index.json', 'scores.json', 'parameters.json')
    verified = verify_files(directory, receipt, required)
    index, score_rows = as_rows(read_json(directory / 'index.json')), as_rows(read_json(directory / 'scores.json'))
    count = 100 + 4 * TEST_COUNTS[cls]
    require(receipt.get('records') == count, 'Group receipt record count mismatch')
    require(len(index) == len(score_rows) == count, 'Incorrect record count for ' + group_key(cls, seed))
    require(all(r['class_name'] == cls and int(r['seed']) == seed for r in index), 'Class/seed mismatch')
    index_keys = [(r['image'], r['condition'], r['group']) for r in index]
    require(len(set(index_keys)) == count, 'Duplicate condition/image/group')
    require(index_keys == [(r['image'], r['condition'], r['group']) for r in score_rows], 'Score/index alignment mismatch')
    require(all(r['condition'] in CONDITIONS and r['group'] in ('normal_fit', 'normal_threshold', 'test') for r in index), 'Unknown group/condition')
    require(all(r['condition'] == 'clean' for r in index if r['group'] != 'test'), 'Calibration must be clean only')
    mclass = manifest_class(manifest, cls)
    fi = np.array([i for i, r in enumerate(index) if r['group'] == 'normal_fit'], dtype=int)
    ti = np.array([i for i, r in enumerate(index) if r['group'] == 'normal_threshold'], dtype=int)
    require(len(fi) == len(ti) == 50, 'Need50 fit+50 threshold normals')
    for label, ids in (('normal_fit', fi), ('normal_threshold', ti)):
        require(set(mclass[label]) == {index[i]['image'] for i in ids}, 'Manifest calibration mismatch')
    refs = reference_ids(mclass, seed)
    require(len(refs) == len(set(refs)) == 4, 'Needfour unique reference images')
    require(not set(refs).intersection(r['image'] for r in index), 'Reference/eval overlap')
    require(not set(mclass['normal_fit']).intersection(mclass['normal_threshold']), 'Fit/threshold overlap')
    require(not set(mclass['normal_fit'] + mclass['normal_threshold']).intersection(mclass['test']), 'Calibration/test overlap')
    for condition in CONDITIONS:
        ids = [i for i, r in enumerate(index) if r['group'] == 'test' and r['condition'] == condition]
        require(len(ids) == TEST_COUNTS[cls] and {index[i]['image'] for i in ids} == set(mclass['test']), 'Test cohort mismatch')
    rawmaps = np.load(directory / 'rawmaps.npy', mmap_mode='r', allow_pickle=False)
    require(rawmaps.shape == (count, 3, 448, 448) and rawmaps.dtype == np.float32, 'Wrong rawmaps geometry/dtype')
    native_top = np.load(directory / 'native_top.npy', allow_pickle=False)
    require(native_top.shape == (count,) and native_top.dtype == np.float64 and np.isfinite(native_top).all(), 'Invalid native top features')
    parameters = read_json(directory / 'parameters.json')
    normal_top = np.array([[readout(rawmaps[i, j])[0] for j in range(3)] for i in fi])
    scales = {arm: robust_fit(normal_top[:, j]) for j, arm in enumerate(('W', 'H', 'L'))}
    for arm in ('W', 'H', 'L'):
        for key in ('median', 'iqr'):
            require(np.isclose(scales[arm][key], parameters['scales'][arm][key], rtol=1e-6, atol=1e-8), 'Scale mismatch')
    top = {arm: np.zeros(count) for arm in MAP_ARMS}
    maxima = {arm: np.zeros(count) for arm in MAP_ARMS}
    for i in range(count):
        for arm, array in make_maps(rawmaps[i], scales).items():
            top[arm][i], maxima[arm][i] = readout(array)
    del rawmaps
    scores, thresholds, pixel_thresholds, verifications = {}, {}, {}, []
    for arm in ALL_ARMS:
        map_arm = 'W' if arm == 'AD_P' else ARM_MAP[arm]
        feature = native_top if arm == 'AD_P' else top[map_arm]
        independently_scored, fit = p_scores(feature, maxima[map_arm], fi)
        producer = np.array([r.get('scores', r)[arm] for r in score_rows], dtype=np.float64)
        require(np.isfinite(producer).all(), 'Nonfinite producer score')
        err = float(np.max(np.abs(independently_scored - producer)))
        require(np.allclose(independently_scored, producer, rtol=2e-5, atol=2e-5), 'Producer P mismatch: ' + arm)
        threshold = rank_threshold(independently_scored[ti])
        require(np.isclose(threshold, parameters['arms'][arm]['threshold'], rtol=2e-5, atol=2e-5), 'Producer threshold mismatch')
        require(np.array_equal(independently_scored > threshold, producer > parameters['arms'][arm]['threshold']), 'Producer decision mismatch')
        for feature_name in ('top', 'max'):
            for key in ('median', 'iqr'):
                require(np.isclose(fit[feature_name][key], parameters['arms'][arm][feature_name][key], rtol=2e-5, atol=2e-5), 'Producer P fit mismatch')
        scores[arm], thresholds[arm] = independently_scored, threshold
        pixel_thresholds[map_arm] = rank_threshold(maxima[map_arm][ti])
        verifications.append({'class_name': cls, 'seed': seed, 'arm': arm, 'max_abs_error': err,
                              'independent_fit': fit, 'threshold': threshold, 'all_decisions_identical': True})
    return {'class_name': cls, 'seed': seed, 'directory': directory, 'index': index,
            'scores': scores, 'thresholds': thresholds, 'pixel_thresholds': pixel_thresholds,
            'scales': scales, 'verifications': verifications, 'verified_artifacts': verified}

def run(root):
    started = time.time()
    frozen = read_json(root / 'evaluation_plan.json')
    require(frozen['source_sha256'] == sha256(__file__), 'Evaluator source differs from frozen plan')
    out = root / 'evaluation/results'
    require(not out.exists(), 'Results already exist; no overwrite')
    receipt = read_json(root / 'score_receipt.json')
    require(receipt.get('status') in ('SCORES_SEALED', 'COMPLETE_SEALED', 'COMPLETE_VERIFIED'), 'Root scores not sealed')
    verified_root = verify_files(root, receipt, ('protocol.json', 'assets/manifest.json', 'evaluationinput_seal.json'))
    expected_groups = {group_key(cls, seed) for cls in CLASSES for seed in SEEDS}
    require(set(receipt['groups']) == expected_groups, 'Root seal must contain exactly18 groups')
    for name, value in receipt['groups'].items():
        rel = value.get('receipt', f'groups/{name}/score_receipt.json') if isinstance(value, dict) else f'groups/{name}/score_receipt.json'
        expected_hash = value['sha256'] if isinstance(value, dict) else value
        require(rel == f'groups/{name}/score_receipt.json' and sha256(root / rel) == expected_hash, 'Group receipt mismatch')
        verified_root[rel] = expected_hash
    # Evaluation payload bytes are hashed but never parsed until all independent scoring checks pass.
    seal_path = root / 'evaluationinput_seal.json'
    seal = read_json(seal_path)
    require(read_json(root / 'protocol.json')['evaluationinput_seal_sha256'] == sha256(seal_path), 'Evaluation input seal differs from prefrozen protocol')
    required_eval = ('evaluation/index.json', 'evaluation/masks.npz')
    verified_eval = verify_files(root, seal, required_eval)
    manifest = read_json(root / 'assets/manifest.json')
    require(set(manifest['classes']) == set(CLASSES), 'Wrong manifest classes')
    all_groups, score_verifications = [], []
    for cls in CLASSES:
        for seed in SEEDS:
            item = verify_group(root, cls, seed, manifest)
            all_groups.append(item); score_verifications.extend(item['verifications'])
            print(json.dumps({'stage': 'independent_score_check', 'group': group_key(cls, seed), 'seconds': time.time() - started}), flush=True)
    # Real labels and GT are first parsed here, after global seals and every score/threshold check.
    mask_index = as_rows(read_json(root / 'evaluation/index.json'))
    lab_rows = [r for r in mask_index if r['condition'] == 'clean']
    lab_dict = {r['image']: r['label'] for r in lab_rows}
    require(len(lab_rows) == len(lab_dict) == 960 and all(v in (0, 1, False, True) for v in lab_dict.values()), 'Need960 unique binary test labels')
    test_ids = {im for cls in CLASSES for im in manifest['classes'][cls]['test']}
    require(set(lab_dict) == test_ids, 'Label/test cohort mismatch')
    require(all(r['label'] in (0, 1, False, True) and r['label'] == lab_dict.get(r['image']) for r in mask_index), 'Original image labels changed across conditions')
    image_class = {im: cls for cls in CLASSES for im in manifest['classes'][cls]['test']}
    require(all(r['class_name'] == image_class.get(r['image']) for r in mask_index), 'Mask index class mismatch')
    mask_keys = [(r['condition'], r['image']) for r in mask_index]
    require(len(mask_keys) == len(set(mask_keys)) == 3840 and set(mask_keys) == {(condition, im) for condition in CONDITIONS for im in test_ids}, 'Mask/index cohort mismatch')
    masks = np.load(root / 'evaluation/masks.npz', allow_pickle=False)['masks']
    require(masks.shape == (3840, 448, 448) and masks.dtype in (np.bool_, np.uint8), 'InvalidGT geometry/dtype')
    require(np.isin(masks, [0, 1]).all(), 'NonbinaryGT')
    mask_loc = {key: i for i, key in enumerate(mask_keys)}
    transform_audit = {}
    for condition in CONDITIONS:
        selected = [r for r in mask_index if r['condition'] == condition]
        for r in selected:
            require(int(masks[mask_loc[condition, r['image']]].sum()) == r['mask448_pixels'], 'Mask payload/count metadata mismatch')
            require(bool(r['native_mask_pixels']) == bool(r['label']), 'Original nativeGT/image-label mismatch')
            expected_shift = (round(12 * r['width'] / 448), round(-8 * r['height'] / 448)) if condition == 'shift_12_m8' else (0, 0)
            require((r['dx'], r['dy']) == expected_shift, 'GT shift metadata mismatch')
        transform_audit[condition] = {
            'images': len(selected), 'original_native_positive_pixels': sum(r['native_mask_pixels'] for r in selected),
            'transformed_native_positive_pixels': sum(r['transformed_native_mask_pixels'] for r in selected),
            'rendered448_positive_pixels': sum(r['mask448_pixels'] for r in selected),
            'original_native_components': sum(r['native_components'] for r in selected),
            'original_components_represented_after_transform': sum(r['transformed_native_represented_components'] for r in selected),
            'original_components_disappeared_after_transform': sum(r['transformed_native_disappeared_components'] for r in selected),
            'images_with_disappeared_original_components': [r['image'] for r in selected if r['transformed_native_disappeared_components'] > 0],
            'interpretation': 'Original component identities can disappear or be reflected at the boundary; pixel metrics use components of the final448 mask.'}
    visibility = {condition: {'anomalies_empty_gt': [], 'normal_nonempty_gt': []} for condition in CONDITIONS}
    for condition, im in mask_keys:
        visible = bool(masks[mask_loc[condition, im]].any())
        if lab_dict[im] and not visible:
            visibility[condition]['anomalies_empty_gt'].append(im)
        if not lab_dict[im] and visible:
            visibility[condition]['normal_nonempty_gt'].append(im)
    require(not any(v['normal_nonempty_gt'] for v in visibility.values()), 'Normal image has positive GT')
    for condition in ('dim_070', 'bright_130'):
        for im in test_ids:
            require(np.array_equal(masks[mask_loc['clean', im]], masks[mask_loc[condition, im]]), 'Lighting transform changedGT')
    image_rows, pixel_rows, transition_rows, sensitivities, bootstrap_groups = [], [], [], [], []
    for item in all_groups:
        cls, seed, index = item['class_name'], item['seed'], item['index']
        labels = np.array([bool(lab_dict[r['image']]) if r['group'] == 'test' else False for r in index])
        rawmaps = np.load(item['directory'] / 'rawmaps.npy', mmap_mode='r', allow_pickle=False)
        for condition in CONDITIONS:
            ids = np.array(sorted((i for i, r in enumerate(index) if r['group'] == 'test' and r['condition'] == condition), key=lambda i: index[i]['image']), dtype=int)
            yy = labels[ids]; preds = {}
            identity = {'class_name': cls, 'seed': seed, 'condition': condition}
            for arm in ALL_ARMS:
                image_rows.append({**identity, 'arm': arm, **detection_metrics(yy, item['scores'][arm][ids], item['thresholds'][arm])})
                preds[arm] = item['scores'][arm][ids] > item['thresholds'][arm]
            for arm in ARMS:
                for control in ('AD_P', 'W_same_readout'):
                    if arm != control:
                        transition_rows.append({**identity, 'arm': arm, 'control': control, **transitions(yy, preds[arm], preds[control])})
            pixels, sensitivity = evaluate_pixels(rawmaps, ids, lambda i: masks[mask_loc[condition, index[i]['image']]].astype(bool), labels, item['scales'], item['pixel_thresholds'])
            pixel_rows.extend({**identity, **r} for r in pixels)
            sensitivities.extend({**identity, **r} for r in sensitivity)
            bootstrap_groups.append({**identity, 'images': [index[i]['image'] for i in ids], 'labels': yy,
                                     'scores': {arm: item['scores'][arm][ids] for arm in ALL_ARMS}, 'thresholds': item['thresholds']})
            print(json.dumps({'stage': 'metrics', **identity, 'seconds': time.time() - started}), flush=True)
        del rawmaps
    histogram_pass = all(r['pass'] for r in sensitivities)
    stability = stability_analysis(image_rows, pixel_rows, histogram_pass)
    visibility_eligible = {c: not visibility[c]['anomalies_empty_gt'] for c in CONDITIONS}
    if not all(visibility_eligible.values()):
        stability['numeric_gate_status_before_visibility_check'] = stability['status']
        stability['status'] = 'INELIGIBLE_GT_VISIBILITY'
        stability['strict_stability_pass'] = False
        stability['all72_cells_pass'] = False
        for condition, eligible in visibility_eligible.items():
            stability['by_condition'][condition]['eligible'] = eligible
            if not eligible:
                stability['by_condition'][condition]['pass'] = False
                stability['by_condition'][condition]['ineligibility_reason'] = 'At least one original anomalous image has no visible transformedGT; no relabeling/exclusion.'
    summary = {'status': stability['status'], 'primary_candidate': 'HiFusion',
               'macro_all4': summarize_slice(image_rows, pixel_rows),
               'macro_by_condition': {c: summarize_slice([r for r in image_rows if r['condition'] == c], [r for r in pixel_rows if r['condition'] == c]) for c in CONDITIONS},
               'macro_by_seed': {str(seed): summarize_slice([r for r in image_rows if r['seed'] == seed], [r for r in pixel_rows if r['seed'] == seed]) for seed in SEEDS},
               'macro_by_class': {cls: summarize_slice([r for r in image_rows if r['class_name'] == cls], [r for r in pixel_rows if r['class_name'] == cls]) for cls in CLASSES},
               'seed_mean_and_sample_std': seed_spread(image_rows, pixel_rows),
               'predefined_expansion_cohorts': cohort_summaries(image_rows, pixel_rows),
               'GT_transform_audit': transform_audit,
               'stability': stability, 'GT_visibility': visibility, 'GT_visibility_eligible': visibility_eligible,
               'bootstrap': bootstrap(bootstrap_groups),
               'detail_attribution': {'comparison': 'HiFusion versus LoFusion, HF versusLF; fixedHiFusion candidate, no winner swap',
                   'all4_image_deltas': {k: macro(image_rows, ALL_ARMS, IMAGE_KEYS)['HiFusion'][k] - macro(image_rows, ALL_ARMS, IMAGE_KEYS)['LoFusion'][k] for k in IMAGE_KEYS},
                   'all4_pixel_deltas': {k: None if macro(pixel_rows, MAP_ARMS, PIXEL_KEYS)['HF'][k] is None else macro(pixel_rows, MAP_ARMS, PIXEL_KEYS)['HF'][k] - macro(pixel_rows, MAP_ARMS, PIXEL_KEYS)['LF'][k] for k in PIXEL_KEYS}},
               'limitations': ['Oldsix classes are development data, not independent confirmation.', 'K4 only; three reference seeds are paired repeats of the same960 images.', 'Pixel histogram estimates checked at65536/131072bins for everycell/arm; not exact unbinned ranking.', 'Small means area<=196 at448GT, not original-image area.', 'No pixel bootstrap CI; image CI conditional on this development cohort.']}
    out.mkdir(parents=True)
    write_json(out / 'summary.json', summary)
    write_json(out / 'histogram_sensitivity.json', sensitivities)
    write_json(out / 'independent_score_verification.json', score_verifications)
    csv_write(out / 'image_metrics.csv', image_rows)
    csv_write(out / 'pixel_metrics.csv', pixel_rows)
    csv_write(out / 'decision_transitions.csv', transition_rows)
    outputs = {p.name: sha256(p) for p in out.iterdir() if p.is_file()}
    write_json(out / 'evaluation_receipt.json', {'status': 'COMPLETE_VERIFIED' if histogram_pass else 'COMPLETE_HISTOGRAM_SENSITIVITY_FAILED',
               'created_unix': time.time(), 'elapsed_seconds': time.time() - started, 'source_sha256': sha256(__file__),
               'plan_sha256': sha256(root / 'evaluation_plan.json'), 'score_receipt_sha256': sha256(root / 'score_receipt.json'),
               'verified_root_artifacts': verified_root,
               'verified_group_artifacts': {group_key(i['class_name'], i['seed']): i['verified_artifacts'] for i in all_groups},
               'evaluation_input_seal_sha256': sha256(seal_path), 'evaluation_inputs': verified_eval,
               'metric_rows': {'image': len(image_rows), 'pixel': len(pixel_rows), 'histogram_sensitivity': len(sensitivities)},
               'outputs': outputs, 'new_GPU_work': False})
    print(json.dumps({'status': summary['status'], 'output': str(out), 'seconds': time.time() - started}, indent=2), flush=True)


def self_test():
    results = []
    def check(name, condition):
        require(condition, name); results.append(name)
    a = rank_metrics([0, 0, 1, 1], [.1, .2, .3, .4])
    check('perfect_ranks', a == {'auroc': 1., 'ap': 1.})
    a = rank_metrics([0, 1], [1., 1.])
    check('ties', a == {'auroc': .5, 'ap': .5})
    a = rank_metrics([0, 1, 0, 1], [4., 3., 2., 1.])
    check('imperfect_ranks', abs(a['auroc'] - .25) < 1e-12 and abs(a['ap'] - .5) < 1e-12)
    check('threshold_rank49_strict', rank_threshold(np.arange(50)) == 48 and np.sum(np.arange(50) > rank_threshold(np.arange(50))) == 1)
    try:
        robust_fit(np.ones(50))
    except ValueError:
        check('degenerate_iqr_rejected', True)
    else:
        check('degenerate_iqr_rejected', False)
    check('normal_linear_quantile', robust_fit(np.arange(50)) == {'median': 24.5, 'iqr': 24.5})
    v = np.zeros((448, 448)); v.ravel()[-TOP_COUNT:] = 2.
    check('top_floor2007', readout(v) == (2., 2.))
    gt = np.array([[1, 0], [0, 1]], dtype=bool)
    cc, n, areas, weights = components(gt)
    check('eight_connected_component', n == 1 and list(areas) == [2, 2])
    h = PixelHistogram(0, 1, 65536); h.add(gt.astype(float), gt, weights, n); r = h.result()
    check('perfect_pixel_metrics', all(abs(r[k] - 1) < 1e-12 for k in ('pixel_ap', 'pixel_auroc', 'aupro_005', 'aupro_030')))
    h = PixelHistogram(0, 0, 65536); h.add(np.zeros((2, 2)), gt, weights, n); r = h.result()
    check('constant_pixel_curve', r['pixel_ap'] == .5 and r['pixel_auroc'] == .5 and abs(r['aupro_005'] - .025) < 1e-12)
    p = np.array([True, False, False, True]); b = ~p
    check('decision_transitions', transitions([1, 1, 0, 0], p, b) == {'rescued_FN': 1, 'lost_TP': 1, 'removed_FP': 1, 'new_FP': 1})
    raw = np.ones((3, 2, 2)); scales = {a: {'iqr': j + 1} for j, a in enumerate(('W', 'H', 'L'))}
    check('uncentered_fusion', np.allclose(make_maps(raw, scales)['HF'], .75))
    # Weighted bootstrap must equal literal repeated-image evaluation including ties.
    yy = np.array([0, 0, 1, 1], dtype=bool); ss = np.array([.1, .4, .4, .7])
    ww = np.array([[1, 1, 1, 1], [2, 0, 0, 2], [0, 2, 1, 1]], dtype=int)
    bm = bootstrap_weighted(yy, ss, .4, ww)
    for draw in range(len(ww)):
        ix = np.repeat(np.arange(4), ww[draw])
        expected = detection_metrics(yy[ix], ss[ix], .4)
        check('weighted_bootstrap_equals_explicit_' + str(draw), all(abs(bm[k][draw] - expected[k]) < 1e-12 for k in IMAGE_KEYS))
    # Gates distinguish a positive average from consistent gain in every class.
    im, px = [], []
    for cls in CLASSES:
        for seed in SEEDS:
            for condition in CONDITIONS:
                base = {'class_name': cls, 'seed': seed, 'condition': condition}
                for arm in ALL_ARMS:
                    vals = dict(recall=.8, fpr=.05, auroc=.95, ap=.95)
                    if arm == 'HiFusion': vals.update(recall=.82, fpr=.04, auroc=.96, ap=.96)
                    im.append({**base, 'arm': arm, **vals})
                for arm in MAP_ARMS:
                    vals = {k: .5 for k in PIXEL_KEYS}
                    if arm == 'HF': vals.update(pixel_ap=.52, aupro_005=.52)
                    px.append({**base, 'arm': arm, **vals})
    stable = stability_analysis(im, px, True)
    check('uniform_slice_and_cell_gain', stable['strict_stability_pass'] and stable['all72_cells_pass'] and stable['cells_passing'] == 72)
    for row in px:
        if row['class_name'] == CLASSES[0] and row['arm'] == 'HF': row['pixel_ap'] = .49
    mixed = stability_analysis(im, px, True)
    check('one_class_regression_blocks_stability', mixed['status'] == 'AVERAGE_GAIN_WITH_HETEROGENEITY' and not mixed['strict_stability_pass'] and mixed['cells_passing'] == 60)
    return {'status': 'PASS', 'checks': results, 'count': len(results)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--self-test', action='store_true')
    mode.add_argument('--freeze-plan', action='store_true')
    mode.add_argument('--run', action='store_true')
    args = ap.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
    elif args.freeze_plan:
        result = self_test()
        require(not (args.root / 'evaluation_plan.json').exists(), 'Plan already frozen')
        require(not (args.root / 'score_receipt.json').exists(), 'Cannot initially freeze evaluator after score seal')
        args.root.mkdir(parents=True, exist_ok=True)
        write_json(args.root / 'evaluation_plan.json', {**plan(), 'self_test': result})
        print('Evaluation plan frozen without reading any real scores/labels.')
    else:
        run(args.root)

if __name__ == '__main__':
    main()
