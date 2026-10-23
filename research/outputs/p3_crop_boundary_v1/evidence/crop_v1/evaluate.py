#!/usr/bin/env python3
"""Frozen independent CPU evaluation of crop-v1. No torch, encoder, or GPU use.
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
CLASSES = ('capsules', 'cashew')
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

def macro(rows, arms, keys):
    return {a: {k: float(np.mean([r[k] for r in rows if r['arm'] == a and r[k] is not None]))
                for k in keys} for a in arms}

def bootstrap(test_by_class, labels, scores, thresholds):
    rng = np.random.default_rng(BOOT_SEED)
    comparisons = [(arm, ref) for arm in ARMS for ref in ('AD_P', 'W_same_readout') if arm != ref]
    keys = ('recall', 'fpr', 'auroc', 'ap')
    samples = {f'{a}_minus_{b}': {k: np.empty(BOOTSTRAPS) for k in keys} for a, b in comparisons}
    strata = {(cls, label): np.array([i for i in ids if labels[i] == label], dtype=int)
              for cls, ids in test_by_class.items() for label in (False, True)}
    for draw in range(BOOTSTRAPS):
        by_arm = {a: [] for a in ALL_ARMS}
        for cls in CLASSES:
            indices = np.concatenate([rng.choice(strata[cls, lab], len(strata[cls, lab]), replace=True) for lab in (False, True)])
            yy = labels[indices]
            for arm in ALL_ARMS:
                by_arm[arm].append(detection_metrics(yy, scores[arm][indices], thresholds[cls][arm]))
        values = {a: {k: np.mean([r[k] for r in by_arm[a]]) for k in keys} for a in ALL_ARMS}
        for a, b in comparisons:
            for k in keys:
                samples[f'{a}_minus_{b}'][k][draw] = values[a][k] - values[b][k]
    return {name: {k: {'low95': float(np.quantile(v, .025)), 'high95': float(np.quantile(v, .975)),
                       'mean_bootstrap': float(v.mean())} for k, v in metrics.items()} for name, metrics in samples.items()}

def plan():
    return {'status': 'FROZEN_BEFORE_RESULTS', 'created_unix': time.time(), 'source_sha256': sha256(__file__),
            'scope': {'classes': list(CLASSES), 'seed': 17, 'K': 4, 'condition': 'clean',
                      'normal_fit_each': 50, 'normal_threshold_each': 50, 'test_each': [160, 150]},
            'arms': list(ALL_ARMS), 'primary_candidate': 'HiFusion',
            'map_arms': list(MAP_ARMS), 'top_fraction': .01, 'top_count': TOP_COUNT,
            'fit': 'np.quantile linear median/IQR; FAIL if IQR<=1e-6*max(1,absmax), no epsilon rescue',
            'image_P': 'max(normal-fit standardized rendered448 top1%mean, standardized rendered448max)',
            'fusion': 'float32 arithmetic 0.5*W/sW+0.5*H/sH or L/sL; s=IQR of fit50 map top1% mean, no centering',
            'threshold': 'independent50 normals sorted index48, strict score>threshold',
            'pixel_threshold': 'per-map maximum on independent50 normals sorted index48, strict>',
            'GT': 'shared supplied bool448 GT; 8-connected; small<=196pixels at448, not original dimensions',
            'pixel_metrics': 'pooled perclass AP/AUROC/equal-region AUPRO(.05,.30); equalclass macro',
            'histogram_bins': list(HIST_BINS), 'histogram_absolute_sensitivity_required_below': HIST_TOL,
            'bootstrap': {'draws': BOOTSTRAPS, 'seed': BOOT_SEED, 'unit': 'image ID, class/label stratified, paired arms',
                          'interpretation': 'conditional development intervals, no selection correction or independent confirmation'},
            'gate': {'detection': 'HiFusion macroRecall>=AD_P and W_same_readout; macroFPR<=both; AUROC>=both; strict at least one favorable detection metric versus each control',
                     'localization': 'HF PixelAP>=W and AUPRO.05>=W, at least one strict; histogram sensitivity pass',
                     'limitations': 'two development classes, one seed, clean only; not a universal performance claim'},
            'detail_attribution': 'separate flag: HiFusion imageAUROC>=LoFusion and HF PixelAP>=LF; not evidence of generalization or original-detail effect alone',
            'post_result_tuning': 'not allowed in this version; no control-selected winner replacing HiFusion'}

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
    return {'status': 'PASS', 'checks': results, 'count': len(results)}

def csv_write(path, rows):
    keys = sorted(set().union(*(r.keys() for r in rows)))
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, keys); writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in row.items()})

def run(root):
    started = time.time()
    frozen = read_json(root / 'evaluation_plan.json')
    require(frozen['source_sha256'] == sha256(__file__), 'Evaluator source differs from frozen plan')
    receipt = read_json(root / 'score_receipt.json')
    require(receipt.get('status') in ('SCORES_SEALED', 'COMPLETE_SEALED', 'COMPLETE_VERIFIED'), 'Scores not sealed')
    required = ['rawmaps.npy', 'index.json', 'protocol.json', 'parameters.json', 'scores.json', 'assets/manifest.json']
    hashes = receipt.get('artifacts', receipt.get('sha256', {}))
    verified = {}
    for rel in required:
        require(rel in hashes, 'Missing sealed artifact hash: ' + rel)
        expected = hashes[rel]['sha256'] if isinstance(hashes[rel], dict) else hashes[rel]
        actual = sha256(root / rel)
        require(actual == expected, 'Artifact hash mismatch: ' + rel)
        verified[rel] = actual
    index = as_rows(read_json(root / 'index.json'))
    rows = as_rows(read_json(root / 'scores.json'))
    manifest = read_json(root / 'assets/manifest.json')
    parameters = read_json(root / 'parameters.json')
    parameters = parameters.get('classes', parameters)
    require(len(index) == len(rows) == 510, 'Need510 indexed records')
    require(len({r['image'] for r in index}) == 510, 'Duplicate image IDs')
    require([r['image'] for r in index] == [r['image'] for r in rows], 'Score/index order mismatch')
    rawmaps = np.load(root / 'rawmaps.npy', mmap_mode='r', allow_pickle=False)
    require(rawmaps.shape == (510, 3, 448, 448) and rawmaps.dtype == np.float32, 'Wrong rawmaps geometry/type')
    by_class = {c: [i for i, r in enumerate(index) if r['class_name'] == c] for c in CLASSES}
    score_arrays = {a: np.array([r.get('scores', r)[a] for r in rows], dtype=np.float64) for a in ALL_ARMS}
    thresholds, all_scales, pixel_thresholds, verify_score = {}, {}, {}, []
    test_by_class = {}
    for cls, ids in by_class.items():
        groups = {g: np.array([i for i in ids if index[i]['group'] == g], dtype=int) for g in ('normal_fit', 'normal_threshold', 'test')}
        require(len(groups['normal_fit']) == len(groups['normal_threshold']) == 50, 'Wrong normal budget')
        require(len(groups['test']) == {'capsules': 160, 'cashew': 150}[cls], 'Wrong test budget')
        mclass = manifest['classes'][cls]
        for group, ii in groups.items():
            require(set(mclass[group]) == {index[i]['image'] for i in ii}, 'Manifest/index group mismatch')
        references = mclass['references']
        require(len(references) == 4 and len(set(references)) == 4, 'Needfour unique references')
        require(not set(references).intersection(index[i]['image'] for i in ids), 'Reference/eval overlap')
        test_by_class[cls] = groups['test']
        top_raw = np.zeros((510, 3)); max_raw = np.zeros((510, 3))
        for i in ids:
            for j in range(3):
                top_raw[i, j], max_raw[i, j] = readout(rawmaps[i, j])
        scales = {a: robust_fit(top_raw[groups['normal_fit'], j]) for j, a in enumerate(('W', 'H', 'L'))}
        all_scales[cls] = scales
        for a in ('W', 'H', 'L'):
            for k in ('median', 'iqr'):
                require(np.isclose(scales[a][k], parameters[cls]['scales'][a][k], rtol=1e-6, atol=1e-8), 'Producer scale mismatch')
        thresholds[cls], pixel_thresholds[cls] = {}, {}
        for arm in ARMS:
            map_arm = ARM_MAP[arm]
            top, maxima = np.zeros(510), np.zeros(510)
            for i in ids:
                top[i], maxima[i] = readout(make_maps(rawmaps[i], scales)[map_arm])
            independently_scored, fit = p_scores(top, maxima, groups['normal_fit'])
            err = float(np.max(np.abs(independently_scored[ids] - score_arrays[arm][ids])))
            require(np.allclose(independently_scored[ids], score_arrays[arm][ids], rtol=2e-5, atol=2e-5), 'Producer P score mismatch:' + arm)
            threshold = rank_threshold(independently_scored[groups['normal_threshold']])
            require(np.isclose(threshold, parameters[cls]['arms'][arm]['threshold'], rtol=2e-5, atol=2e-5), 'Producer threshold mismatch')
            require(np.array_equal(independently_scored[ids] > threshold, score_arrays[arm][ids] > parameters[cls]['arms'][arm]['threshold']), 'Producer decision mismatch')
            for feature in ('top', 'max'):
                for key in ('median', 'iqr'):
                    require(np.isclose(fit[feature][key], parameters[cls]['arms'][arm][feature][key], rtol=2e-5, atol=2e-5), 'Producer P fit mismatch')
            thresholds[cls][arm] = parameters[cls]['arms'][arm]['threshold']
            pixel_thresholds[cls][map_arm] = rank_threshold(maxima[groups['normal_threshold']])
            verify_score.append({'class_name': cls, 'arm': arm, 'max_abs_error': err, 'independent_fit': fit})
        historical_tau = rank_threshold(score_arrays['AD_P'][groups['normal_threshold']])
        require(np.isclose(historical_tau, parameters[cls]['arms']['AD_P']['threshold'], rtol=2e-5, atol=2e-5), 'Historical threshold mismatch')
        thresholds[cls]['AD_P'] = parameters[cls]['arms']['AD_P']['threshold']
    # Real test labels and GT are opened only after sealed artifacts and independent score checks.
    labels_path, masks_path = root / 'evaluation/labels.json', root / 'evaluation/masks.npz'
    mask_index_path = root / 'evaluation/mask_index.json'
    lab_rows = as_rows(read_json(labels_path))
    lab_dict = {r['image']: r for r in lab_rows}
    require(len(lab_rows) == len(lab_dict) == 310, 'Need310 unique test labels')
    test_ids = {index[i]['image'] for cls in CLASSES for i in test_by_class[cls]}
    require(set(lab_dict) == test_ids, 'Label/test cohort mismatch')
    mask_index = as_rows(read_json(mask_index_path))
    mask_ids = [r if isinstance(r, str) else r['image'] for r in mask_index]
    require(len(mask_ids) == len(set(mask_ids)) == 310 and set(mask_ids) == test_ids, 'Mask/test cohort mismatch')
    masks = np.load(masks_path, allow_pickle=False)['masks']
    require(masks.shape == (310, 448, 448) and masks.dtype in (np.bool_, np.uint8), 'InvalidGT mask shape/type')
    require(np.isin(masks, [0, 1]).all(), 'GT masks must be binary0/1')
    mask_loc = {im: j for j, im in enumerate(mask_ids)}
    labels = np.zeros(510, dtype=bool)
    for cls in CLASSES:
        for i in test_by_class[cls]:
            im = index[i]['image']; label = lab_dict[im]['label']
            require(label in (0, 1, False, True), 'Labels must be binary')
            labels[i] = bool(label)
            require(bool(masks[mask_loc[im]].any()) == labels[i], 'Mask/image-label mismatch:' + im)
    image_rows, transition_rows, pixel_rows, sensitivities = [], [], [], []
    for cls in CLASSES:
        ids = test_by_class[cls]
        yy = labels[ids]
        preds = {}
        for arm in ALL_ARMS:
            image_rows.append({'class_name': cls, 'arm': arm, **detection_metrics(yy, score_arrays[arm][ids], thresholds[cls][arm])})
            preds[arm] = score_arrays[arm][ids] > thresholds[cls][arm]
        for arm in ARMS:
            for control in ('AD_P', 'W_same_readout'):
                if arm != control:
                    transition_rows.append({'class_name': cls, 'arm': arm, 'control': control, **transitions(yy, preds[arm], preds[control])})
        pixels, sensitivity = evaluate_pixels(rawmaps, ids, lambda i: masks[mask_loc[index[i]['image']]].astype(bool), labels, all_scales[cls], pixel_thresholds[cls])
        pixel_rows.extend({'class_name': cls, **r} for r in pixels)
        sensitivities.extend({'class_name': cls, **r} for r in sensitivity)
    image_macro = macro(image_rows, ALL_ARMS, ('recall', 'fpr', 'auroc', 'ap'))
    pixel_macro = macro(pixel_rows, MAP_ARMS, ('pixel_ap', 'pixel_auroc', 'aupro_005', 'aupro_030', 'component_any_hit', 'component_mean_coverage', 'small_any_hit', 'small_mean_coverage', 'normal_pixel_fpr', 'anomalous_background_fpr'))
    detection_gates = {}
    for control in ('AD_P', 'W_same_readout'):
        a, b = image_macro['HiFusion'], image_macro[control]
        noninferior = a['recall'] >= b['recall'] and a['fpr'] <= b['fpr'] and a['auroc'] >= b['auroc']
        strict = a['recall'] > b['recall'] or a['fpr'] < b['fpr'] or a['auroc'] > b['auroc']
        detection_gates[control] = {'noninferior': noninferior, 'strict_gain': strict, 'pass': noninferior and strict}
    a, b = pixel_macro['HF'], pixel_macro['W']
    pixel_pass = a['pixel_ap'] >= b['pixel_ap'] and a['aupro_005'] >= b['aupro_005'] and (a['pixel_ap'] > b['pixel_ap'] or a['aupro_005'] > b['aupro_005'])
    histogram_pass = all(r['pass'] for r in sensitivities)
    go = all(g['pass'] for g in detection_gates.values()) and pixel_pass and histogram_pass
    regressions = []
    for cls in CLASSES:
        im = {r['arm']: r for r in image_rows if r['class_name'] == cls}
        px = {r['arm']: r for r in pixel_rows if r['class_name'] == cls}
        regressions.append({'class_name': cls, 'HiFusion_image_deltas': {control: {k: im['HiFusion'][k] - im[control][k] for k in ('recall', 'fpr', 'auroc', 'ap')} for control in ('AD_P', 'W_same_readout')},
                            'HF_pixel_deltas_vs_W': {k: px['HF'][k] - px['W'][k] for k in ('pixel_ap', 'aupro_005', 'aupro_030')}})
    summary = {'status': 'SMALL_DEVELOPMENT_PILOT_GO' if go else 'NO_GO_CURRENT_VERSION',
               'image_macro': image_macro, 'pixel_macro': pixel_macro,
               'gate': {'detection': detection_gates, 'localization_pass': pixel_pass, 'histogram_pass': histogram_pass},
               'detail_attribution': {'image_auroc_ge_LoFusion': image_macro['HiFusion']['auroc'] >= image_macro['LoFusion']['auroc'],
                                      'pixel_ap_ge_LF': pixel_macro['HF']['pixel_ap'] >= pixel_macro['LF']['pixel_ap'],
                                      'pass': image_macro['HiFusion']['auroc'] >= image_macro['LoFusion']['auroc'] and pixel_macro['HF']['pixel_ap'] >= pixel_macro['LF']['pixel_ap']},
               'per_class_deltas': regressions, 'bootstrap': bootstrap(test_by_class, labels, score_arrays, thresholds),
               'limitation': 'Development pilot, two classes/one seed/clean only; no independent confirmation, no expansion authorization'}
    out = root / 'evaluation/results'
    require(not out.exists(), 'Results already exist; do not overwrite frozen result')
    out.mkdir(parents=True)
    write_json(out / 'summary.json', summary)
    write_json(out / 'histogram_sensitivity.json', sensitivities)
    write_json(out / 'independent_score_verification.json', verify_score)
    csv_write(out / 'image_metrics.csv', image_rows)
    csv_write(out / 'pixel_metrics.csv', pixel_rows)
    csv_write(out / 'decision_transitions.csv', transition_rows)
    outputs = {p.name: sha256(p) for p in out.iterdir() if p.is_file()}
    write_json(out / 'evaluation_receipt.json', {'status': 'COMPLETE_VERIFIED' if histogram_pass else 'COMPLETE_HISTOGRAM_SENSITIVITY_FAILED',
               'created_unix': time.time(), 'elapsed_seconds': time.time() - started,
               'source_sha256': sha256(__file__), 'plan_sha256': sha256(root / 'evaluation_plan.json'),
               'score_receipt_sha256': sha256(root / 'score_receipt.json'), 'verified_score_artifacts': verified,
               'evaluation_inputs': {str(p.relative_to(root)): sha256(p) for p in (labels_path, masks_path, mask_index_path)},
               'outputs': outputs, 'new_GPU_work': False})
    print(json.dumps({'status': summary['status'], 'output': str(out), 'seconds': time.time() - started}, indent=2))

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
