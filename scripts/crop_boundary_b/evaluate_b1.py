#!/usr/bin/env python3
"""CPU-only fixed B1 analysis. Never imports torch or changes frozen evidence.

Compact mode computes all image decisions and reuses legacy per-image GT/TP
counts for four arms. Full pixel ranks/false-positive burden require ALL sealed
maps and masks via --maps-root. The two modes never pretend partial slices are a
complete matrix. Run only after committing b1_protocol.json.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import time

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ENTRY = ROOT / 'research/outputs/p3_crop_boundary_v1'
EVIDENCE = ENTRY / 'evidence'
PROTOCOL = ENTRY / 'member_b/b1_protocol.json'
SEEDS = (17, 29, 43)
CONDITIONS = ('clean', 'dim_070', 'bright_130', 'shift_12_m8')
ARMS = ('HiFusion', 'BoundaryWhole', 'BoundaryDetect_HiMap', 'W_same_readout', 'LoFusion')
DETECT = {a: ('BoundaryWhole' if a == 'BoundaryDetect_HiMap' else a) for a in ARMS}
LOCATE = {a: ('HiFusion' if a == 'BoundaryDetect_HiMap' else a) for a in ARMS}
SENTINEL = 'capsules/Data/Images/Anomaly/062.JPG'


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def csv_write(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='') as f:
        w = csv.DictWriter(f, sorted(set().union(*(r.keys() for r in rows))))
        w.writeheader()
        w.writerows(rows)


def kernel():
    p = EVIDENCE / 'crop6_v1/evaluate.py'
    spec = importlib.util.spec_from_file_location('frozen_crop6_b1_metrics', p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def checked_protocol(freeze_commit):
    p = read(PROTOCOL)
    rel = str(PROTOCOL.relative_to(ROOT))
    frozen = subprocess.check_output(['git', 'show', f'{freeze_commit}:{rel}'], cwd=ROOT)
    require(frozen == PROTOCOL.read_bytes(), 'Protocol differs from supplied freeze commit')
    subprocess.run(['git', 'merge-base', '--is-ancestor', freeze_commit, 'HEAD'], cwd=ROOT, check=True)
    for name, expected in p['input_sha256'].items():
        require(sha(ROOT / name) == expected, f'Frozen input hash mismatch: {name}')
    require(p['seeds'] == list(SEEDS) and p['conditions'] == list(CONDITIONS), 'Matrix changed')
    return p


def true(v):
    require(v in ('True', 'False'), f'Invalid CSV boolean: {v}')
    return v == 'True'


def load_compact():
    """Only invoked after checked_protocol. Join on image identity, never row order."""
    legacy = EVIDENCE / 'crop6_v1'
    boundary = EVIDENCE / 'crop6_boundary_foreground_v1/map_results'
    gt = {(r['image'], r['condition']): r for r in read(legacy / 'evaluation/index.json')
          if r['class_name'] == 'capsules'}
    require(len(gt) == 640, 'Incomplete capsules GT index')
    rows = list(csv.DictReader((boundary / 'capsules_predictions.csv').open()))
    b = {}
    boundary_parameters = read(boundary / 'capsules_parameters.json')
    for r in rows:
        key = (int(r['seed']), r['condition'], r['image'], r['arm'])
        require(key not in b, 'Duplicate boundary prediction identity')
        require(abs(float(r['threshold']) - boundary_parameters[f"{r['seed']}/{r['arm']}"]['threshold']) < 1e-12,
                'Boundary threshold differs from clean-only frozen parameter')
        require(true(r['positive']) == (float(r['score']) > float(r['threshold'])), 'Boundary positive flag mismatch')
        edge_gt, edge_tp, all_gt, all_tp = (int(r[k]) for k in ('edge_GT_pixels', 'edge_TP_pixels', 'all_GT_pixels', 'all_TP_pixels'))
        require(0 <= edge_tp <= edge_gt <= all_gt <= 448 * 448 and 0 <= all_tp <= all_gt,
                'Invalid legacy pixel counts')
        require(edge_tp <= all_tp and true(r['edge_image']) == (edge_gt > 0)
                and true(r['edge_any_hit']) == (edge_tp > 0), 'Legacy edge flags/counts inconsistent')
        b[key] = r
    require(len(b) == 3 * 4 * 160 * 3, 'Incomplete boundary predictions')
    groups = {}
    for seed in SEEDS:
        d = legacy / f'groups/capsules_s{seed}'
        idx, scores, params = (read(d / f) for f in ('index.json', 'scores.json', 'parameters.json'))
        require(len(idx) == len(scores) == 740, 'Wrong source group length')
        require(all(all(i[k] == s[k] for k in i) for i, s in zip(idx, scores)), 'Score/index mismatch')
        for group in ('normal_fit', 'normal_threshold'):
            rr = [r for r in idx if r['group'] == group]
            require(len(rr) == 50 and all(r['condition'] == 'clean' for r in rr), 'Invalid normal budget')
        require(len({(r['image'], r['condition']) for r in idx}) == 740, 'Duplicate source record')
        fit_ids = {r['image'] for r in idx if r['group'] == 'normal_fit'}
        threshold_ids = {r['image'] for r in idx if r['group'] == 'normal_threshold'}
        test_ids = {r['image'] for r in idx if r['group'] == 'test'}
        require(not (fit_ids & threshold_ids or fit_ids & test_ids or threshold_ids & test_ids), 'Split overlap')
        for arm in ('HiFusion', 'W_same_readout', 'LoFusion'):
            vals = [r['scores'][arm] for r in scores if r['group'] == 'normal_threshold']
            require(abs(sorted(vals)[48] - params['arms'][arm]['threshold']) < 1e-12, 'Normal-only tau mismatch')
        lookup = {(r['condition'], r['image']): r for r in scores if r['group'] == 'test'}
        require(len(lookup) == 640 and set((i, c) for c, i in lookup) == set(gt), 'Missing test records')
        for condition, image in lookup:
            for arm in ('HiFusion', 'W_same_readout'):
                r = b[seed, condition, image, arm]
                require(int(r['label']) == gt[image, condition]['label'], 'Label mismatch')
                require(abs(float(r['score']) - lookup[condition, image]['scores'][arm]) < 1e-5, 'Legacy score parity failed')
                require(abs(float(r['threshold']) - params['arms'][arm]['threshold']) < 1e-12, 'Legacy threshold mismatch')
        groups[seed] = dict(index=idx, scores=scores, params=params, test=lookup)
    return groups, gt, b


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def localization_counts(source, emitted):
    """Suppressed images contribute GT denominators and ZERO hits, not dropped rows."""
    return dict(edge_GT_pixels=int(source['edge_GT_pixels']),
                edge_TP_pixels=int(source['edge_TP_pixels']) if emitted else 0,
                edge_image=true(source['edge_image']),
                edge_any_hit=true(source['edge_any_hit']) and emitted,
                all_GT_pixels=int(source['all_GT_pixels']),
                all_TP_pixels=int(source['all_TP_pixels']) if emitted else 0)


def summarize_counts(rows):
    edge = [r for r in rows if r['edge_image']]
    return dict(edge_images=len(edge), edge_GT_pixels=sum(r['edge_GT_pixels'] for r in rows),
                edge_TP_pixels=sum(r['edge_TP_pixels'] for r in rows),
                edge_pixel_recall=ratio(sum(r['edge_TP_pixels'] for r in rows), sum(r['edge_GT_pixels'] for r in rows)),
                edge_any_hit=ratio(sum(r['edge_any_hit'] for r in edge), len(edge)),
                all_GT_pixels=sum(r['all_GT_pixels'] for r in rows),
                all_TP_pixels=sum(r['all_TP_pixels'] for r in rows),
                all_pixel_recall=ratio(sum(r['all_TP_pixels'] for r in rows), sum(r['all_GT_pixels'] for r in rows)))


def compact_results(groups, gt, boundary, metrics):
    predictions, images, localization, transitions = [], [], [], []
    for seed in SEEDS:
        for condition in CONDITIONS:
            cell = []
            items = sorted(image for co, image in groups[seed]['test'] if co == condition)
            require(len(items) == 160, 'Not160 test images per cell')
            for image in items:
                label = int(gt[image, condition]['label'])
                source = groups[seed]['test'][condition, image]
                for arm in ARMS:
                    da = DETECT[arm]
                    if da == 'BoundaryWhole':
                        d = boundary[seed, condition, image, da]
                        score, tau = float(d['score']), float(d['threshold'])
                        require(label == int(d['label']), 'Boundary label mismatch')
                        require((score > tau) == true(d['positive']), 'Boundary decision mismatch')
                    else:
                        score, tau = source['scores'][da], groups[seed]['params']['arms'][da]['threshold']
                    r = dict(class_name='capsules', seed=seed, condition=condition, image=image,
                             arm=arm, label=label, score=score, threshold=tau, positive=score > tau)
                    la = LOCATE[arm]
                    if la != 'LoFusion':
                        s = boundary[seed, condition, image, la]
                        require(int(s['all_GT_pixels']) == gt[image, condition]['mask448_pixels'], 'GT count mismatch')
                        for view, emitted in [('independent', True), ('end_to_end', r['positive'])]:
                            for k, v in localization_counts(s, emitted).items():
                                r[f'{view}_{k}'] = v
                    cell.append(r)
            predictions.extend(cell)
            by_arm = {a: [r for r in cell if r['arm'] == a] for a in ARMS}
            for arm, rr in by_arm.items():
                require(len({r['threshold'] for r in rr}) == 1, 'Threshold not fixed within cell')
                images.append(dict(class_name='capsules', seed=seed, condition=condition, arm=arm,
                                   **metrics.detection_metrics([r['label'] for r in rr], [r['score'] for r in rr], rr[0]['threshold'])))
                for comparator in ('HiFusion', 'W_same_readout', 'LoFusion'):
                    transitions.append(dict(class_name='capsules', seed=seed, condition=condition, arm=arm,
                                            comparator=comparator, **metrics.transitions(
                                                [r['label'] for r in rr], np.array([r['positive'] for r in rr]),
                                                np.array([r['positive'] for r in by_arm[comparator]]))))
                for view in ('independent', 'end_to_end'):
                    loc = dict(class_name='capsules', seed=seed, condition=condition, arm=arm, view=view)
                    if LOCATE[arm] == 'LoFusion':
                        loc.update(verification='BLOCKED', reason='LoFusion pixel counts absent from compact evidence')
                    else:
                        loc.update(summarize_counts([{k[len(view) + 1:]: v for k, v in r.items()
                                                       if k.startswith(view + '_')} for r in rr]))
                        loc.update(verification='VERIFIED', scope='Thresholded legacy GT/TP counts only; not full pixel ranking or FP burden')
                    localization.append(loc)
    return predictions, images, localization, transitions


def map_set(raw, scales):
    w, h, low = np.asarray(raw, dtype=np.float32)
    yy, xx = np.mgrid[:448, :448]
    gate = np.clip((np.minimum.reduce([yy, xx, 447 - yy, 447 - xx]) - 14) / 14, 0, 1).astype(np.float32)
    wn, hn, ln = (v / scales[k]['iqr'] for v, k in ((w, 'W'), (h, 'H'), (low, 'L')))
    hf = (.5 * wn + .5 * hn).astype(np.float32)
    return {'HiFusion': hf, 'BoundaryDetect_HiMap': hf,
            'BoundaryWhole': ((1 - .5 * gate) * wn + .5 * gate * hn).astype(np.float32),
            'W_same_readout': w, 'LoFusion': (.5 * wn + .5 * ln).astype(np.float32)}


def map_requirements(maps_root):
    legacy = EVIDENCE / 'crop6_v1'
    requirements = {}
    for seed in SEEDS:
        key = f'groups/capsules_s{seed}/rawmaps.npy'
        requirements[key] = read(legacy / f'groups/capsules_s{seed}/score_receipt.json')['artifacts']['rawmaps.npy']
    requirements['evaluation/masks.npz'] = read(legacy / 'evaluationinput_seal.json')['artifacts']['evaluation/masks.npz']
    if maps_root is None:
        return None, [dict(path=k, sha256=v, reason='No complete local maps root supplied') for k, v in requirements.items()]
    checked, missing = {}, []
    for name, digest in requirements.items():
        p = maps_root / name
        if not p.is_file():
            missing.append(dict(path=str(p), sha256=digest, reason='File missing'))
        elif sha(p) != digest:
            missing.append(dict(path=str(p), sha256=digest, reason='Hash mismatch; interrupted/rebuilt file is not the frozen original'))
        else:
            checked[name] = digest
    return checked, missing


def full_pixel_results(maps_root, groups, prediction, metrics):
    """Streaming CPU histograms; optional path is complete identity-checked originals only."""
    masks = np.load(maps_root / 'evaluation/masks.npz', allow_pickle=False)['masks']
    gidx = read(EVIDENCE / 'crop6_v1/evaluation/index.json')
    lookup = {(r['image'], r['condition']): i for i, r in enumerate(gidx)}
    pred = {(r['seed'], r['condition'], r['image'], r['arm']): r for r in prediction}
    pixel_rows, per_image, sensitivities = [], [], []
    yy, xx = np.mgrid[:448, :448]
    band = np.minimum.reduce([yy, xx, 447 - yy, 447 - xx]) < 28
    old_params = read(EVIDENCE / 'crop6_boundary_foreground_v1/map_results/capsules_parameters.json')
    for seed in SEEDS:
        raw = np.load(maps_root / f'groups/capsules_s{seed}/rawmaps.npy', mmap_mode='r', allow_pickle=False)
        require(raw.shape == (740, 3, 448, 448) and raw.dtype == np.float32, 'Unexpected raw map shape/type')
        group, scales = groups[seed], groups[seed]['params']['scales']
        fit = [i for i, r in enumerate(group['index']) if r['group'] == 'normal_fit']
        threshold = [i for i, r in enumerate(group['index']) if r['group'] == 'normal_threshold']
        scalar = {a: [] for a in ARMS}
        for i in range(740):
            for a, m in map_set(raw[i], scales).items():
                scalar[a].append(metrics.readout(m))
        pixel_tau = {}
        for a in ARMS:
            v = np.asarray(scalar[a])
            score, _ = metrics.p_scores(v[:, 0], v[:, 1], fit)
            it = metrics.rank_threshold(score[threshold])
            pixel_tau[a] = metrics.rank_threshold(v[threshold, 1])
            if LOCATE[a] != 'LoFusion':
                require(abs(pixel_tau[a] - old_params[f'{seed}/{LOCATE[a]}']['pixel_threshold']) < 1e-6, 'Pixel tau parity failed')
            if a != 'BoundaryDetect_HiMap':
                for i, r in enumerate(group['index']):
                    if r['group'] == 'test':
                        known = pred[seed, r['condition'], r['image'], a]
                        require(abs(float(score[i]) - known['score']) < 1e-5, 'Map score parity failed')
                        require((score[i] > it) == known['positive'], 'Map decision parity failed')
        for condition in CONDITIONS:
            indices = [i for i, r in enumerate(group['index']) if r['group'] == 'test' and r['condition'] == condition]
            limits = {a: [float('inf'), -float('inf')] for a in ARMS}
            for i in indices:
                for a, m in map_set(raw[i], scales).items():
                    limits[a][0] = min(limits[a][0], float(m.min()))
                    limits[a][1] = max(limits[a][1], float(m.max()))
            # Suppression is a shared bottom tie, below all visible scores. This is
            # solely a metric encoding of 'no output', never a fitted threshold.
            floor = {a: lo - max(1., hi - lo) for a, (lo, hi) in limits.items()}
            hist = {(a, view, n): metrics.PixelHistogram(floor[a] if view == 'end_to_end' else limits[a][0], limits[a][1], n)
                    for a in ARMS for view in ('independent', 'end_to_end') for n in (65536, 131072)}
            counters = {(a, view): [] for a in ARMS for view in ('independent', 'end_to_end')}
            for i in indices:
                r = group['index'][i]
                gt = masks[lookup[r['image'], condition]].astype(bool)
                cc, n, areas, weights = metrics.components(gt)
                edge = gt & band
                for a, m in map_set(raw[i], scales).items():
                    known = pred[seed, condition, r['image'], a]
                    for view in ('independent', 'end_to_end'):
                        emit = view == 'independent' or known['positive']
                        emitted_map = m if emit else np.full(m.shape, floor[a], dtype=np.float64)
                        positive = (m > pixel_tau[a]) if emit else np.zeros_like(gt)
                        for bins in (65536, 131072):
                            hist[a, view, bins].add(emitted_map, gt, weights, n)
                        hits = np.bincount(cc[positive & gt], minlength=n + 1)[1:]
                        z = dict(class_name='capsules', seed=seed, condition=condition, arm=a, view=view,
                                 image=r['image'], label=known['label'], emitted=emit,
                                 edge_image=bool(edge.any()), edge_GT_pixels=int(edge.sum()),
                                 edge_TP_pixels=int((edge & positive).sum()), edge_any_hit=bool((edge & positive).any()),
                                 all_GT_pixels=int(gt.sum()), all_TP_pixels=int((gt & positive).sum()),
                                 regions=n, region_hits=int((hits > 0).sum()),
                                 region_coverage_sum=float((hits / areas[1:]).sum()) if n else 0.,
                                 FP_pixels=int((positive & ~gt).sum()), background_pixels=int((~gt).sum()))
                        if LOCATE[a] != 'LoFusion':
                            for k in ('edge_GT_pixels', 'edge_TP_pixels', 'edge_any_hit', 'all_GT_pixels', 'all_TP_pixels'):
                                require(z[k] == known[f'{view}_{k}'], 'Legacy thresholded count parity failed')
                        counters[a, view].append(z)
                        per_image.append(z)
            for (a, view), rr in counters.items():
                lo, hi = (hist[a, view, bins].result() for bins in (65536, 131072))
                delta = {k: abs(lo[k] - hi[k]) for k in ('pixel_ap', 'pixel_auroc', 'aupro_005', 'aupro_030')}
                sensitivity = max(delta.values()) < .001
                sensitivities.append(dict(seed=seed, condition=condition, arm=a, view=view, passed=sensitivity, differences=delta))
                normal, abnormal = [r for r in rr if not r['label']], [r for r in rr if r['label']]
                nr = sum(r['regions'] for r in rr)
                pixel_rows.append(dict(class_name='capsules', seed=seed, condition=condition, arm=a, view=view,
                                       **hi, **summarize_counts(rr), histogram_qualified=sensitivity,
                                       pixel_threshold=pixel_tau[a], component_any_hit=ratio(sum(r['region_hits'] for r in rr), nr),
                                       component_mean_coverage=ratio(sum(r['region_coverage_sum'] for r in rr), nr),
                                       normal_pixel_fpr=ratio(sum(r['FP_pixels'] for r in normal), sum(r['background_pixels'] for r in normal)),
                                       normal_FP_pixels_per_image=ratio(sum(r['FP_pixels'] for r in normal), len(normal)),
                                       anomalous_background_pixel_fpr=ratio(sum(r['FP_pixels'] for r in abnormal), sum(r['background_pixels'] for r in abnormal))))
    return pixel_rows, per_image, sensitivities


def gates(images, loc, full, predictions):
    image = {(r['seed'], r['condition'], r['arm']): r for r in images}
    location = {(r['seed'], r['condition'], r['arm'], r['view']): r for r in loc}
    rows = []
    for seed in SEEDS:
        for co in CONDITIONS:
            h, b, x, w, l = (image[seed, co, a] for a in ARMS)
            bh, hh = (location[seed, co, a, 'end_to_end'] for a in ('BoundaryDetect_HiMap', 'HiFusion'))
            failures = []
            if x['fpr'] > h['fpr']:
                failures.append('FPR_HIGHER_THAN_HF')
            if x['recall'] < max(w['recall'], l['recall']):
                failures.append('RECALL_BELOW_WHOLE_OR_LO')
            for metric in ('edge_pixel_recall', 'edge_any_hit'):
                if bh.get(metric) is None or hh.get(metric) is None:
                    failures.append('EDGE_DENOMINATOR_ABSENT')
                elif bh[metric] < hh[metric]:
                    failures.append('E2E_' + metric.upper() + '_BELOW_HF')
            require(all(x[k] == b[k] for k in ('auroc', 'ap', 'recall', 'fpr', 'TP', 'FP', 'TN', 'FN', 'threshold')), 'Hybrid detection identity failed')
            ix, ih = (location[seed, co, a, 'independent'] for a in ('BoundaryDetect_HiMap', 'HiFusion'))
            require(all(ix[k] == ih[k] for k in ('edge_TP_pixels', 'all_TP_pixels', 'edge_any_hit')), 'Hybrid map identity failed')
            p = {(r['arm'], r['view']): r for r in full if r['seed'] == seed and r['condition'] == co}
            if p:
                if any(not r['histogram_qualified'] for r in p.values()):
                    failures.append('PIXEL_HISTOGRAM_NOT_QUALIFIED')
                for metric in ('pixel_ap', 'aupro_005'):
                    if p['BoundaryDetect_HiMap', 'end_to_end'][metric] < max(p[c, 'end_to_end'][metric] for c in ('W_same_readout', 'LoFusion')):
                        failures.append('E2E_' + metric.upper() + '_BELOW_WHOLE_OR_LO')
            case = {r['arm']: r for r in predictions if r['seed'] == seed and r['condition'] == co and r['image'] == SENTINEL}
            require(set(case) == set(ARMS), 'Required062 case absent')
            if case['HiFusion']['end_to_end_edge_any_hit'] and not case['BoundaryDetect_HiMap']['end_to_end_edge_any_hit']:
                failures.append('062_EDGE_PROTECTION_FAILED')
            rows.append(dict(seed=seed, condition=co, known_failures=failures,
                             missing_requirements=[] if p else ['full five-arm pixel metrics and normal FP pixel burden'],
                             status='FAIL' if failures else ('PASS_CELL_ONLY' if p else 'BLOCKED')))
    shift_reduction = np.mean([image[s, 'shift_12_m8', 'BoundaryDetect_HiMap']['fpr'] for s in SEEDS]) < np.mean([image[s, 'shift_12_m8', 'HiFusion']['fpr'] for s in SEEDS])
    failed = any(r['known_failures'] for r in rows) or not shift_reduction
    return dict(status='NO_GO' if failed else ('PASS_DEVELOPMENT_SCREEN_ONLY' if full else 'BLOCKED'),
                complete=bool(full), shift_mean_FPR_strictly_lower_than_HF=bool(shift_reduction), cells=rows,
                caveat='Known failures remain failures when other required metrics are blocked; no independent confirmation claim.')


def self_test():
    m = kernel()
    source = dict(edge_GT_pixels='10', edge_TP_pixels='4', edge_image='True', edge_any_hit='True', all_GT_pixels='25', all_TP_pixels='7')
    missed = localization_counts(source, False)
    require(missed['edge_TP_pixels'] == 0 and missed['all_TP_pixels'] == 0 and not missed['edge_any_hit'], 'Missed image not suppressed')
    require(missed['edge_GT_pixels'] == 10 and missed['all_GT_pixels'] == 25, 'Miss removed denominator')
    summaries = summarize_counts([localization_counts(source, True), missed])
    require(summaries['edge_pixel_recall'] == .2 and summaries['edge_any_hit'] == .5, 'E2E aggregation wrong')
    tied = m.detection_metrics([0, 1, 0, 1], [1, 1, 2, 3], 1.)
    require(tied['TP'] == 1 and tied['FP'] == 1 and tied['FN'] == 1, 'Strict threshold broken')
    maps = map_set(np.stack([np.ones((448, 448)), np.zeros((448, 448)), np.ones((448, 448))]), {a: {'iqr': 1.} for a in 'WHL'})
    require(np.array_equal(maps['HiFusion'], maps['BoundaryDetect_HiMap']), 'Hybrid map changed')
    require(maps['BoundaryWhole'][0, 0] == 1 and maps['BoundaryWhole'][30, 30] == .5, 'Frozen boundary incorrect')
    # One hidden anomaly loses thresholded localization but stays in AP/PRO denominator.
    g = np.array([[1, 0], [0, 0]], dtype=bool)
    _, n, _, weights = m.components(g)
    h = m.PixelHistogram(-1, 2, 65536)
    h.add(np.full((2, 2), -1.), g, weights, n)
    h.add(np.full((2, 2), 2.), np.zeros((2, 2), bool), np.array([]), 0)
    rank = h.result()
    require(rank['anomaly_pixels'] == 1 and rank['regions'] == 1 and rank['pixel_ap'] == .125, 'Hidden map rank denominator/ties wrong')
    return dict(status='PASS', evidence_id='CBB-B1-SYN-001', type='OUR_EXPERIMENT', verification='VERIFIED',
                checks=['strict image/pixel decision', 'image-miss suppression with preserved GT denominator',
                        'hybrid original-map identity', 'unchanged14/28 boundary', 'suppressed bottom-tie AP/PRO inputs'],
                source_sha256=sha(__file__), numpy=np.__version__, python=platform.python_version())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--self-test', action='store_true')
    ap.add_argument('--freeze-commit')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--maps-root', type=Path)
    ap.add_argument('--details-out', type=Path, help='Optional separate new directory for large per-image CSVs')
    args = ap.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
        return
    require(args.freeze_commit and args.out, 'Real evaluation requires --freeze-commit and --out')
    require(not args.out.exists(), 'Output already exists; do not overwrite a frozen/partial result')
    require(not args.out.resolve().is_relative_to(EVIDENCE.resolve()), 'Cannot write into frozen evidence')
    if args.details_out:
        require(not args.details_out.exists(), 'Details output already exists')
        require(not args.details_out.resolve().is_relative_to(EVIDENCE.resolve()), 'Cannot write details into evidence')
    start = time.time()
    protocol = checked_protocol(args.freeze_commit)
    tests = self_test()
    groups, gt, boundary = load_compact()
    predictions, images, localization, changes = compact_results(groups, gt, boundary, kernel())
    map_inputs, missing = map_requirements(args.maps_root)
    pixels, pixel_detail, sensitivity = [], [], []
    if not missing:
        pixels, pixel_detail, sensitivity = full_pixel_results(args.maps_root, groups, predictions, kernel())
    result = gates(images, localization, pixels, predictions)
    args.out.mkdir(parents=True, exist_ok=False)
    if args.details_out:
        args.details_out.mkdir(parents=True, exist_ok=False)
    external = {}
    for name, rows in [('image_metrics', images), ('localization_counts', localization), ('paired_decision_changes', changes),
                       ('predictions', predictions), ('case_062', [r for r in predictions if r['image'] == SENTINEL]),
                       ('pixel_metrics', pixels), ('pixel_per_image', pixel_detail)]:
        destination = (args.details_out if args.details_out and name in ('predictions', 'pixel_per_image') else args.out) / f'{name}.csv'
        csv_write(destination, rows)
        if destination.parent != args.out and rows:
            external[name] = dict(path=str(destination), sha256=sha(destination), bytes=destination.stat().st_size, rows=len(rows))
    dump(args.out / 'acceptance.json', result)
    dump(args.out / 'histogram_sensitivity.json', sensitivity)
    dump(args.out / 'receipt.json', dict(evidence_id='CBB-B1-RESULT-001', type='OUR_EXPERIMENT', verification='VERIFIED',
         status='COMPLETE_FULL_MAP_DEVELOPMENT_ANALYSIS' if pixels else 'COMPLETE_COMPACT_ANALYSIS_FULL_PIXEL_BLOCKED',
         scope='Capsules3seeds4conditions; five-arm image and four-arm legacy pixel-count analysis. Full metrics only if listed.',
         freeze_commit=args.freeze_commit, source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
         source_sha256=sha(__file__), protocol_sha256=sha(PROTOCOL), input_sha256=protocol['input_sha256'],
         external_artifacts=external, maps_input_sha256=map_inputs, full_pixel_verification='VERIFIED' if pixels and all(r['passed'] for r in sensitivity) else 'BLOCKED',
         missing=missing, unavailable_metrics=[] if pixels else protocol['evaluation']['compact_missing'],
         CPU_only=True, seconds=time.time() - start, python=platform.python_version(), numpy=np.__version__, synthetic=tests,
         outputs={p.name: sha(p) for p in args.out.iterdir() if p.is_file()}))
    print(json.dumps(dict(output=str(args.out), acceptance=result['status'], full_pixel_complete=bool(pixels))))


if __name__ == '__main__':
    main()
