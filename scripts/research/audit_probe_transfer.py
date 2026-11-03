"""Independent CPU audit; never imports producer modules or runs an encoder.

Requires numpy and Pillow. Uses explicit bilinear interpolation / Gaussian convolution,
independent native editing, augmented least squares, and image-cluster bootstrap.
"""
import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from PIL import Image


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def key(image):
    return hashlib.sha256(image.encode()).hexdigest()[:20]


class Checks:
    def __init__(self):
        self.counts = Counter()
        self.maximum_errors = defaultdict(float)

    def yes(self, condition, tag, context=''):
        if not condition:
            raise AssertionError((tag, context))
        self.counts[tag] += 1

    def close(self, actual, expected, tag, atol=1e-8, context=''):
        a, b = np.asarray(actual, float), np.asarray(expected, float)
        self.yes(a.shape == b.shape, 'shape:' + tag, context)
        self.yes(bool(np.isfinite(a).all() and np.isfinite(b).all()), 'finite:' + tag, context)
        error = float(np.max(np.abs(a - b))) if a.size else 0.
        self.maximum_errors[tag] = max(self.maximum_errors[tag], error)
        self.yes(error <= atol, tag, (context, error, atol))


def canonical(rgb):
    return np.array(Image.fromarray(rgb).resize((448, 448), Image.Resampling.BILINEAR))


def reconstruct_map(raw, keep):
    # Half-pixel bilinear resize with boundary replication, independent of cv2.
    source = np.asarray(raw, float) * keep
    xy = np.maximum(0., np.minimum(31., (np.arange(448) + .5) / 14 - .5))
    low = np.floor(xy).astype(int)
    high = np.minimum(low + 1, 31)
    frac = xy - low
    temp = source[:, low] * (1 - frac)[None, :] + source[:, high] * frac[None, :]
    result = temp[low] * (1 - frac)[:, None] + temp[high] * frac[:, None]
    # scipy ndimage reflect is half-sample symmetric; sigma4, truncate4 => radius16.
    offsets = np.arange(-16, 17)
    kernel = np.exp(-(offsets ** 2) / 32)
    kernel /= kernel.sum()
    for axis in (0, 1):
        pads = [(0, 0), (0, 0)]
        pads[axis] = (16, 16)
        padded = np.pad(result, pads, mode='symmetric')
        result = sum(weight * (padded[i:i+448, :] if axis == 0 else padded[:, i:i+448])
                     for i, weight in enumerate(kernel))
    return result.astype(np.float32)


def reconstruct_anchors(keep):
    valid = np.zeros((32, 32), bool)
    for r in range(1, 31):
        for c in range(1, 31):
            valid[r, c] = keep[r-1:r+2, c-1:c+2].all()
    result = []
    for anchor in range(4):
        r0, c0 = (anchor // 2) * 16, (anchor % 2) * 16
        candidates = [(r, c) for r in range(r0, r0+16) for c in range(c0, c0+16)
                      if valid[r, c]]
        if not candidates:
            result.append(dict(anchor=anchor, valid=False, row=None, col=None, box=None))
            continue
        r, c = min(candidates, key=lambda rc: ((rc[0]-r0-7.5)**2 + (rc[1]-c0-7.5)**2, rc))
        x, y = 14*c + 7, 14*r + 7
        result.append(dict(anchor=anchor, valid=True, row=r, col=c, box=[x-14, y-14, x+14, y+14]))
    return result


def reconstruct_edit(native, anchor, family, amplitude, image):
    if not anchor['valid']:
        return native.copy(), None, 0.
    height, width = native.shape[:2]
    x0, y0, x1, y1 = anchor['box']
    left, top, right, bottom = (round(x0*width/448), round(y0*height/448),
                                round(x1*width/448), round(y1*height/448))
    patch = native[top:bottom, left:right].astype(float)
    yc = (np.arange(top, bottom) + .5) * 448 / height - (y0+y1)/2
    xc = (np.arange(left, right) + .5) * 448 / width - (x0+x1)/2
    Y, X = np.meshgrid(yc, xc, indexing='ij')
    index = anchor['anchor']
    polarity = 1 if hashlib.sha256((image+'|'+str(index)).encode()).digest()[0] & 1 else -1
    if family == 'line':
        length_axis, cross_axis = (X, Y) if index % 2 == 0 else (Y, X)
        line = (np.abs(length_axis) < 7) & (np.abs(cross_axis) < 1)
        proposal = patch + polarity * amplitude * line[:, :, None]
    elif family == 'chroma':
        radius_squared = X*X + Y*Y
        shape = np.where(radius_squared < 49, np.exp(-radius_squared/24.5), 0.)
        color = np.array([1. if (channel-index % 3) % 3 == 0 else -.5 for channel in range(3)])
        proposal = patch + polarity * amplitude * shape[:, :, None] * color
    else:
        axis = 1 if index % 2 == 0 else 0
        n = patch.shape[axis]
        order = ((np.arange(n) - max(1, round(n/4))) % n if family == 'shift'
                 else np.arange(n-1, -1, -1))
        donor = np.take(patch, order, axis=axis)
        wy = np.sin(np.pi * (np.arange(bottom-top)+.5)/(bottom-top))**2
        wx = np.sin(np.pi * (np.arange(right-left)+.5)/(right-left))**2
        proposal = patch + amplitude * (wy[:, None]*wx[None, :])[:, :, None] * (donor-patch)
    fraction = float(np.count_nonzero((proposal < 0) | (proposal > 255)) / proposal.size)
    changed = native.copy()
    changed[top:bottom, left:right] = np.rint(np.minimum(255, np.maximum(0, proposal))).astype(np.uint8)
    return changed, [left, top, right, bottom], fraction


def fitted_prediction(x, y, test, penalty):
    # Solve augmented least squares, not producer's normal equations.
    x, y, test = np.array(x, float), np.array(y, float), np.array(test, float)
    mu = np.sum(x, axis=0) / len(x)
    sd = np.sqrt(np.sum((x-mu)**2, axis=0) / len(x))
    sd[sd < 1e-12] = 1.
    z = (x-mu)/sd
    design = np.column_stack((np.ones(len(x)), z))
    regularizer = np.zeros((x.shape[1], x.shape[1]+1))
    regularizer[:, 1:] = np.sqrt(penalty) * np.eye(x.shape[1])
    matrix = np.vstack((design / np.sqrt(len(x)), regularizer))
    response = np.r_[y / np.sqrt(len(x)), np.zeros(x.shape[1])]
    beta = np.linalg.lstsq(matrix, response, rcond=None)[0]
    return np.column_stack((np.ones(len(test)), (test-mu)/sd)) @ beta


def linear_quantile(values, q):
    ordered = np.sort(np.asarray(values, float))
    position = q * (len(ordered)-1)
    a, b = math.floor(position), math.ceil(position)
    return float(ordered[a] * (b-position) + ordered[b] * (position-a)) if a != b else float(ordered[a])


def clustered_interval(values, protocol):
    rng = np.random.Generator(np.random.PCG64(protocol['bootstrap_seed']))
    total = np.zeros(protocol['bootstrap_replicates'])
    for class_values in values:
        v = np.asarray(class_values)
        indices = rng.integers(low=0, high=len(v), size=(len(total), len(v)))
        total += np.sum(v[indices], axis=1) / len(v) / len(values)
    return [linear_quantile(total, .025), linear_quantile(total, .975)]


def audit(args, check):
    repo, run = args.repo, args.run
    stage = repo/'research/outputs/probe_transfer_v1'
    p, manifest = read(stage/'protocol.json'), read(run/'manifest.json')
    results = read(run/'results.json')
    inference = run/'inference'
    receipt = read(inference/'receipt.json')
    check.yes(receipt['status'] == 'ENGINEERING_PASS', 'engineering_receipt')
    check.yes(manifest['protocol_sha256'] == digest(stage/'protocol.json'), 'protocol_sha')
    check.yes(receipt['manifest_sha256'] == digest(run/'manifest.json'), 'manifest_sha')
    old = read(repo/'research/outputs/course_p1p2/manifest.json')
    check.yes(digest(repo/'research/outputs/course_p1p2/manifest.json') == p['source_manifest_sha256'], 'old_manifest_sha')
    check.yes(digest(repo/'research/outputs/course_p1p2/metrics_by_class.json') == p['metrics_sha256'], 'old_metrics_sha')
    if (stage/'freeze.json').exists():
        seal = read(stage/'freeze.json')
        check.yes(seal['manifest_sha256'] == digest(run/'manifest.json'), 'freeze_manifest')
        for path, value in seal['sources'].items():
            check.yes(digest(repo/path) == value, 'freeze_source', path)
    else:
        raise AssertionError('Missing freeze.json')
    samples = manifest['samples']
    check.yes(len(samples) == 96, 'source_count')
    check.yes(len({s['image'] for s in samples}) == 96, 'unique_source_ID')
    identity_rows = samples + [row for group in ('references', 'parities') for rows in manifest[group].values() for row in rows]
    check.yes(len({s['sha256'] for s in identity_rows}) == len(identity_rows), 'source_byte_disjoint')
    check.yes(len({s['rgb_sha256'] for s in identity_rows}) == len(identity_rows), 'source_rgb_disjoint')
    exclusions = set(s['image'] for s in read(stage/'prior_probe_exclusions.json')['samples'])
    for c in old['classes'].values():
        for seed in c['references'].values():
            for ids in seed.values():
                exclusions.update(ids)
    check.yes(exclusions == {s['image'] for s in manifest['exclusions']}, 'exclusion_ID_set')
    check.yes(not exclusions.intersection(s['image'] for s in samples), 'prior_ID_exclusion')
    blocked_bytes = {s['sha256'] for s in manifest['exclusions']}
    blocked_rgb = {s['rgb_sha256'] for s in manifest['exclusions']}
    check.yes(not blocked_bytes.intersection(s['sha256'] for s in samples), 'prior_byte_exclusion')
    check.yes(not blocked_rgb.intersection(s['rgb_sha256'] for s in samples), 'prior_rgb_exclusion')
    # Audit exact native identity when data is supplied. This is CPU-only decoding.
    native_cache = {}
    if args.data:
        for row in identity_rows + manifest['exclusions']:
            image = row['image']
            if image not in native_cache:
                with Image.open(args.data/image) as im:
                    native_cache[image] = np.asarray(im.convert('RGB')).copy()
            arr = native_cache[image]
            check.yes(digest(args.data/image) == row['sha256'], 'native_file_sha', image)
            check.yes(hashlib.sha256(str(arr.shape).encode()+arr.tobytes()).hexdigest() == row['rgb_sha256'], 'decoded_rgb_sha', image)
    source_map = {s['image']: s for s in old['samples']}
    sort_key = lambda image: hashlib.sha256((p['selection_salt']+'|'+image).encode()).hexdigest()
    seen_bytes, seen_rgb = set(blocked_bytes), set(blocked_rgb)
    for cls in p['classes']:
        rows = [r for r in samples if r['class_name'] == cls]
        check.yes(Counter(r['role'] for r in rows) == {'fit': 8, 'screen': 16}, 'split_counts', cls)
        check.yes(rows == sorted(rows, key=lambda r: sort_key(r['image'])), 'selection_order', cls)
        check.yes([r['role'] for r in rows] == ['fit']*8+['screen']*16, 'role_order', cls)
        for r in rows:
            s = source_map[r['image']]
            check.yes(s['role'] == 'train' and s['label'] == 0 and s['class_name'] == cls, 'normal_train_source', r['image'])
        check.yes([r['image'] for r in manifest['references'][cls]] == old['classes'][cls]['references']['17']['4'], 'reference_identity', cls)
        expected_parity = sorted([s['image'] for s in old['samples'] if s['class_name'] == cls and s['role'] == 'calibration' and s['label'] == 0], key=sort_key)[:2]
        check.yes([r['image'] for r in manifest['parities'][cls]] == expected_parity, 'parity_identity', cls)
        if args.data:
            candidates = sorted([s['image'] for s in old['samples'] if s['class_name'] == cls and s['role'] == 'train' and s['label'] == 0 and s['image'] not in exclusions], key=sort_key)
            chosen = []
            for image in candidates:
                path = args.data/image
                with Image.open(path) as im:
                    rgb = np.asarray(im.convert('RGB')).copy()
                bytehash = digest(path)
                rgbhash = hashlib.sha256(str(rgb.shape).encode()+rgb.tobytes()).hexdigest()
                if bytehash in seen_bytes or rgbhash in seen_rgb:
                    continue
                chosen.append(image); seen_bytes.add(bytehash); seen_rgb.add(rgbhash)
                if len(chosen) == 24:
                    break
            check.yes(chosen == [r['image'] for r in rows], 'exact_selection_rebuild', cls)
            for r in manifest['parities'][cls]:
                seen_bytes.add(r['sha256']); seen_rgb.add(r['rgb_sha256'])
    ledger = [json.loads(line) for line in (run/'forward_ledger.jsonl').read_text().splitlines()]
    check.yes([r['n'] for r in ledger] == list(range(1, len(ledger)+1)), 'forward_sequence')
    check.yes(len(ledger) == p['forward_planned'] == receipt['forward_count'] and len(ledger) <= p['forward_hard_cap'], 'forward_budget')
    expected_ids = []
    for cls in p['classes']:
        expected_ids += [f'reference|{r["image"]}|{angle}' for r in manifest['references'][cls] for angle in p['rotations']]
        expected_ids += [f'parity|{r["image"]}' for r in manifest['parities'][cls]]
        for s in (r for r in samples if r['class_name'] == cls):
            expected_ids += [f'clean|{s["image"]}', f'sham|{s["image"]}']
            expected_ids += [f'edit|{s["image"]}|{anchor}|{family}|{amp}' for anchor in range(4) for family, amp in p['probes']+p['challenges']]
    check.yes([r['identity'] for r in ledger] == expected_ids, 'exact_forward_identity_order')
    for parity in receipt['parity']:
        check.yes(max(parity['historical_error'], parity['fp64_error']) <= p['parity_tolerance'], 'parity_report', parity['image'])
        check.close(parity['historical_error'], abs(parity['score']-parity['historical']), 'parity_arithmetic', 1e-12)
    thresholds = read(repo/'research/outputs/course_p1p2/metrics_by_class.json')['ad_common448_k4_s17']
    images = []
    for sample in samples:
        image = sample['image']
        entry = read(inference/(key(image)+'.json'))
        for field in ['image', 'class_name', 'role', 'sha256', 'rgb_sha256']:
            check.yes(entry[field] == sample[field], 'record_identity', (image, field))
        with np.load(inference/(key(image)+'.npz'), allow_pickle=False) as arr:
            raw, keep = arr['raw'], arr['keep']
        check.yes(raw.shape == (34, 32, 32) and keep.shape == (32, 32), 'map_shapes', image)
        check.yes(bool(np.isfinite(raw).all()) and raw.min() >= 0, 'finite_nonnegative_maps', image)
        check.yes(np.max(np.abs(raw[0]-raw[1])) <= p['sham_tolerance'], 'identity_sham_map', image)
        aa = reconstruct_anchors(keep)
        check.yes([a['anchor'] for a in entry['anchors']] == aa, 'anchor_geometry', image)
        clean = reconstruct_map(raw[0], keep)
        top = sorted(np.where(keep, raw[0], 0).ravel())[-10:]
        # Positive float32 top-10 reduction: conservative (n+1)*eps*mean absolute rounding bound.
        top64 = np.asarray(top, dtype=np.float64)
        reduction_bound = (len(top64)+1)*np.finfo(raw.dtype).eps*max(float(np.mean(np.abs(top64))), np.finfo(raw.dtype).tiny)
        check.close(entry['clean_score'], float(top64.mean()), 'top_grid_score', reduction_bound, image)
        base = canonical(native_cache[image]) if args.data else None
        for i, a in enumerate(entry['anchors']):
            anchor = aa[i]
            if not anchor['valid']:
                check.yes(a['controls'] is None and a['measures'] == [None]*8, 'invalid_anchor_retained', image)
                continue
            l, t, r, b = anchor['box']
            roi = clean[t:b, l:r]
            tau = thresholds[sample['class_name']]
            controls = [float(roi.mean()), float(roi.max()), float(roi.std()), tau['threshold']-entry['clean_score'], tau['map_threshold']-float(roi.max()), entry['clean_score']]
            check.close(a['controls'][:6], controls, 'map_controls', 2e-7, (image, i))
            check.close(a['controls'][-3:], [anchor['row']/31, anchor['col']/31, keep.mean()], 'geometry_controls', 1e-12, (image, i))
            if args.data:
                pix = base[t:b, l:r].astype(float)/255
                gray = np.mean(pix, axis=2)
                pixel_controls = [gray.mean(), gray.std(), np.abs(gray[1:]-gray[:-1]).mean(), np.abs(gray[:, 1:]-gray[:, :-1]).mean(), *np.mean(pix, axis=(0, 1)), *np.std(pix, axis=(0, 1))]
                check.close(a['controls'][6:16], pixel_controls, 'pixel_controls', 1e-12, (image, i))
            for j, (family, amp) in enumerate(p['probes']+p['challenges']):
                edited_map = reconstruct_map(raw[2+8*i+j], keep)
                delta = float(np.mean((edited_map-clean)[t:b, l:r]))
                check.close(a['measures'][j]['delta'], delta, 'signed_roi_delta', 2e-7, (image, i, j))
                if args.data:
                    native, box, clipped = reconstruct_edit(native_cache[image], anchor, family, amp, image)
                    changed = canonical(native)
                    meta = entry['edits'][8*i+j]
                    check.yes(meta['canonical_sha256'] == hashlib.sha256(changed.tobytes()).hexdigest(), 'edit_canonical_sha', (image, i, j))
                    check.yes(meta['native_box'] == box, 'native_box', (image, i, j))
                    diff = (changed[t:b, l:r].astype(float)-base[t:b, l:r])/255
                    check.close(a['measures'][j]['energy'], math.sqrt(float(np.mean(diff**2))), 'edit_energy', 1e-12, (image, i, j))
                    check.close(a['measures'][j]['changed_fraction'], np.any(diff != 0, axis=2).mean(), 'edit_changed_fraction', 1e-12)
                    check.close(a['measures'][j]['clipped_fraction'], clipped, 'edit_clipping', 1e-12)
        complete = all(a['anchor']['valid'] and all(v and v['energy'] > p['energy_min'] for v in a['measures']) for a in entry['anchors'])
        check.yes(entry['complete'] == complete, 'support_recomputed', image)
        images.append(entry)
    support = {c: {role: sum(s['complete'] and s['class_name'] == c and s['role'] == role for s in images) for role in ['fit', 'screen']} for c in p['classes']}
    check.yes(support == results['support'], 'support_counts')
    if any(v['fit'] < p['min_fit_complete'] or v['screen'] < p['min_screen_complete'] for v in support.values()):
        check.yes(results['status'] == 'INCONCLUSIVE_SUPPORT', 'support_stop')
        return dict(status='PASS_SUPPORT_STOP_VERIFIED', support=support)
    saved_predictions = read(run/'predictions.json') if (run/'predictions.json').exists() else []
    predictions = {(r['class_name'], r['train_operator'], r['image'], r['anchor'], r['strength'], r['arm']): r for r in saved_predictions}
    check.yes(len(predictions) == len(saved_predictions), 'unique_prediction_keys')
    loss = defaultdict(lambda: defaultdict(list))
    scales = {}
    for cls in p['classes']:
        valid = [s for s in images if s['complete'] and s['class_name'] == cls]
        local = [a['controls'][0] for s in valid if s['role'] == 'fit' for a in s['anchors']]
        scale = linear_quantile(local, .75)-linear_quantile(local, .25)
        scales[cls] = scale
        if scale <= p['iqr_min']:
            check.yes(results['status'] == 'INCONCLUSIVE_TARGET_SCALE', 'scale_stop')
            return dict(status='PASS_TARGET_SCALE_STOP_VERIFIED', support=support, scales=scales)
        check.close(results['scales'][cls], scale, 'fit_only_scale', 1e-12, cls)
        for train in [0, 1]:
            matrices = {}
            for role, operator in [('fit', train), ('screen', 1-train)]:
                rows = []
                for s in valid:
                    if s['role'] != role:
                        continue
                    shift = 1 + int(hashlib.sha256((p['selection_salt']+'|shuffle|'+s['image']).encode()).hexdigest()[:8], 16) % 3
                    check.yes(shift in [1, 2, 3], 'shuffle_derangement')
                    for i, a in enumerate(s['anchors']):
                        for strength in range(2):
                            j = 4 + 2*operator + strength
                            target = a['measures'][j]
                            controls = a['controls'] + [v['energy'] for v in a['measures'][:4]] + [p['challenges'][j-4][1], target['energy'], target['changed_fraction'], target['clipped_fraction']]
                            check.yes(len(controls) == 27, 'control_dimension')
                            row = dict(image=s['image'], anchor=i, strength=p['challenges'][j-4][1], target=target['delta']/scale, simple=controls)
                            row['probe'] = controls + [v['delta']/scale for v in a['measures'][:4]]
                            row['shuffle'] = controls + [v['delta']/scale for v in s['anchors'][(i+shift)%4]['measures'][:4]]
                            rows.append(row)
                matrices[role] = rows
            fit, screen = matrices['fit'], matrices['screen']
            check.yes(not set(r['image'] for r in fit).intersection(r['image'] for r in screen), 'ridge_source_isolation')
            train_name = ['shift', 'flip'][train]
            for arm in ['simple', 'probe', 'shuffle']:
                yh = fitted_prediction([r[arm] for r in fit], [r['target'] for r in fit], [r[arm] for r in screen], p['ridge_lambda_mean_loss'])
                errors = []
                for row, estimate in zip(screen, yh):
                    saved = predictions[(cls, train_name, row['image'], row['anchor'], row['strength'], arm)]
                    check.yes(saved['test_operator'] == ['flip', 'shift'][train], 'heldout_operator')
                    check.close(saved['target'], row['target'], 'prediction_target', 1e-12)
                    check.close(saved['prediction'], estimate, 'ridge_augmented_lstsq_prediction', 1e-8)
                    value = abs(estimate-row['target'])
                    loss[(cls, row['image'])][arm].append(float(value))
                    errors.append(value)
                block = next(r for r in results['per_class_direction'] if r['class_name'] == cls and r['train_operator'] == train_name)
                check.close(block['mae'][arm], np.mean(errors), 'direction_MAE', 1e-8)
                check.close(block['raw_mae'][arm], np.mean(errors)*scale, 'direction_raw_MAE', 1e-8)
    expected_predictions = sum(support[c]['screen'] for c in p['classes']) * 4 * 2 * 2 * 3
    check.yes(len(predictions) == expected_predictions, 'prediction_count')
    grouped = read(run/'image_losses.json')
    check.yes(len(grouped) == len(loss), 'image_cluster_count')
    reconstructed = []
    for row in grouped:
        ll = loss[(row['class_name'], row['image'])]
        check.yes(all(len(ll[a]) == 16 for a in ['simple', 'probe', 'shuffle']), 'cluster_binds_both_operators')
        record = dict(class_name=row['class_name'], image=row['image'])
        for arm in ['simple', 'probe', 'shuffle']:
            record[arm] = float(np.mean(ll[arm]))
            check.close(row[arm], record[arm], 'source_image_MAE', 1e-8)
        reconstructed.append(record)
    conclusions = {}
    for name, left, right in [('primary', 'simple', 'probe'), ('local_specificity', 'shuffle', 'probe')]:
        values = [[r[left]-r[right] for r in sorted(reconstructed, key=lambda r: r['image']) if r['class_name'] == cls] for cls in p['classes']]
        effect = float(np.mean([np.mean(v) for v in values]))
        interval = clustered_interval(values, p)
        check.close(results['contrasts'][name]['delta'], effect, 'macro_effect', 1e-8, name)
        check.close(results['contrasts'][name]['ci95'], interval, 'image_cluster_CI', 1e-8, name)
        conclusions[name] = dict(delta=effect, ci95=interval)
    for arm in ['simple', 'probe', 'shuffle']:
        macro = np.mean([np.mean([r[arm] for r in reconstructed if r['class_name'] == c]) for c in p['classes']])
        check.close(results['macro_mae'][arm], macro, 'macro_MAE', 1e-8, arm)
    lo, hi = conclusions['primary']['ci95']
    status = 'PREDICTIVE_INCREMENT_SUPPORTED' if lo > 0 else ('NOT_SUPPORTED_CURRENT_DESIGN' if hi <= 0 else 'INCONCLUSIVE')
    check.yes(results['status'] == status, 'primary_separate_verdict')
    check.yes(results['replacement'] == p['replacement'] and 'NOT_ASSESSED' in results['replacement'], 'replacement_not_assessed')
    check.close(results['relative_mae_improvement'], conclusions['primary']['delta']/results['macro_mae']['simple'], 'relative_improvement', 1e-8)
    return dict(status='PASS_INDEPENDENT_CPU_RECONSTRUCTION', producer_status=status, support=support, scales=scales, contrasts=conclusions)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--data', type=Path, help='Native VisA root; enables decoded identity, exact selection, editing and pixel-control verification')
    parser.add_argument('--output', type=Path, required=True, help='New receipt JSON; no overwrite')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    check = Checks()
    paths = [p for p in args.run.rglob('*') if p.is_file() and p.suffix in ['.json', '.jsonl', '.npz']]
    before = {str(p): digest(p) for p in paths}
    result = dict(status='FAIL', scope='Independent CPU reconstruction without importing producer modules', new_GPU_calls=0, new_encoder_calls=0, new_model_fits=0,
                  audit_refits='Independent closed-form ridge reconstruction from saved measurements; not a new scientific model selection or experiment.',
                  limitations=['DINO features, PCA keep-mask and full NN distances cannot be reconstructed from raw32 grids alone.', 'Bootstrap resamples original screen-source images conditional on fixed fit, reference bank and classes; not independent confirmation.', 'The bootstrap RNG is intentionally identical to replay the frozen Monte Carlo calculation; statistic and aggregation are implemented independently.', 'No evaluation of real defects, detection quality or baseline replacement.'])
    if args.data is None:
        result['limitations'].append('Native input bytes, decoded pixels, exact candidate selection, edit images and pixel controls not checked: --data omitted.')
    try:
        result.update(audit(args, check))
    except Exception as exc:
        result['error'] = repr(exc)
        raise
    finally:
        unchanged = {str(p): digest(p) for p in paths} == before
        result.update(check_counts=dict(check.counts), maximum_errors=dict(check.maximum_errors), run_input_hashes=before, run_inputs_unchanged=unchanged,
                      auditor_sha256=digest(__file__), numpy_version=np.__version__)
        if not unchanged:
            result['status'] = 'FAIL_INPUT_CHANGED'
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write('\n')
    print(json.dumps({k: result[k] for k in ['status', 'producer_status', 'check_counts', 'maximum_errors'] if k in result}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
