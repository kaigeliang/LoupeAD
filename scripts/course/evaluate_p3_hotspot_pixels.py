"""Post-export, CPU pixel/region evaluation of the frozen P3 hotspot maps.

Each configuration writes a private part; --aggregate is the only writer of
portable aggregate outputs. No original prediction, annotation or receipt is
modified, and image decisions never gate maps.
"""
from pathlib import Path
import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.ndimage import label
from research.course.metrics import PixelHistogram
from research.course.p3_readout import CONFIGS, normal_threshold

OUT = ROOT / 'research/outputs/course_p3_hotspot_v1'
RUN = ROOT / 'runs/course_p3_hotspot_v1'
OLD = ROOT / 'research/outputs/course_p3_readout_v1'
BASE = ROOT / 'research/outputs/course_p1p2'
RAW = ROOT / 'runs/course_p1p2_v1/predictions'
DATA = ROOT / 'data/visa_course/raw'
ARMS = ('M', 'C', 'H')
PIXEL_METRICS = ('pixel_auroc', 'pixel_ap', 'aupro_005', 'aupro_030')
TOLERANCE = .001
STRUCTURE = np.ones((3, 3), dtype=np.uint8)


def read(path):
    return json.loads(Path(path).read_text())


def gzread(path):
    with gzip.open(path, 'rt') as stream:
        return json.load(stream)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def signature(path):
    st = Path(path).stat()
    return [st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino]


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    text = json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n'
    if path.suffix == '.gz':
        with gzip.GzipFile(filename=str(temp), mode='wb', mtime=0) as stream:
            stream.write(text.encode())
    else:
        temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    os.replace(temp, path)


def csvwrite(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    assert rows, path
    fields = list(dict.fromkeys(key for row in rows for key in row))
    text = io.StringIO(newline='')
    writer = csv.DictWriter(text, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    temp = path.with_suffix(path.suffix + '.tmp')
    if path.suffix == '.gz':
        with gzip.GzipFile(filename=str(temp), mode='wb', mtime=0) as stream:
            stream.write(text.getvalue().encode())
    else:
        temp.write_text(text.getvalue())
    os.replace(temp, path)


def key(image):
    return hashlib.sha256(image.encode()).hexdigest()[:20]


def log(message):
    print(message, flush=True)


def exact_pixel_curve(maps, gts):
    """Independent tied-score ranking/region oracle, without bounded scores."""
    if not maps or len(maps) != len(gts):
        raise ValueError('Matching nonempty map and GT lists required')
    values, labels, masses, regions = [], [], [], 0
    for amap, gt in zip(maps, gts):
        a, g = np.asarray(amap, dtype=np.float64), np.asarray(gt, dtype=bool)
        if a.ndim != 2 or a.shape != g.shape or not np.isfinite(a).all():
            raise ValueError('Finite 2-D maps matching GT required')
        cc, n = label(g, STRUCTURE)
        mass = np.zeros(a.shape, dtype=np.float64)
        if n:
            areas = np.bincount(cc.ravel())
            mass[g] = 1. / areas[cc[g]]
        values.append(a.ravel())
        labels.append(g.ravel())
        masses.append(mass.ravel())
        regions += n
    scores, y, mass = np.concatenate(values), np.concatenate(labels), np.concatenate(masses)
    npos, nneg = int(y.sum()), int((~y).sum())
    if not npos or not nneg or not regions:
        raise ValueError('Both pixel labels and at least one region required')
    order = np.argsort(-scores, kind='stable')
    sorted_scores, sorted_y = scores[order], y[order]
    ends = np.r_[np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]), len(scores) - 1]
    tp = np.cumsum(sorted_y, dtype=np.int64)[ends]
    fp = ends + 1 - tp
    fpr, tpr = np.r_[0., fp / nneg], np.r_[0., tp / npos]
    pro = np.r_[0., np.cumsum(mass[order], dtype=np.float64)[ends] / regions]
    ap = float(np.sum(np.diff(np.r_[0, tp]) / npos * tp / (tp + fp)))

    def area(limit):
        x0, x1, y0, y1 = fpr[:-1], fpr[1:], pro[:-1], pro[1:]
        keep = (x1 > x0) & (x0 < limit)
        stop = np.minimum(x1[keep], limit)
        end_y = y0[keep] + (y1[keep] - y0[keep]) * (stop - x0[keep]) / (x1[keep] - x0[keep])
        return float(np.sum((stop - x0[keep]) * (y0[keep] + end_y) * .5) / limit)

    trapezoid = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz
    return dict(pixel_auroc=float(trapezoid(tpr, fpr)), pixel_ap=ap,
                aupro_005=area(.05), aupro_030=area(.30), regions=int(regions),
                anomaly_pixels=npos, normal_pixels=nneg)


def size_group(area_448):
    return '<=1patch' if area_448 <= 196 else '<=4patches' if area_448 <= 784 else '>4patches'


def load_annotation(sample):
    """Read original masks directly; never create or alter old gt_audit files."""
    from PIL import Image
    if not sample['mask']:
        return np.zeros((448, 448), dtype=bool), None, dict(
            original_regions=0, represented_original_regions_448=0,
            lost_original_regions_448=0, binary_regions_448=0,
            anomaly_pixels_original=0, anomaly_pixels_448=0)
    with Image.open(DATA / sample['mask']) as image:
        raw = np.asarray(image.convert('L')) > 0
        gt = np.asarray(image.convert('L').resize((448, 448), Image.Resampling.NEAREST)) > 0
    original_cc, n = label(raw, STRUCTURE)
    projected = np.asarray(Image.fromarray(original_cc.astype(np.int32)).resize((448, 448), Image.Resampling.NEAREST))
    assert np.array_equal(projected > 0, gt)
    represented = int(np.count_nonzero(np.unique(projected)))
    _, binary_n = label(gt, STRUCTURE)
    audit = dict(original_regions=int(n), represented_original_regions_448=represented,
                 lost_original_regions_448=int(n) - represented, binary_regions_448=int(binary_n),
                 anomaly_pixels_original=int(raw.sum()), anomaly_pixels_448=int(gt.sum()),
                 original_hw=list(raw.shape))
    return gt, original_cc, audit


def validate_inputs():
    frozen = read(OUT / 'execution_protocol.json')
    for path, expected in frozen['source_sha256'].items():
        assert sha(ROOT / path) == expected, ('Changed frozen source', path)
    own = str(Path(__file__).resolve().relative_to(ROOT))
    assert own in frozen['source_sha256'], 'Pixel evaluator must be frozen before scoring'
    receipt = read(OUT / 'score_receipts/primary.json')
    expected = {'scores/primary.json.gz': 'scores_sha256',
                'parameters/primary.json': 'parameters_sha256',
                'derived_inventory.json.gz': 'derived_inventory_sha256'}
    for path, field in expected.items():
        assert sha(OUT / path) == receipt[field], ('Changed frozen export', path)
    old_inventory_path = OLD / 'source_inventory.json.gz'
    assert sha(old_inventory_path) == read(OLD / 'extraction_receipt.json')['source_inventory_sha256']
    fingerprint = dict(execution_protocol_sha256=sha(OUT / 'execution_protocol.json'),
                       score_receipt_sha256=sha(OUT / 'score_receipts/primary.json'),
                       evaluator_sha256=sha(__file__), metric_kernel_sha256=sha(ROOT / 'research/course/metrics.py'),
                       source_inventory_sha256=sha(old_inventory_path),
                       manifest_sha256=sha(BASE / 'manifest.json'))
    return (fingerprint, gzread(old_inventory_path), gzread(OUT / 'derived_inventory.json.gz'),
            read(OUT / 'parameters/primary.json'), read(BASE / 'manifest.json'))


def inventory_bytes(path, inventory, verify_hash):
    relative = str(path.relative_to(ROOT))
    entry = inventory[relative]
    before = signature(path)
    assert before == entry['stat'], ('Changed map stat', relative)
    payload = path.read_bytes()
    if verify_hash:
        assert hashlib.sha256(payload).hexdigest() == entry['sha256'], relative
    assert signature(path) == before, ('Map changed while reading', relative)
    return payload


def load_maps(cid, sample, source_inventory, derived_inventory, verify_hash=False):
    suffix = Path(cid) / sample['class_name'] / (key(sample['image']) + '.npz')
    with np.load(io.BytesIO(inventory_bytes(RAW / suffix, source_inventory, verify_hash)), allow_pickle=False) as arrays:
        original = arrays['map'].astype(np.float64)
    with np.load(io.BytesIO(inventory_bytes(RUN / 'maps' / suffix, derived_inventory, verify_hash)), allow_pickle=False) as arrays:
        maps = {'M': original, 'C': arrays['C'].copy(), 'H': arrays['H'].copy()}
    for arm, amap in maps.items():
        assert amap.shape == (448, 448) and np.isfinite(amap).all(), (cid, sample['image'], arm)
    return maps


def component_rows(cid, sample, arm, amap, gt, original_cc, threshold):
    """Coverage in projected448 and original components, without image gating."""
    common = dict(configuration=cid, class_name=sample['class_name'], image=sample['image'], arm=arm,
                  map_threshold=float(threshold))
    rows = []
    cc, n = label(gt, STRUCTURE)
    for index in range(1, n + 1):
        region = cc == index
        area = int(region.sum())
        coverage = float(np.mean(amap[region] > threshold))
        rows.append(dict(**common, resolution='448', component_id=index, area_pixels=area,
                         area_fraction=area / gt.size, equivalent_area_448=float(area),
                         size_group=size_group(area), coverage=coverage, detected_any=bool(coverage > 0),
                         peak=float(amap[region].max())))
    if original_cc is not None:
        import cv2
        upsampled = cv2.resize(amap, (original_cc.shape[1], original_cc.shape[0]), interpolation=cv2.INTER_LINEAR)
        for index in range(1, int(original_cc.max()) + 1):
            region = original_cc == index
            area = int(region.sum())
            fraction = area / original_cc.size
            equivalent = fraction * 448 * 448
            coverage = float(np.mean(upsampled[region] > threshold))
            rows.append(dict(**common, resolution='original', component_id=index, area_pixels=area,
                             area_fraction=fraction, equivalent_area_448=equivalent,
                             size_group=size_group(equivalent), coverage=coverage, detected_any=bool(coverage > 0),
                             peak=float(upsampled[region].max())))
    return rows


def verify_unchanged_inputs(cid, source_inventory, derived_inventory):
    for inventory in (source_inventory, derived_inventory):
        for name, entry in inventory.items():
            if '/' + cid + '/' in name:
                assert signature(ROOT / name) == entry['stat'], ('Changed input', name)


def evaluate_configuration(cid):
    start = time.perf_counter()
    fingerprint, source_inventory, derived_inventory, parameters, manifest = validate_inputs()
    part_path = RUN / 'pixel_parts' / (cid + '.json.gz')
    if part_path.exists():
        part = gzread(part_path)
        assert part['fingerprint'] == fingerprint, 'Existing pixel part uses different frozen inputs; preserve it'
        verify_unchanged_inputs(cid, source_inventory, derived_inventory)
        for name, entry in part['gt_inventory'].items():
            assert signature(ROOT / name) == entry['stat'], ('Changed GT', name)
        assert part['status'] == 'PASS', 'Existing pixel part is blocked; inspect rather than overwrite'
        log(f'pixel {cid}: verified completed part, unchanged inputs')
        return
    split = read(ROOT / 'research/outputs/p3_design_20261022/normal_split_design.json')['classes']
    rows, components, prediction_rows, audits, checks, issues, gt_inventory = [], [], [], [], [], [], {}
    for cls in manifest['classes']:
        samples = sorted((s for s in manifest['samples'] if s['class_name'] == cls and s['role'] == 'test'), key=lambda s: s['image'])
        calibration = {s['image']: s for s in manifest['samples'] if s['class_name'] == cls and s['role'] == 'calibration'}
        normal_maxima = {arm: [] for arm in ARMS}
        for image in split[cls]['normal_threshold']:
            maps = load_maps(cid, calibration[image], source_inventory, derived_inventory, True)
            for arm in ARMS:
                normal_maxima[arm].append(float(maps[arm].max()))
        thresholds = parameters[cid][cls]['map_thresholds']
        for arm in ARMS:
            assert normal_threshold(normal_maxima[arm]) == thresholds[arm], ('Map threshold mismatch', cid, cls, arm)
        ranges = {arm: [float('inf'), -float('inf')] for arm in ARMS}
        normals = [s for s in samples if not s['label']][:4]
        anomalies = []
        for sample in samples:
            maps = load_maps(cid, sample, source_inventory, derived_inventory, True)
            for arm in ARMS:
                ranges[arm][0] = min(ranges[arm][0], float(maps[arm].min()))
                ranges[arm][1] = max(ranges[arm][1], float(maps[arm].max()))
            if sample['mask']:
                path = DATA / sample['mask']
                name = str(path.relative_to(ROOT))
                before = signature(path)
                gt, _, _ = load_annotation(sample)
                gt_inventory[name] = dict(sha256=sha(path), stat=before)
                assert signature(path) == before
                if gt.any() and len(anomalies) < 4:
                    anomalies.append(sample)
        assert len(normals) == len(anomalies) == 4, (cid, cls, 'Oracle requires 4 normal and 4 projected-positive anomaly images')
        selected = normals + anomalies
        selected_ids = {s['image'] for s in selected}
        oracle_maps, oracle_gts = {arm: [] for arm in ARMS}, []
        histograms = {arm: [PixelHistogram(*ranges[arm], bins) for bins in (65536, 131072)] for arm in ARMS}
        aggregate = {arm: dict(background_positive_pixels=0, background_pixels=0, normal_image_positive_pixels=0,
                               normal_image_pixels=0, anomalous_image_background_positive_pixels=0,
                               anomalous_image_background_pixels=0) for arm in ARMS}
        for sample in samples:
            maps = load_maps(cid, sample, source_inventory, derived_inventory)
            gt, original_cc, audit = load_annotation(sample)
            audits.append(dict(configuration=cid, class_name=cls, image=sample['image'], **audit))
            if sample['image'] in selected_ids:
                oracle_gts.append(gt.copy())
                for arm in ARMS:
                    oracle_maps[arm].append(maps[arm].copy())
            for arm in ARMS:
                amap, tau = maps[arm], thresholds[arm]
                for hist in histograms[arm]:
                    hist.add(amap, gt)
                pred = amap > tau
                bg_total, bg_positive = int((~gt).sum()), int((pred & ~gt).sum())
                a = aggregate[arm]
                a['background_pixels'] += bg_total
                a['background_positive_pixels'] += bg_positive
                prefix = 'anomalous_image_background' if sample['label'] else 'normal_image'
                a[prefix + '_pixels'] += bg_total
                a[prefix + '_positive_pixels'] += bg_positive
                prediction_rows.append(dict(configuration=cid, class_name=cls, image=sample['image'], label=int(sample['label']),
                                            arm=arm, map_threshold=float(tau), map_min=float(amap.min()), map_max=float(amap.max()),
                                            thresholded_pixel_fraction=float(pred.mean()), background_positive_pixels=bg_positive,
                                            background_pixels=bg_total, background_pixel_fpr=bg_positive / bg_total,
                                            anomaly_pixels=int(gt.sum()), anomaly_pixel_coverage=float(pred[gt].mean()) if gt.any() else None))
                components.extend(component_rows(cid, sample, arm, amap, gt, original_cc, tau))
        for arm in ARMS:
            coarse, fine = [h.result() for h in histograms[arm]]
            bin_delta = {name: abs(coarse[name] - fine[name]) for name in PIXEL_METRICS}
            exact = exact_pixel_curve(oracle_maps[arm], oracle_gts)
            # Use the SAME full class score range for the subset oracle check.
            subset_hist = [PixelHistogram(*ranges[arm], bins) for bins in (65536, 131072)]
            for amap, gt in zip(oracle_maps[arm], oracle_gts):
                for hist in subset_hist:
                    hist.add(amap, gt)
            subset_values = [h.result() for h in subset_hist]
            oracle_delta = {str(bins): {name: abs(value[name] - exact[name]) for name in PIXEL_METRICS}
                            for bins, value in zip((65536, 131072), subset_values)}
            valid = max(bin_delta.values()) <= TOLERANCE and max(v for d in oracle_delta.values() for v in d.values()) <= TOLERANCE
            if not valid:
                issues.append(dict(configuration=cid, class_name=cls, arm=arm, bin_delta=bin_delta, oracle_delta=oracle_delta))
            counts = aggregate[arm]
            row = dict(configuration=cid, class_name=cls, arm=arm, map_threshold=float(thresholds[arm]),
                       map_range_low=ranges[arm][0], map_range_high=ranges[arm][1], histogram_bins=65536,
                       approximation_status='PASS_BIN_AND_EXACT_SUBSET' if valid else 'BLOCKED_NUMERICAL_PRECISION',
                       **{name: coarse[name] for name in PIXEL_METRICS},
                       bin_doubling_max_abs_delta=max(bin_delta.values()),
                       oracle_max_abs_delta=max(v for d in oracle_delta.values() for v in d.values()),
                       **counts, regions=coarse['regions'], anomaly_pixels=coarse['anomaly_pixels'], normal_pixels=coarse['normal_pixels'])
            row['background_pixel_fpr'] = counts['background_positive_pixels'] / counts['background_pixels']
            row['normal_image_pixel_fpr'] = counts['normal_image_positive_pixels'] / counts['normal_image_pixels']
            row['anomalous_image_background_pixel_fpr'] = counts['anomalous_image_background_positive_pixels'] / counts['anomalous_image_background_pixels']
            rows.append(row)
            checks.append(dict(configuration=cid, class_name=cls, arm=arm,
                               images=[s['image'] for s in samples if s['image'] in selected_ids],
                               score_range=ranges[arm], pixels=sum(a.size for a in oracle_maps[arm]), exact=exact,
                               histogram_65536=subset_values[0], histogram_131072=subset_values[1],
                               oracle_abs_delta=oracle_delta, full_bin_doubling_abs_delta=bin_delta))
        log(f'pixel {cid}/{cls}: 3 maps, full metrics + exact subset + original/448 coverage; issues={len(issues)}')
    verify_unchanged_inputs(cid, source_inventory, derived_inventory)
    for name, entry in gt_inventory.items():
        assert signature(ROOT / name) == entry['stat'], ('Changed GT', name)
    part = dict(status='PASS' if not issues else 'BLOCKED_NUMERICAL_PRECISION', configuration=cid,
                fingerprint=fingerprint, class_arm_rows=rows, components=components, predictions=prediction_rows,
                mask_resolution_audit=audits, oracle_checks=checks, precision_issues=issues,
                gt_inventory=gt_inventory, wall_seconds=time.perf_counter() - start,
                scope='Frozen primary split only; original maps untouched; image decisions do not gate maps')
    write(part_path, part)
    if issues:
        raise RuntimeError(f'{cid}: {len(issues)} numerical precision checks exceed {TOLERANCE}; blocked part saved')
    log(f'pixel {cid}: PASS; part={part_path}')


def aggregate_parts():
    fingerprint, source_inventory, derived_inventory, _, manifest = validate_inputs()
    parts = []
    for cid in CONFIGS:
        path = RUN / 'pixel_parts' / (cid + '.json.gz')
        part = gzread(path)
        assert part['configuration'] == cid and part['fingerprint'] == fingerprint, ('Stale part', cid)
        verify_unchanged_inputs(cid, source_inventory, derived_inventory)
        for name, entry in part['gt_inventory'].items():
            assert signature(ROOT / name) == entry['stat'], ('Changed GT', name)
        parts.append(part)
    issues = [row for part in parts for row in part['precision_issues']]
    if issues or any(part['status'] != 'PASS' for part in parts):
        write(OUT / 'pixel_verification.json', dict(status='BLOCKED_NUMERICAL_PRECISION', fingerprint=fingerprint,
                                                   precision_issues=issues, partial_results_location='runs/course_p3_hotspot_v1/pixel_parts'))
        raise RuntimeError('Pixel precision check failed; final metric tables not published')
    rows = [row for part in parts for row in part['class_arm_rows']]
    assert len(rows) == len(CONFIGS) * len(manifest['classes']) * len(ARMS) == 72
    components = [row for part in parts for row in part['components']]
    predictions = [row for part in parts for row in part['predictions']]
    checks = [row for part in parts for row in part['oracle_checks']]
    macro = {}
    names = PIXEL_METRICS + ('background_pixel_fpr', 'normal_image_pixel_fpr', 'anomalous_image_background_pixel_fpr')
    for cid in CONFIGS:
        macro[cid] = {}
        for arm in ARMS:
            selected = [r for r in rows if r['configuration'] == cid and r['arm'] == arm]
            assert len(selected) == 6
            macro[cid][arm] = {name: float(np.mean([r[name] for r in selected])) for name in names}
    macro['ad_k4_mean'] = {}
    for arm in ARMS:
        macro['ad_k4_mean'][arm] = {name: float(np.mean([macro[cid][arm][name] for cid in CONFIGS[1:]])) for name in names}
        macro['ad_k4_mean'][arm].update({name + '_seed_sd': float(np.std([macro[cid][arm][name] for cid in CONFIGS[1:]], ddof=1)) for name in names})
    groups = []
    for cid in CONFIGS:
        for arm in ARMS:
            for resolution in ('448', 'original'):
                for group in ('<=1patch', '<=4patches', '>4patches'):
                    selected = [r for r in components if r['configuration'] == cid and r['arm'] == arm and r['resolution'] == resolution and r['size_group'] == group]
                    if selected:
                        groups.append(dict(configuration=cid, arm=arm, resolution=resolution, size_group=group,
                                           components=len(selected), any_hit_fraction=float(np.mean([r['detected_any'] for r in selected])),
                                           mean_coverage=float(np.mean([r['coverage'] for r in selected])),
                                           coverage_ge_10pct_fraction=float(np.mean([r['coverage'] >= .1 for r in selected])),
                                           coverage_ge_50pct_fraction=float(np.mean([r['coverage'] >= .5 for r in selected]))))
    csvwrite(OUT / 'pixel_per_class.csv', rows)
    write(OUT / 'pixel_macro.json', macro)
    csvwrite(OUT / 'pixel_components.csv.gz', components)
    csvwrite(OUT / 'pixel_prediction_details.csv.gz', predictions)
    csvwrite(OUT / 'pixel_component_groups.csv', groups)
    write(OUT / 'pixel_oracle_validation.json', dict(status='PASS', tolerance=TOLERANCE, checks=checks,
          selection='First4 sorted normal IDs + first4 sorted anomaly IDs with positive nearest448 GT, each class/configuration; same IDs across M/C/H',
          scope='Exact tied-score subset validation; full class metrics remain approximate histograms'))
    audits = parts[0]['mask_resolution_audit']
    write(OUT / 'pixel_mask_resolution_audit.json', dict(images=audits,
          totals={name: sum(r[name] for r in audits) for name in ('original_regions', 'represented_original_regions_448', 'lost_original_regions_448', 'binary_regions_448')},
          scope='Unique 960 test images; repeated model/seed evaluations not counted as new annotations'))
    names = ['pixel_per_class.csv', 'pixel_macro.json', 'pixel_components.csv.gz', 'pixel_prediction_details.csv.gz',
             'pixel_component_groups.csv', 'pixel_oracle_validation.json', 'pixel_mask_resolution_audit.json']
    write(OUT / 'pixel_verification.json', dict(status='PASS', fingerprint=fingerprint,
          configurations=len(CONFIGS), class_map_rows=len(rows), exact_subsets=len(checks),
          prediction_rows=len(predictions), component_rows=len(components),
          max_full_bin_doubling_abs_delta=max(r['bin_doubling_max_abs_delta'] for r in rows),
          max_exact_subset_abs_delta=max(r['oracle_max_abs_delta'] for r in rows), tolerance=TOLERANCE,
          normal_threshold_count=50, threshold_rank=49, map_arms=list(ARMS),
          image_decision_gating=False, original_maps_unchanged=True, model_forward=0,
          wall_seconds_by_configuration={p['configuration']: p['wall_seconds'] for p in parts},
          parts_sha256={p['configuration']: sha(RUN / 'pixel_parts' / (p['configuration'] + '.json.gz')) for p in parts},
          files_sha256={name: sha(OUT / name) for name in names},
          scope='Development benchmark; full metrics are checked histograms, not exact full-dataset metrics'))
    log('pixel aggregate: PASS; 72 class/map metrics, 72 exact subsets, 448/original region coverage')


if __name__ == '__main__':
    import fcntl
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--configuration', choices=CONFIGS)
    group.add_argument('--aggregate', action='store_true')
    args = parser.parse_args()
    lock_dir = RUN / 'pixel_parts'
    lock_dir.mkdir(parents=True, exist_ok=True)
    with (lock_dir / (('aggregate' if args.aggregate else args.configuration) + '.lock')).open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.aggregate:
            aggregate_parts()
        else:
            evaluate_configuration(args.configuration)
