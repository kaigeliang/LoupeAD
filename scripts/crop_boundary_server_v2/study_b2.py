#!/usr/bin/env python3
"""Frozen normal-only B2 geometry diagnostic; no models or crop re-encoding."""
import argparse
import ast
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import signal
import subprocess
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import numpy as np
from PIL import Image, ImageDraw
import PIL
import scipy
from scipy.ndimage import gaussian_filter, label, binary_fill_holes, binary_erosion, shift

ROOT = Path(__file__).resolve().parents[2]
ENTRY = ROOT / 'research/outputs/p3_crop_boundary_v1'
PROTOCOL = ENTRY / 'member_b/server_v2/b2_protocol.json'
ARMS = ('original_absolute_contrast', 'normalized_contrast', 'fit_occupancy_quantile')
MAIN_CELLS = {(1., 0, 0): 'clean', (.7, 0, 0): 'dim_070',
              (1.3, 0, 0): 'bright_130', (1., 12, -8): 'shift_12_m8'}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    os.replace(temporary, path)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def move(a, dx, dy):
    h, w = a.shape[:2]
    nx, ny = round(dx * w / 448), round(dy * h / 448)
    def indices(n, delta):
        z = (np.arange(n) - delta) % (2 * (n - 1))
        return np.minimum(z, 2 * (n - 1) - z)
    return a[indices(h, ny)[:, None], indices(w, nx)[None, :]], np.array([nx * 448 / w, ny * 448 / h])


def photometric(a, factor):
    return np.clip(np.rint(a.astype(np.float64) * factor), 0, 255).astype(np.uint8)


def locate(a, occupancy=None):
    """Original arithmetic for valid Otsu masks; explicit invalid observations."""
    rgb = np.array(Image.fromarray(a).resize((448, 448), Image.Resampling.BILINEAR))
    gray = gaussian_filter(rgb @ np.array([.299, .587, .114]), 2)
    hist = np.bincount(np.clip(gray.astype(int), 0, 255).ravel(), minlength=256).astype(float)
    prob = hist / hist.sum()
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * np.arange(256))
    var = (mu[-1] * omega - mu) ** 2 / (omega * (1 - omega) + 1e-15)
    otsu = int(np.argmax(var))
    if occupancy is not None:
        require(0 < occupancy < 1, 'INVALID_FROZEN_OCCUPANCY')
    threshold = float(otsu) if occupancy is None else float(np.quantile(gray, 1 - occupancy, method='linear'))
    binary = gray > threshold
    lab, count = label(binary, structure=np.ones((3, 3)))
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    component = lab == sizes.argmax() if count else np.zeros_like(binary)
    mask = binary_fill_holes(component)
    spread = float(np.quantile(gray, .95) - np.quantile(gray, .05))
    z = dict(valid=False, invalid_reason='', center=None, box=None, mask=mask,
             area=float(mask.mean()), contrast=None, normalized_contrast=None,
             intensity_range=spread, touch=False, otsu=otsu, threshold=threshold,
             bright_occupancy=float(binary.mean()), threshold_tie_fraction=float(np.mean(gray == threshold)),
             component_count=int(count), selected_component_pixels=int(component.sum()),
             filled_hole_pixels=int(mask.sum() - component.sum()),
             saturation_any_channel_fraction=float(np.mean(np.any(a == 255, axis=2))),
             zero_any_channel_fraction=float(np.mean(np.any(a == 0, axis=2))))
    if not mask.any() or mask.all():
        z['invalid_reason'] = 'empty_foreground' if not mask.any() else 'all_foreground'
        return z
    yy, xx = np.nonzero(mask)
    contrast = float(np.median(gray[mask]) - np.median(gray[~mask]))
    z.update(valid=True, center=np.array([xx.mean(), yy.mean()]),
             box=[int(xx.min()), int(yy.min()), int(xx.max()), int(yy.max())],
             contrast=contrast, normalized_contrast=contrast / spread if spread > 1 else 0.,
             touch=bool(xx.min() < 2 or yy.min() < 2 or xx.max() >= 446 or yy.max() >= 446))
    return z


def parameters(fit):
    require(len(fit) > 0 and all(z['valid'] for z in fit), 'INVALID_FIT_LOCATOR_NO_RULE_CAN_BE_FROZEN')
    return dict(area_bounds=[.8 * min(z['area'] for z in fit), 1.2 * max(z['area'] for z in fit)],
                absolute_contrast_min=.8 * min(z['contrast'] for z in fit),
                normalized_contrast_min=.8 * min(z['normalized_contrast'] for z in fit))


def rejection(z, params, arm):
    if not z['valid']:
        return [z['invalid_reason']]
    reasons = []
    if z['touch']:
        reasons.append('touch')
    if not params['area_bounds'][0] <= z['area'] <= params['area_bounds'][1]:
        reasons.append('area')
    if arm == ARMS[0]:
        if z['contrast'] < params['absolute_contrast_min']:
            reasons.append('absolute_contrast')
    elif z['intensity_range'] <= 1 or z['normalized_contrast'] < params['normalized_contrast_min']:
        reasons.append('normalized_contrast_or_range')
    return reasons


def coverage(z, clean_mask, delta):
    target = shift(clean_mask.astype(np.uint8), (delta[1], delta[0]), order=0,
                   mode='constant', cval=0, prefilter=False).astype(bool)
    if not target.any() or not z['valid']:
        return dict(support_proxy_recall=None, support_proxy_precision=None, support_proxy_iou=None,
                    bbox_proxy_coverage=None, padded_bbox_proxy_coverage=None, padded_bbox_area_fraction=None)
    intersection = int((z['mask'] & target).sum())
    out = dict(support_proxy_recall=float(intersection / target.sum()),
               support_proxy_precision=float(intersection / z['mask'].sum()),
               support_proxy_iou=float(intersection / (z['mask'] | target).sum()))
    x0, y0, x1, y1 = z['box']
    for pad, key in ((0, 'bbox_proxy_coverage'), (14, 'padded_bbox_proxy_coverage')):
        box = np.zeros_like(target)
        box[max(0, y0-pad):min(448, y1+pad+1), max(0, x0-pad):min(448, x1+pad+1)] = True
        out[key] = float((box & target).sum() / target.sum())
        if pad == 14:
            out['padded_bbox_area_fraction'] = float(box.mean())
    return out


def errors(clean, light, transformed, delta):
    def distance(first, second, d):
        return float(np.max(abs(first['center'] - second['center'] - d))) if first['valid'] and second['valid'] else None
    return dict(e_light=distance(light, clean, np.zeros(2)),
                e_shift=distance(transformed, light, delta), e_total=distance(transformed, clean, delta))


def summary(rows):
    """No hidden filtering: any undefined full error/coverage blocks the gate."""
    invalid = sum(any(r[key] is None for key in ('e_total', 'e_light', 'e_shift')) for r in rows)
    accepted = [r for r in rows if not r['reject'] and all(r[key] is not None for key in ('e_total', 'e_light', 'e_shift'))]
    out = dict(n=len(rows), accepted_n=len(accepted), invalid_count=invalid,
               reject_count=sum(r['reject'] for r in rows), reject_rate=float(np.mean([r['reject'] for r in rows])))
    for field in ('e_total', 'e_light', 'e_shift'):
        for suffix, selected in (('full', rows), ('accepted_only', accepted)):
            values = [r[field] for r in selected]
            valid = bool(values) and all(v is not None for v in values)
            out[field + '_p95_' + suffix] = float(np.quantile(values, .95)) if valid else None
            out[field + '_max_' + suffix] = float(max(values)) if valid else None
    for key in ('support_proxy_recall', 'support_proxy_precision', 'support_proxy_iou',
                'bbox_proxy_coverage', 'padded_bbox_proxy_coverage'):
        values = [r[key] for r in rows]
        out[key + '_min_full'] = float(min(values)) if all(v is not None for v in values) else None
        values = [r[key] for r in accepted]
        out[key + '_min_accepted_only'] = float(min(values)) if values and all(v is not None for v in values) else None
    out['PASS'] = bool(invalid == 0 and out['e_total_p95_full'] is not None and
                       out['e_total_p95_full'] <= 1 and out['reject_rate'] <= .05 and
                       out['padded_bbox_proxy_coverage_min_full'] is not None and
                       out['padded_bbox_proxy_coverage_min_full'] >= .99)
    out['fallback_center_error'] = 'NOT_DEFINED'
    return out


def write_csv(path, rows):
    require(bool(rows), 'EMPTY_TABLE')
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def peak_rss_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == 'darwin' else value * 1024)


def check_budget(start, plan):
    require(time.monotonic() - start <= plan['resource_limits']['wall_seconds'], 'WALL_BUDGET_EXCEEDED')
    require(peak_rss_bytes() <= plan['resource_limits']['peak_rss_bytes'], 'RSS_BUDGET_EXCEEDED')


def validate_protocol(plan):
    old = read(ENTRY / 'member_b/b2_protocol.json')
    for key in ('fit_ids', 'validation_ids', 'references', 'seeds', 'K', 'normal_stress_grid'):
        require(plan[key] == old[key], 'OLD_NORMAL_IDENTITIES_OR_TRANSFORMS_CHANGED: ' + key)
    all_ids = plan['fit_ids'] + plan['validation_ids'] + [i for refs in plan['references'].values() for i in refs]
    require(len(all_ids) == len(set(all_ids)) == 62, 'NORMAL_SPLIT_OVERLAP')
    manifest = read(ENTRY / 'evidence/crop6_shift_cpu_preflight_v1/data/manifest.json')['classes']['chewinggum']
    require(not set(all_ids) & set(manifest['normal_threshold'] + manifest['test']), 'THRESHOLD_OR_TEST_LEAKAGE')
    export = read(ENTRY / 'evidence/crop6_shift_cpu_preflight_v1/data/export_receipt.json')['rgb_sha256']
    require(plan['input_sha256'] == {'rgb/' + i: export['rgb/' + i] for i in sorted(all_ids)}, 'INPUT_HASH_PLAN_CHANGED')
    require(plan['arms'] == list(ARMS), 'ARMS_CHANGED')
    for rel, digest in plan['pinned_files'].items():
        require(sha(ROOT / rel) == digest, 'PIN_MISMATCH: ' + rel)
    require(sha(Path(__file__)) == plan['script_sha256'], 'STUDY_SOURCE_CHANGED_AFTER_FREEZE')


def verify_commit():
    for path in (PROTOCOL, Path(__file__)):
        frozen = subprocess.check_output(['git', 'show', 'HEAD:' + str(path.relative_to(ROOT))], cwd=ROOT)
        require(frozen == path.read_bytes(), 'STUDY_AND_PROTOCOL_MUST_BE_COMMITTED_BEFORE_REAL_RESULTS')
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()


def safe_output_paths(output, details, assets):
    for given in (output, details):
        require(not Path(given).exists() and not Path(given).is_symlink(), 'OUTPUT_ALREADY_EXISTS: ' + str(given))
    paths = [Path(p).resolve() for p in (output, details)]
    for path in paths:
        require(not path.exists() and not path.is_symlink(), 'OUTPUT_ALREADY_EXISTS: ' + str(path))
        require(not path.is_relative_to(assets.resolve()), 'OUTPUT_INSIDE_INPUT_ASSETS')
        if path.is_relative_to(ENTRY):
            require(path.is_relative_to(ENTRY / 'member_b/server_v2'), 'FROZEN_EVIDENCE_OUTPUT_PROTECTED')
    require(paths[0] != paths[1] and not paths[0].is_relative_to(paths[1]) and
            not paths[1].is_relative_to(paths[0]), 'OUTPUT_PATHS_OVERLAP')
    return paths


def load_image(assets, image):
    with Image.open(assets / 'rgb' / image) as source:
        require(source.width > 1 and source.height > 1 and source.width * source.height <= 16_000_000,
                'SOURCE_DIMENSIONS_OUTSIDE_FROZEN_MEMORY_LIMIT: ' + image)
        return np.asarray(source.convert('RGB'))


def old_parity(rows):
    """Compare all 450 original translation rows, not just aggregate metrics."""
    old = list(csv.DictReader((ENTRY / 'evidence/crop6_boundary_foreground_v1/chewinggum_localization.csv').open()))
    lookup = {(r['subset'], r['image'], r['dx'], r['dy']): r for r in rows
              if r['arm'] == ARMS[0] and r['brightness'] == 1}
    maximum = 0.
    checks = 0
    for original in old:
        row = lookup[original['subset'], original['image'], int(original['dx']), int(original['dy'])]
        for old_key, new_key in (('error', 'e_total'), ('area', 'area'), ('contrast', 'contrast'),
                                 ('center_x', 'center_x'), ('center_y', 'center_y')):
            require(row[new_key] is not None, 'OLD_GEOMETRY_BECAME_INVALID')
            delta = abs(float(original[old_key]) - row[new_key])
            maximum = max(maximum, delta)
            require(delta <= 1e-10, 'OLD_GEOMETRY_PARITY_FAILED')
            checks += 1
        require(row['reject'] == (original['reject'] == 'True'), 'OLD_REJECTION_PARITY_FAILED')
        checks += 1
    return dict(rows=len(old), checks=checks, maximum_absolute_error=maximum, tolerance=1e-10, status='PASS')


def old_summary_parity(table):
    previous = list(csv.DictReader((ENTRY / 'member_b/b2_results/geometry_by_seed_cell.csv').open()))
    current = {(r['subset'], r['arm'], str(r['seed']), r['cell']): r for r in table}
    mapping = {'error_p95': 'e_total_p95_full', 'error_max': 'e_total_max_full',
               'reject_count': 'reject_count', 'reject_rate': 'reject_rate',
               'support_proxy_recall_min': 'support_proxy_recall_min_full',
               'bbox_proxy_coverage_min': 'bbox_proxy_coverage_min_full',
               'padded_bbox_proxy_coverage_min': 'padded_bbox_proxy_coverage_min_full'}
    maximum = 0.
    for prior in previous:
        row = current[prior['subset'], prior['arm'], prior['seed'], prior['cell']]
        for old_key, new_key in mapping.items():
            require(row[new_key] is not None, 'OLD_SUMMARY_BECAME_UNDEFINED')
            delta = abs(float(prior[old_key]) - row[new_key])
            maximum = max(maximum, delta)
            require(delta <= 1e-10, 'OLD_ALL_27_CELLS_PARITY_FAILED')
        require(row['PASS'] == (prior['PASS'] == 'True'), 'OLD_CELL_GATE_PARITY_FAILED')
    return dict(rows=len(previous), numeric_checks=len(previous)*len(mapping),
                maximum_absolute_error=maximum, tolerance=1e-10, status='PASS')


def failure_key(row):
    return (-(row['e_total'] if row['e_total'] is not None else float('inf')),
            row['padded_bbox_proxy_coverage'] if row['padded_bbox_proxy_coverage'] is not None else -1,
            row['image'], row['cell'])


def thumbnail(a, z):
    rgb = np.array(Image.fromarray(a).resize((448, 448), Image.Resampling.BILINEAR))
    boundary = z['mask'] & ~binary_erosion(z['mask'])
    rgb[boundary] = [0, 255, 0]
    picture = Image.fromarray(rgb)
    if z['valid']:
        x, y = map(float, z['center'])
        pen = ImageDraw.Draw(picture)
        pen.line((x-4, y, x+4, y), fill='red')
        pen.line((x, y-4, x, y+4), fill='red')
    return picture


def run(args):
    plan = read(PROTOCOL)
    validate_protocol(plan)
    commit = verify_commit()
    output, details = safe_output_paths(args.output, args.details_out, args.assets_root)
    output.mkdir(parents=True)
    details.mkdir(parents=True)
    start = time.monotonic()
    receipt = dict(evidence_id='CBB-SERVER-B2-001', evidence_type='OUR_EXPERIMENT',
                   verification_status='UNVERIFIED', status='RUNNING', started_at=datetime.now(timezone.utc).isoformat(),
                   source_commit=commit, source_sha256=sha(Path(__file__)), protocol_sha256=sha(PROTOCOL),
                   pinned_files=plan['pinned_files'], input_sha256={}, python=platform.python_version(),
                   numpy=np.__version__, scipy=scipy.__version__, pillow=PIL.__version__,
                   GPU=False, model_forward_calls=0, detection_metrics='NOT_RUN', resource_limits=plan['resource_limits'],
                   normal_budget=dict(fit=25, exposed_internal_validation=25, unique_reference=12, unique_total=62,
                                      threshold=0, test=0), independent_confirmation=False)
    save(output / 'receipt.json', receipt)
    def alarm_handler(signum, frame):
        raise TimeoutError('WALL_BUDGET_EXCEEDED')
    old_alarm = signal.signal(signal.SIGALRM, alarm_handler)
    signal.alarm(plan['resource_limits']['wall_seconds'])
    rows = []
    try:
        for rel, digest in plan['input_sha256'].items():
            require(sha(args.assets_root / rel) == digest, 'INPUT_HASH_MISMATCH: ' + rel)
            receipt['input_sha256'][rel] = digest
        fit_old = []
        for image in plan['fit_ids']:
            z = locate(load_image(args.assets_root, image))
            fit_old.append({k: v for k, v in z.items() if k != 'mask'})
            check_budget(start, plan)
        receipt['fit_invalid_otsu'] = [image for image, z in zip(plan['fit_ids'], fit_old) if not z['valid']]
        params_old = parameters(fit_old)
        occupancy = float(np.median([z['bright_occupancy'] for z in fit_old]))
        fit_new = []
        for image in plan['fit_ids']:
            z = locate(load_image(args.assets_root, image), occupancy)
            fit_new.append({k: v for k, v in z.items() if k != 'mask'})
            check_budget(start, plan)
        receipt['fit_invalid_quantile'] = [image for image, z in zip(plan['fit_ids'], fit_new) if not z['valid']]
        params_new = parameters(fit_new)
        reference_centers = {arm: {} for arm in ARMS}
        for seed, images in plan['references'].items():
            centers = {name: [] for name in ('otsu', 'quantile')}
            for image in images:
                a = load_image(args.assets_root, image)
                for locator, fraction in (('otsu', None), ('quantile', occupancy)):
                    z = locate(a, fraction)
                    require(z['valid'], 'INVALID_REFERENCE_' + locator + ':' + image)
                    centers[locator].append(z['center'])
                check_budget(start, plan)
            for arm in ARMS:
                reference_centers[arm][seed] = np.median(centers['quantile' if arm == ARMS[2] else 'otsu'], axis=0).tolist()
        save(output / 'parameters.json', dict(frozen_occupancy=occupancy, original=params_old,
                                             candidate=params_new, reference_centers=reference_centers))
        failures = []
        for subset, ids in (('fit', plan['fit_ids']), ('validation', plan['validation_ids'])):
            for image in ids:
                a = load_image(args.assets_root, image)
                clean = {'otsu': locate(a), 'quantile': locate(a, occupancy)}
                for factor in plan['normal_stress_grid']['brightness']:
                    bright = photometric(a, factor)
                    light = {'otsu': locate(bright), 'quantile': locate(bright, occupancy)}
                    for dx in plan['normal_stress_grid']['dx']:
                        for dy in plan['normal_stress_grid']['dy']:
                            transformed, delta = move(bright, dx, dy)
                            located = {'otsu': locate(transformed), 'quantile': locate(transformed, occupancy)}
                            cell = f'b{factor:g}_dx{dx}_dy{dy}'
                            for arm in ARMS:
                                locator = 'quantile' if arm == ARMS[2] else 'otsu'
                                z = located[locator]
                                reasons = rejection(z, params_new if locator == 'quantile' else params_old, arm)
                                err = errors(clean[locator], light[locator], z, delta)
                                if any(v is None for v in err.values()) and not reasons:
                                    reasons.append('invalid_clean_or_light_anchor')
                                # Common original clean Otsu support prevents a candidate choosing its own easier coverage target.
                                cover = coverage(z, clean['otsu']['mask'], delta)
                                own_cover = coverage(z, clean[locator]['mask'], delta)
                                row = dict(subset=subset, image=image, cell=cell, condition=MAIN_CELLS.get((factor, dx, dy), 'stress_only'),
                                           brightness=factor, dx=dx, dy=dy, effective_dx=float(delta[0]), effective_dy=float(delta[1]),
                                           arm=arm, **err, **cover, own_clean_support_iou=own_cover['support_proxy_iou'],
                                           reject=bool(reasons), reject_reason=';'.join(reasons),
                                           fallback='whole_only' if reasons else 'none', fallback_center_error='NOT_DEFINED',
                                           center_x=float(z['center'][0]) if z['valid'] else None,
                                           center_y=float(z['center'][1]) if z['valid'] else None,
                                           **{k: v for k, v in z.items() if k not in ('mask', 'center', 'box')})
                                rows.append(row)
                                if subset == 'validation' and arm == ARMS[2]:
                                    if len(failures) < 6 or failure_key(row) < failure_key(failures[-1][0]):
                                        failures.append((row, thumbnail(a, clean[locator]), thumbnail(transformed, z)))
                                        failures.sort(key=lambda item: failure_key(item[0]))
                                        failures = failures[:6]
                            check_budget(start, plan)
                print(json.dumps(dict(stage='normal_geometry', subset=subset, completed_image=image)), flush=True)
        require(len(rows) == 4050, 'GEOMETRY_MATRIX_INCOMPLETE')
        write_csv(details / 'normal_geometry.csv', rows)
        rejected = [r for r in rows if r['reject']]
        if rejected:
            write_csv(details / 'rejections.csv', rejected)
        parity = old_parity(rows)
        table = []
        cells = sorted({r['cell'] for r in rows})
        for subset in ('fit', 'validation'):
            for arm in ARMS:
                for seed in plan['seeds']:
                    for cell in cells:
                        rr = [r for r in rows if (r['subset'], r['arm'], r['cell']) == (subset, arm, cell)]
                        table.append(dict(subset=subset, arm=arm, seed=seed, cell=cell,
                                          condition=rr[0]['condition'], **summary(rr)))
        summary_parity = old_summary_parity(table)
        write_csv(output / 'geometry_by_seed_cell.csv', table)
        save(output / 'failure_cases.json', [item[0] for item in failures])
        montage = Image.new('RGB', (896, 476 * len(failures)), 'white')
        pen = ImageDraw.Draw(montage)
        for j, (row, before, after) in enumerate(failures):
            montage.paste(before, (0, j * 476 + 28))
            montage.paste(after, (448, j * 476 + 28))
            pen.text((4, j * 476 + 4), f"{Path(row['image']).name} clean / {row['cell']} error={row['e_total']} reject={row['reject']}", fill='black')
        montage.save(output / 'normal_failure_cases.png')
        gates = {arm: dict(PASS=all(r['PASS'] for r in table if r['subset'] == 'validation' and r['arm'] == arm),
                           failed_cells=[r['cell'] for r in table if r['subset'] == 'validation' and r['arm'] == arm and
                                         r['seed'] == 17 and not r['PASS']]) for arm in ARMS}
        receipt.update(status='COMPLETE_NORMAL_GEOMETRY_ONLY', verification_status='VERIFIED',
                       decision='NORMAL_DEVELOPMENT_GEOMETRY_PASS' if gates[ARMS[2]]['PASS'] else 'NO_GO',
                       old_geometry_parity=parity, old_27_cell_summary_parity=summary_parity, rule_gates=gates,
                       frozen_occupancy=occupancy, unique_transformed_observations=1350, arm_rows=4050,
                       summary_rows=len(table), seed_rows_are_repeated_geometry_not_independent=True,
                       limitations=plan['limitations'])
    except Exception as error:
        if rows and not (details / 'normal_geometry.csv').exists():
            write_csv(details / 'partial_normal_geometry.csv', rows)
        receipt.update(status='STOPPED_ON_ERROR', verification_status='BLOCKED', error=repr(error),
                       decision='NO_GO', completed_arm_rows=len(rows))
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_alarm)
        receipt.update(elapsed_seconds=time.monotonic()-start, peak_rss_bytes=peak_rss_bytes(),
                       completed_at=datetime.now(timezone.utc).isoformat(),
                       outputs={p.name: sha(p) for p in output.iterdir() if p.is_file() and p.name != 'receipt.json'},
                       raw_outputs={str(p.resolve()): sha(p) for p in details.iterdir() if p.is_file()})
        save(output / 'receipt.json', receipt)
    print(json.dumps(dict(status=receipt['status'], decision=receipt['decision'], elapsed_seconds=receipt['elapsed_seconds'])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets-root', type=Path, required=True, help='Verified asset directory containing rgb/<VisA relative ID>')
    parser.add_argument('--output', type=Path, required=True, help='New small-result directory')
    parser.add_argument('--details-out', type=Path, required=True, help='New ignored detail directory')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
