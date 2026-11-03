#!/usr/bin/env python3
"""Independent reciprocal-pixel reconstruction, encoder audit and causal readout.

No producer/preflight helper imports. All geometric sites are reconstructed
without matching scores. The unchanged frozen backbone loader is a shared
backend; original RGB edits and input tensors are independently rebuilt.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
import traceback

import numpy as np
from PIL import Image

METRICS = ('fixed_r0_margin', 'target_similarity', 'dynamic_nontarget_margin')


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def array_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def write_csv(path, rows):
    need(bool(rows), 'No rows for '+str(path))
    with Path(path).open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted({key for row in rows for key in row}))
        writer.writeheader(); writer.writerows(rows)


def bound_npz(bundle, record):
    base = Path(bundle).resolve().parent
    path = (base/record['npz']).resolve()
    need(base in path.parents and sha(path) == record['npz_sha256'], 'NPZ path/hash '+str(path))
    return path


class Compare:
    def __init__(self):
        self.elements, self.errors = Counter(), Counter()

    def eq(self, actual, expected, where):
        group = where.split('/')[0]
        if isinstance(expected, dict):
            need(isinstance(actual, dict) and set(actual) == set(expected), where+': keys')
            for key, value in expected.items():
                self.eq(actual[key], value, where+'/'+str(key))
            return
        if isinstance(expected, list):
            need(isinstance(actual, list) and len(actual) == len(expected), where+': list')
            for i, value in enumerate(expected):
                self.eq(actual[i], value, where+'/'+str(i))
            return
        if isinstance(expected, (bool, np.bool_)):
            need(type(actual) is bool and actual == bool(expected), where+': boolean')
        elif isinstance(expected, (int, np.integer)):
            need(type(actual) is int and actual == int(expected), where+': integer')
        elif isinstance(expected, (float, np.floating)):
            difference = abs(float(actual)-float(expected))
            need(math.isfinite(float(actual)) and difference <= 1e-12, where+f': error {difference}')
            self.errors[group] = max(self.errors[group], difference)
        else:
            need(actual == expected, where+': value')
        self.elements[group] += 1

    def array(self, actual, expected, where, tolerance=0.):
        group = where.split('/')[0]
        need(actual.shape == expected.shape and actual.dtype == expected.dtype, where+': shape/dtype')
        if np.issubdtype(expected.dtype, np.floating):
            need(np.isfinite(actual).all() and np.isfinite(expected).all(), where+': finite')
            difference = float(np.max(np.abs(actual.astype(float)-expected.astype(float)), initial=0))
            need(difference <= tolerance, where+f': error {difference}')
            self.errors[group] = max(self.errors[group], difference)
        else:
            need(np.array_equal(actual, expected), where+': values')
        self.elements[group] += actual.size


def geometry(native, token, side=448, grid=32):
    """Build shape translations using coordinate sets, independent of producer."""
    need(native.dtype == np.bool_ and native.ndim == 2, 'Native GT schema')
    projected = np.array(Image.fromarray(native.astype(np.float32)).resize((side, side), resample=Image.Resampling.BILINEAR))
    need(np.isfinite(projected).all() and projected.min() >= 0 and projected.max() <= 1, 'Projected GT range')
    support = projected > 0
    width = side//grid
    need(width*grid == side and type(token) is int and 0 <= token < grid*grid, 'Token geometry')
    row, col = divmod(token, grid); y0, x0 = row*width, col*width
    patch = support[y0:y0+width, x0:x0+width]
    codes = np.flatnonzero(patch)
    d = [(y0+int(code)//width, x0+int(code)%width) for code in codes]
    candidates, sites, chosen = [], [], set()
    if d:
        ymin, ymax = min(y for y, x in d), max(y for y, x in d)
        xmin, xmax = min(x for y, x in d), max(x for y, x in d)
        # Bounds derived from the shape extent instead of trying every shift.
        for dy in range(y0-ymin, y0+width-ymax):
            for dx in range(x0-xmin, x0+width-xmax):
                shifted = [(y+dy, x+dx) for y, x in d]
                if all(not support[y, x] for y, x in shifted):
                    candidates.append(dict(dy=dy, dx=dx, squared_distance=dy*dy+dx*dx))
        candidates = sorted(candidates, key=lambda r: (r['squared_distance'], r['dy'], r['dx']))
        for rank, item in enumerate(candidates):
            shifted = [(y+item['dy'], x+item['dx']) for y, x in d]
            if chosen.isdisjoint(shifted):
                sites.append(dict(**item, candidate_rank=rank, coordinates_yx=[list(p) for p in shifted]))
                chosen.update(shifted)
                if len(sites) == 2:
                    break
    result = dict(token=token, row=row, col=col, patch_yx_yx=[y0, x0, y0+width, x0+width],
                  D_size=len(d), D_coordinates_yx=[list(p) for p in d], eligible_nonGT_pixels=width*width-len(d),
                  candidate_count=len(candidates), candidates=candidates, selected_site_count=len(sites), selected_sites=sites,
                  availability=('NO_SITE', 'ONE_SITE', 'TWO_SITES')[len(sites)])
    return projected, support, result


def rebuild_edits(rgb, d, n, box):
    """Coordinate-wise simultaneous assignment from immutable original bytes."""
    need(rgb.shape == (448, 448, 3) and rgb.dtype == np.uint8, 'Original RGB shape/dtype')
    d, n = [tuple(c) for c in d], [tuple(c) for c in n]
    need(len(d) == len(n) > 0 and len(set(d)) == len(d) and len(set(n)) == len(n), 'Coordinate identity')
    need(set(d).isdisjoint(n), 'D and N overlap')
    y0, x0, y1, x1 = box
    need(all(y0 <= y < y1 and x0 <= x < x1 for y, x in d+n), 'Edit outside patch')
    dy, dx = n[0][0]-d[0][0], n[0][1]-d[0][1]
    need(all((ny-y, nx-x) == (dy, dx) for (y, x), (ny, nx) in zip(d, n)), 'Not a shape translation')
    edited = {arm: rgb.copy() for arm in ('NN', 'DD', 'ND')}
    for source_d, source_n in zip(d, n):
        edited['NN'][source_d] = rgb[source_n]
        edited['DD'][source_n] = rgb[source_d]
        edited['ND'][source_d] = rgb[source_n]
        edited['ND'][source_n] = rgb[source_d]
    allowed = np.zeros(rgb.shape[:2], bool)
    for coordinate in d+n:
        allowed[coordinate] = True
    evidence = {}
    for arm, view in edited.items():
        need(np.array_equal(view[~allowed], rgb[~allowed]), 'Bytes changed outside D union N')
        residual = view.astype(np.int64)-rgb.astype(np.int64)
        energy = int(np.einsum('ijk,ijk->', residual, residual, dtype=np.int64))
        evidence[arm] = dict(delta_squared_sum_uint8=energy, total_input_delta_L2=math.sqrt(energy)/255.,
                             changed_pixels=int(np.count_nonzero(np.max(np.abs(residual), axis=2))), outside_patch_exact=True)
    need(evidence['NN'] == evidence['DD'], 'Single-edit energies/pixel counts differ')
    need(evidence['ND']['delta_squared_sum_uint8'] == 2*evidence['NN']['delta_squared_sum_uint8'], 'Swap energy')
    need(evidence['ND']['changed_pixels'] == 2*evidence['NN']['changed_pixels'], 'Swap changed-pixel count')
    return edited, evidence


def site_contrasts(values, deadband):
    dn, nn, dd, nd = [float(values[arm]) for arm in ('DN', 'NN', 'DD', 'ND')]
    a, b, c, d = dn-nn, dd-nd, dd-dn, nd-nn
    conditional = (a, b, c, d)
    if all(x > deadband for x in conditional):
        classification = 'D_SOURCE_PREFERENCE'
    elif all(x < -deadband for x in conditional):
        classification = 'N_SOURCE_PREFERENCE'
    elif any(x > deadband for x in conditional) and any(x < -deadband for x in conditional):
        classification = 'MIXED'
    else:
        classification = 'INCONCLUSIVE'
    return dict(A=a, B=b, C=c, D=d,
                marginal_at_D_site=math.fsum((a, b))/2, marginal_at_N_site=math.fsum((c, d))/2,
                interaction=math.fsum((dd, -dn, -nd, nn)), all_D_vs_all_N=dd-nn,
                direction_deadband=deadband, classification=classification)


def stable_image_classification(site_labels):
    if len(site_labels) != 2:
        return 'INCONCLUSIVE'
    if site_labels[0] == site_labels[1] and site_labels[0] in ('D_SOURCE_PREFERENCE', 'N_SOURCE_PREFERENCE'):
        return site_labels[0]
    if 'MIXED' in site_labels or set(site_labels) == {'D_SOURCE_PREFERENCE', 'N_SOURCE_PREFERENCE'}:
        return 'MIXED'
    return 'INCONCLUSIVE'


def all_matching(features, banks, query_token, target, competitor, budget):
    """Replay original GEMM shape; stable per-reference then global minima."""
    import torch
    import torch.nn.functional as F
    device = banks[0].device
    q = F.normalize(torch.as_tensor(features, device=device), dim=1)
    per_distance, per_index, cosine_rows = [], [], []
    for bank in banks:
        segments = []
        for first in range(0, len(features), 512):
            segments.append(torch.mm(q[first:first+512], bank.transpose(0, 1)))
            budget()
        sim = torch.cat(segments)
        values, indices = sim.max(1)
        per_distance.append((1-values).clamp_min(0).cpu().numpy())
        per_index.append(indices.cpu().numpy())
        cosine_rows.append(sim[query_token].cpu().numpy())
        del sim, segments
    distances, indices, cosines = np.stack(per_distance), np.stack(per_index), np.stack(cosine_rows)
    r = int(np.argsort(distances[:, query_token], kind='stable')[0])
    nearest_t = int(indices[r, query_token])
    without = cosines.copy(); without[target] = -np.inf
    # Raw-similarity maxima inside each reference precede legacy clamping.
    per_t = np.argmax(without, axis=1)
    per_s = without[np.arange(len(banks)), per_t]
    per_d = np.maximum(np.float32(1)-per_s, np.float32(0))
    drop_r = int(np.argsort(per_d, kind='stable')[0]); drop_t = int(per_t[drop_r])
    raw_index = int(np.argmax(without.ravel()))
    raw_r, raw_t = divmod(raw_index, len(banks[0]))
    target_sim, fixed_sim, dynamic_sim = float(cosines[target]), float(cosines[competitor]), float(without[raw_r, raw_t])
    values = dict(target_similarity=target_sim, fixed_r0_similarity=fixed_sim,
                  max_nontarget_similarity=dynamic_sim, fixed_r0_margin=target_sim-fixed_sim,
                  dynamic_nontarget_margin=target_sim-dynamic_sim,
                  nearest_reference_index=r, nearest_token_index=nearest_t, nearest_distance=float(distances[r, query_token]),
                  drop_reference_index=drop_r, drop_token_index=drop_t, drop_distance=float(per_d[drop_r]),
                  max_nontarget_reference_index=raw_r, max_nontarget_token_index=raw_t)
    return distances, indices, values


def visual_flags(protocol, image, site=None):
    flags = []
    for item in protocol['visual_flags_before_execution']:
        applies = item.get('image') == image or image in item.get('images', [])
        if applies and (site is None or 'site' not in item or item['site'] == site):
            flags.append(item['flag'])
    return flags


def normalized_tensor(rgb):
    """Independent explicit CPU float32 channel-first input construction."""
    import torch
    tensor = torch.from_numpy(np.moveaxis(rgb, -1, 0).copy()).to(torch.float32)/255.
    mean = torch.tensor([.485, .456, .406], dtype=torch.float32)[:, None, None]
    std = torch.tensor([.229, .224, .225], dtype=torch.float32)[:, None, None]
    return (tensor-mean)/std


def audit(args):
    started = time.monotonic()
    p, b, parent, token_bundle, fm, preflight, geo = [read(path) for path in
        (args.protocol, args.producer_bundle, args.bundle, args.token_bundle, args.feature_manifest, args.preflight, args.geometry)]
    compare = Compare()
    need(p['status'] == 'FROZEN_BEFORE_EXECUTION' and b['status'] == parent['status'] == token_bundle['status'] == 'PASS', 'Unsealed/incomplete input')
    need(sha(__file__) == p['auditor_source_sha256'], 'Auditor source not frozen')
    producer_path = args.source_root/'scripts/research/probe_patch_content.py'
    need(sha(producer_path) == p['producer_source_sha256'] == b['producer_source_sha256'], 'Producer source binding')
    file_bindings = {'protocol': (args.protocol, sha(args.protocol)),
                     'parent_bundle': (args.bundle, p['parent_bundle_sha256']),
                     'token_bundle': (args.token_bundle, p['token_bundle_sha256']),
                     'feature_manifest': (args.feature_manifest, p['feature_manifest_sha256']),
                     'preflight': (args.preflight, p['preflight_sha256']), 'geometry': (args.geometry, p['geometry_sha256'])}
    for name, (path, expected) in file_bindings.items():
        compare.eq(sha(path), expected, 'binding/'+name)
        compare.eq(b[name+'_sha256'], expected, 'binding/bundle_'+name)
    need(preflight['status'] == 'CPU_PREFLIGHT_COMPLETE' and preflight['model_forwards'] == 0, 'Preflight role differs')
    compare.eq(preflight['geometry_sha256'], sha(args.geometry), 'binding/preflight_geometry')
    source_paths = {'observations': args.source_root/'research/outputs/reference_full_cohort_v1/descriptive_token_observation.json',
                    'course_manifest': args.source_root/'research/outputs/course_p1p2/manifest.json',
                    'source_snapshots': args.source_root/'research/course/source_snapshots.json',
                    'weights': args.project_root/'weights/dinov2_vits14_pretrain.pth',
                    'materialization': args.project_root/'data/visa_course/materialization.json'}
    for name, path in source_paths.items():
        compare.eq(sha(path), p[name+'_sha256'], 'binding/'+name)
    source_checks = {}
    for relative, expected in p['original_source_sha256'].items():
        path = args.project_root/relative
        compare.eq(sha(path), expected, 'source/'+relative); source_checks[str(path)] = expected
    for repository, entry in read(source_paths['source_snapshots']).items():
        if repository in ('AnomalyDINO', 'dinov2'):
            for relative, expected in entry['files'].items():
                if relative.endswith('.py'):
                    path = args.project_root/'third_party'/repository/relative
                    compare.eq(sha(path), expected, 'source/'+repository+'/'+relative); source_checks[str(path)] = expected
    material = {r['path']: r for r in read(source_paths['materialization'])['files']}
    observations = read(source_paths['observations'])['cases']
    compare.eq([r['key'] for r in observations], p['case_keys'], 'identity/observations')
    need(len(p['case_keys']) == len(set(p['case_keys'])) == 9, 'Source denominator is not nine')
    parent_index = {r['key']: r for r in parent['cases']}
    token_index = {r['key']: r for r in token_bundle['cases']}
    geometry_index = {r['key']: r for r in geo['cases']}
    producer_index = {r['key']: r for r in b['cases']}
    need(len(parent_index) == len(parent['cases']) and len(token_index) == len(token_bundle['cases']), 'Duplicate source cases')
    need(set(producer_index) == set(geometry_index) == set(p['case_keys']) and len(b['cases']) == len(geo['cases']) == 9, 'Case scope')
    cases = [parent_index[key] for key in p['case_keys']]
    samples = {r['image']: r for r in read(source_paths['course_manifest'])['samples']}
    refs, angles = cases[0]['references'], p['angles']
    need(len(refs) == len(set(refs)) == 8 and angles == list(range(0, 360, 45)), 'Reference bank identity')
    need(all(c['references'] == refs and c['angles'] == angles and c['class_name'] == 'capsules' and c['seed'] == 17 and c['label'] == 1 for c in cases), 'Source cohort identity')
    required = {(r, angle) for r in refs for angle in angles} | {(c['image'], 0) for c in cases}
    features = {(r['image'], r['angle']): r for r in fm['features']}
    need(len(features) == len(fm['features']) == 224 and required <= set(features) and len(required) == 73, 'Feature view counts')
    input_path = args.producer_bundle.parent/'input_hashes.json'
    compare.eq(sha(input_path), b['input_hashes_sha256'], 'binding/input_hashes')
    inputs = read(input_path)
    feature_records = {(r['image'], r['angle']): r for r in inputs['features']}
    need(len(feature_records) == len(inputs['features']) and set(feature_records) == set(features), 'Feature receipt scope')
    for identity, entry in features.items():
        compare.eq(sha(entry['path']), entry['sha256'], 'feature_hash/'+str(identity))
        compare.eq(feature_records[identity], dict(image=identity[0], angle=identity[1], path=entry['path'], sha256=entry['sha256'], loaded=identity in required), 'feature_record/'+str(identity))
    need(len({r['path'] for r in inputs['files']}) == len(inputs['files']), 'Duplicate input file records')
    receipt_files = {r['path']: r['sha256'] for r in inputs['files']}
    for record in inputs['files']:
        need(isinstance(record['role'], str) and bool(record['role']), 'Missing file role')
        compare.eq(sha(record['path']), record['sha256'], 'file_receipt/'+record['role'])
    for path, expected in [*(v for v in file_bindings.values()),
                           *((path, p[name+'_sha256']) for name, path in source_paths.items()),
                           *((Path(path), expected) for path, expected in source_checks.items())]:
        compare.eq(receipt_files[str(path)], expected, 'file_membership/'+str(path))
    data_root = args.project_root/'data/visa_course/raw'
    reconstructed, case_records, geometry_checks = {}, [], []
    for observation, case in zip(observations, cases):
        key, image = case['key'], case['image']
        record = geometry_index[key]
        ip, mp = data_root/image, data_root/samples[image]['mask']
        for relative, path in ((image, ip), (samples[image]['mask'], mp)):
            need(path.stat().st_size == material[relative]['bytes'] and sha(path) == material[relative]['sha256'], 'Materialized file '+relative)
        parent_path = bound_npz(args.bundle, case); token_path = bound_npz(args.token_bundle, token_index[key])
        expected_record = dict(key=key, parent_npz_path=str(parent_path), parent_npz_sha256=case['npz_sha256'],
                               token_npz_path=str(token_path), token_npz_sha256=token_index[key]['npz_sha256'],
                               image_path=str(ip), image_sha256=sha(ip), mask_path=str(mp), mask_sha256=sha(mp))
        case_records.append(expected_record)
        image_object = Image.open(ip).convert('RGB')
        original = np.array(image_object.resize((448, 448), resample=Image.Resampling.BILINEAR))
        native = np.array(Image.open(mp).convert('L')) > 0
        q = int(observation['fixed_gt_token'])
        projected, support, rebuilt = geometry(native, q)
        compare.eq(record['geometry'], rebuilt, 'geometry/'+key)
        compare.eq(record['image'], image, 'geometry/image')
        compare.eq(record['image_sha256'], sha(ip), 'geometry/image_hash')
        compare.eq(record['mask_sha256'], sha(mp), 'geometry/mask_hash')
        with np.load(parent_path, allow_pickle=False) as archive:
            old = {name: archive[name] for name in ('rgb448', 'gt_native', 'gt448', 'gt_frac32', 'distances_by_ref', 'indices_by_ref')}
        compare.array(old['rgb448'], original, 'geometry/rgb448')
        compare.array(old['gt_native'], native, 'geometry/native')
        nearest = np.array(Image.fromarray(native).resize((448, 448), Image.Resampling.NEAREST)) > 0
        compare.array(old['gt448'], nearest, 'geometry/nearest_mask')
        y, x, y1, x1 = rebuilt['patch_yx_yx']
        numeric = dict(native_size_wh=list(image_object.size), original_nearest_GT_patch_pixels=int(nearest[y:y1, x:x1].sum()),
                       original_nearest_GT_patch_fraction=float(nearest[y:y1, x:x1].mean()),
                       original_native_area_fraction=float(old['gt_frac32'][q//32, q%32]),
                       projected_GT_support_global_pixels=int(support.sum()),
                       projected_GT_patch_weight_sum=math.fsum(float(v) for v in projected[y:y1, x:x1].ravel()),
                       input_rgb_and_native_GT_and_nearest_GT_exact=True)
        for name, value in numeric.items():
            compare.eq(record[name], value, 'geometry/'+key+'/'+name)
        with np.load(token_path, allow_pickle=False) as archive:
            k8 = token_bundle['arm_names'].index('K8'); drop = token_bundle['arm_names'].index('DROP_458')
            r0 = (int(archive['arm_winner_reference_indices'][drop, q]), int(archive['arm_winner_token_indices'][drop, q]))
            target_old = (int(archive['arm_winner_reference_indices'][k8, q]), int(archive['arm_winner_token_indices'][k8, q]))
            target_column = token_bundle['token_ids'].index(p['target_token_index'])
            stage_a_distances = (float(archive['token_distances'][target_column, q]), float(archive['arm_distances'][drop, q]))
            compare.eq(float(archive['arm_distances'][k8, q]), stage_a_distances[0], 'stage_a/target_distance')
        target = (p['target_reference_index'], p['target_token_index'])
        need(target == (5, 458) and target_old == target and r0 != target, 'Original target/drop identity')
        compare.eq(producer_index[key], dict(key=key, image=image, query_token=q, r0_reference_index=r0[0], r0_token_index=r0[1], selected_site_count=rebuilt['selected_site_count']), 'case/'+key)
        views = [(0, 'DN', original)]; expected_energy = []
        for number, site in enumerate(rebuilt['selected_sites'], 1):
            edits, energy = rebuild_edits(original, rebuilt['D_coordinates_yx'], site['coordinates_yx'], rebuilt['patch_yx_yx'])
            expected_energy.append(dict(site_number=number, energy=energy, reciprocal_single_energy_exact=True, source_is_original_for_all_edits=True))
            views.extend((number, arm, edits[arm]) for arm in ('NN', 'DD', 'ND'))
        compare.eq(record['edit_evidence'], expected_energy, 'edit/'+key)
        geometry_checks.append(dict(key=key, image=image, selected_site_count=rebuilt['selected_site_count'], geometry=rebuilt, edit_evidence=expected_energy))
        reconstructed[key] = dict(case=case, query=q, competitor=r0, views=views, old=old,
                                  stage_a_distances=stage_a_distances, geometry=rebuilt, energy=expected_energy)
    receipt_cases = {r['key']: r for r in inputs['cases']}
    need(len(receipt_cases) == len(inputs['cases']) == 9, 'Case input receipt denominator')
    for record in case_records:
        compare.eq(receipt_cases[record['key']], record, 'case_inputs/'+record['key'])
    site_count = sum(r['geometry']['selected_site_count'] for r in reconstructed.values())
    counts = dict(source_images=9, available_images=sum(r['geometry']['selected_site_count'] > 0 for r in reconstructed.values()), sites=site_count,
                  two_site_images=sum(r['geometry']['selected_site_count'] == 2 for r in reconstructed.values()),
                  one_site_images=sum(r['geometry']['selected_site_count'] == 1 for r in reconstructed.values()),
                  no_site_images=sum(r['geometry']['selected_site_count'] == 0 for r in reconstructed.values()), expected_views=9+3*site_count)
    compare.eq(p['counts'], counts, 'counts')
    compare.eq(b['forward_images'], counts['expected_views'], 'counts/producer_forwards')
    compare.eq(b['feature_files_hashed'], 224, 'counts/hashed'); compare.eq(b['feature_files_loaded'], 73, 'counts/loaded')
    compare.eq(b['training_updates'], 0, 'counts/training')
    need(b['elapsed_seconds'] <= p['budget']['max_wall_seconds_per_stage'] and b['gpu_peak_allocated_bytes'] <= p['budget']['max_gpu_bytes'], 'Producer resource cap')
    need(p['numerical']['feature_atol'] == p['numerical']['scalar_atol'] == p['numerical']['direction_deadband'] == 2e-5,
         'Unreviewed numerical scale')
    need(p['numerical']['independent_scalar_atol'] == 1e-12 and p['numerical']['matmul_query_chunk'] == 512 and p['numerical']['tf32'] is False, 'Matching numerical contract')
    need(p['metrics']['primary'] == METRICS[0] and p['metrics']['secondary'] == list(METRICS[1:]), 'Readout priority')
    os.environ['XFORMERS_DISABLED'] = '1'
    import torch
    import torch.nn.functional as F
    device = torch.device(args.device)
    need(str(device) == 'cuda:0' and torch.cuda.is_available(), 'Declared CUDA backend required')
    torch.set_num_threads(1); torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False; torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(min(1., p['budget']['max_gpu_bytes']/torch.cuda.get_device_properties(device).total_memory), device)
    torch.cuda.reset_peak_memory_stats(device)
    sys.path[:0] = [str(args.project_root/'scripts/p1'), str(args.project_root/'third_party/dinov2'), str(args.project_root/'third_party/AnomalyDINO')]
    from run_diagnostic import load_frozen_model
    wrapper = load_frozen_model(str(device), {'smaller_edge': 448})
    forward_count = 0; loaded = set()

    def budget():
        need(time.monotonic()-started <= p['budget']['max_wall_seconds_per_stage'], 'Auditor time cap')
        need(torch.cuda.max_memory_allocated(device) <= p['budget']['max_gpu_bytes'], 'Auditor GPU cap')
        need(forward_count <= p['budget']['auditor_max_forward_images'], 'Auditor forward cap')
        need(sum(path.stat().st_size for path in args.out.rglob('*') if path.is_file()) <= p['budget']['max_output_bytes_per_stage'], 'Auditor output cap')

    def cache(identity):
        with np.load(features[identity]['path'], allow_pickle=False) as archive:
            value, grid = archive['features'], archive['grid']
        need(value.shape == (1024, 384) and value.dtype == np.float32 and np.isfinite(value).all() and grid.tolist() == [32, 32], 'Cached feature schema')
        loaded.add(identity)
        return value

    banks = [F.normalize(torch.from_numpy(np.concatenate([cache((r, a)) for a in angles])).to(device), dim=1) for r in refs]
    view_index = {r['view_id']: r for r in b['views']}
    need(len(view_index) == len(b['views']) == counts['expected_views'], 'Duplicate/missing produced views')
    expected_view_ids, view_rows, feature_checks, parity = [], [], [], []
    scalar_index = {}
    with torch.inference_mode():
        for key in p['case_keys']:
            item = reconstructed[key]; case, query, competitor = item['case'], item['query'], item['competitor']
            original_cache = cache((case['image'], 0))
            cached_d, cached_i, cached_s = all_matching(original_cache, banks, query, target, competitor, budget)
            for site, arm, rgb in item['views']:
                view_id = key+'__DN' if arm == 'DN' else key+'__N'+str(site)+'_'+arm
                expected_view_ids.append(view_id); entry = view_index[view_id]
                for name, value in dict(key=key, site_number=site, arm=arm, rgb448_sha256=array_sha(rgb)).items():
                    compare.eq(entry[name], value, 'view_binding/'+view_id+'/'+name)
                path = bound_npz(args.producer_bundle, entry)
                with np.load(path, allow_pickle=False) as archive:
                    need(set(archive.files) == {'features', 'grid', 'rgb448', 'per_reference_distances', 'per_reference_indices'}, 'Produced archive schema')
                    saved = {name: archive[name] for name in archive.files}
                compare.array(saved['rgb448'], rgb, 'edited_rgb/'+view_id)
                compare.array(saved['grid'], np.array([32, 32], np.int64), 'grid/'+view_id)
                budget(); need(forward_count < p['budget']['auditor_max_forward_images'], 'No remaining encoder budget')
                forward_count += 1
                fresh = wrapper.extract_features(normalized_tensor(rgb)).astype(np.float32)
                compare.array(fresh, saved['features'], 'fresh_feature/'+view_id, p['numerical']['feature_atol'])
                feature_checks.append(dict(view_id=view_id, saved_npz_sha256=entry['npz_sha256'], saved_rgb448_sha256=array_sha(rgb),
                                           fresh_features_sha256=array_sha(fresh), saved_features_sha256=array_sha(saved['features']),
                                           max_absolute_error=float(np.max(np.abs(fresh.astype(float)-saved['features'].astype(float))))))
                ds, indices, scalars = all_matching(saved['features'], banks, query, target, competitor, budget)
                compare.array(saved['per_reference_distances'], ds, 'matching_distance/'+view_id, 1e-12)
                compare.array(saved['per_reference_indices'], indices, 'matching_index/'+view_id)
                compare.eq(entry['scalars'], scalars, 'matching_scalar/'+view_id)
                scalar_index[(key, site, arm)] = scalars
                energy = dict(delta_squared_sum_uint8=0, total_input_delta_L2=0., changed_pixels=0, outside_patch_exact=True) if site == 0 else item['energy'][site-1]['energy'][arm]
                view_rows.append(dict(view_id=view_id, key=key, image=case['image'], query_token=query, site_number=site, arm=arm,
                                      r0_reference_index=competitor[0], r0_token_index=competitor[1],
                                      visual_flags=';'.join(visual_flags(p, case['image'], site)), **scalars, **energy))
                if arm == 'DN':
                    compare.array(saved['features'], original_cache, 'original_feature/'+key, p['numerical']['feature_atol'])
                    compare.array(ds, item['old']['distances_by_ref'], 'original_distance/'+key, p['numerical']['scalar_atol'])
                    need((scalars['nearest_reference_index'], scalars['nearest_token_index']) == target and
                         (scalars['drop_reference_index'], scalars['drop_token_index']) == competitor, 'Fresh original winner/drop differs')
                    need((cached_s['nearest_reference_index'], cached_s['nearest_token_index']) == target and
                         (cached_s['drop_reference_index'], cached_s['drop_token_index']) == competitor, 'Cached original winner/drop differs')
                    for value, old in zip((scalars['nearest_distance'], scalars['drop_distance']), item['stage_a_distances']):
                        need(abs(value-old) <= p['numerical']['scalar_atol'], 'Original Stage A distance differs')
                    scalar_fields = ('target_similarity', 'fixed_r0_similarity', 'max_nontarget_similarity', 'fixed_r0_margin', 'dynamic_nontarget_margin')
                    parity.append(dict(key=key, feature_maxabs=float(np.max(np.abs(saved['features'].astype(float)-original_cache.astype(float)))),
                                       per_reference_distance_maxabs=float(np.max(np.abs(ds.astype(float)-item['old']['distances_by_ref'].astype(float)))),
                                       cached_per_reference_distance_maxabs=float(np.max(np.abs(cached_d.astype(float)-item['old']['distances_by_ref'].astype(float)))),
                                       scalars_maxabs=max(abs(scalars[name]-cached_s[name]) for name in scalar_fields),
                                       original_target_winner_exact=True, original_drop_winner_exact=True,
                                       cached_target_winner_exact=True, cached_drop_winner_exact=True,
                                       target_distance_vs_stageA_maxabs=abs(max(0., 1-scalars['target_similarity'])-item['stage_a_distances'][0]),
                                       drop_distance_vs_stageA_maxabs=abs(scalars['drop_distance']-item['stage_a_distances'][1])))
                budget()
    need(set(expected_view_ids) == set(view_index) and loaded == required, 'View/feature coverage')
    compare.eq(b['parity'], parity, 'producer_parity')
    need(forward_count == p['budget']['expected_forward_images_per_stage'] == counts['expected_views'], 'Actual encoder budget/count')
    site_rows, image_rows = [], []
    for key in p['case_keys']:
        item = reconstructed[key]; case = item['case']; labels = {metric: [] for metric in METRICS}
        for site in range(1, item['geometry']['selected_site_count']+1):
            energy = item['energy'][site-1]['energy']['NN']
            for metric in METRICS:
                values = {'DN': scalar_index[(key, 0, 'DN')][metric]}
                values.update({arm: scalar_index[(key, site, arm)][metric] for arm in ('NN', 'DD', 'ND')})
                contrasts = site_contrasts(values, p['numerical']['direction_deadband'])
                labels[metric].append(contrasts['classification'])
                site_rows.append(dict(key=key, image=case['image'], site_number=site, query_token=item['query'], metric=metric,
                                      role='primary' if metric == METRICS[0] else 'secondary', D_pixels=item['geometry']['D_size'],
                                      single_edit_squared_energy_uint8=energy['delta_squared_sum_uint8'],
                                      zero_content_contrast=energy['delta_squared_sum_uint8'] == 0,
                                      visual_flags=';'.join(visual_flags(p, case['image'], site)),
                                      **{'s'+arm: value for arm, value in values.items()}, **contrasts))
        for metric in METRICS:
            image_rows.append(dict(key=key, image=case['image'], query_token=item['query'], metric=metric,
                                   role='primary' if metric == METRICS[0] else 'secondary', available_sites=len(labels[metric]),
                                   two_site_eligible=len(labels[metric]) == 2, classification=stable_image_classification(labels[metric]),
                                   site_classifications=';'.join(labels[metric]),
                                   availability_reason='TWO_SITES' if len(labels[metric]) == 2 else 'INSUFFICIENT_SITES',
                                   visual_flags=';'.join(visual_flags(p, case['image']))))
    tables = {'view_metrics.csv': view_rows, 'site_contrasts.csv': site_rows, 'image_classifications.csv': image_rows}
    for name, rows in tables.items():
        write_csv(args.out/name, rows)
    classifications = {}
    for metric in METRICS:
        images = [r for r in image_rows if r['metric'] == metric]; sites = [r for r in site_rows if r['metric'] == metric]
        classifications[metric] = dict(source_images=9, two_site_eligible_images=counts['two_site_images'], available_sites=site_count,
                                       image_classes=dict(Counter(r['classification'] for r in images)),
                                       site_classes=dict(Counter(r['classification'] for r in sites)))
    budget()
    summary = dict(status='COMPLETE', utc=datetime.now(timezone.utc).isoformat(), protocol_sha256=sha(args.protocol),
                   auditor_source_sha256=sha(__file__), producer_bundle_sha256=sha(args.producer_bundle),
                   counts=counts, primary_metric=METRICS[0], metrics=list(METRICS), classifications=classifications,
                   model_forwards=forward_count, training_updates=0, threshold_fits=0, dataset_role='GT_selected_exposed_development',
                   direction_deadband=p['numerical']['direction_deadband'],
                   visual_flags_before_execution=p['visual_flags_before_execution'],
                   metrics_input='SHA-bound saved features independently verified by a complete fresh encoder replay',
                   limitations=p['limitations'], repeated_unit='original image; sites are controls, not iid samples',
                   output_sha256={name: sha(args.out/name) for name in tables})
    save(args.out/'summary.json', summary)
    result = dict(status='PASS', audit_source_sha256=sha(__file__), protocol_sha256=sha(args.protocol),
                  producer_source_sha256=sha(producer_path), producer_bundle_sha256=sha(args.producer_bundle),
                  parent_bundle_sha256=sha(args.bundle), token_bundle_sha256=sha(args.token_bundle),
                  feature_manifest_sha256=sha(args.feature_manifest), preflight_sha256=sha(args.preflight), geometry_sha256=sha(args.geometry),
                  summary_sha256=sha(args.out/'summary.json'), counts=counts, features_hashed=224, features_loaded=len(loaded),
                  original_source_python_files_verified=len(source_checks), model_forwards=forward_count, training_updates=0,
                  maximum_absolute_error=dict(compare.errors), comparison_elements=dict(compare.elements),
                  fresh_feature_checks=feature_checks, original_parity=parity, geometry_checks=geometry_checks,
                  csv_rows={name: len(rows) for name, rows in tables.items()},
                  classifications=classifications, elapsed_seconds=time.monotonic()-started,
                  gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                  versions=dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__, cuda=torch.version.cuda),
                  independence=['Same-AI independent implementation, not human validation.',
                                'No producer/preflight imports: independent mask candidates, immutable RGB assignments, input tensor construction.',
                                'Frozen original model loader and PIL/Torch primitives shared deliberately.',
                                'All saved features checked against complete fresh re-encoding; scalar readout uses those verified saved features.',
                                'First independent consumer computes conditional contrasts and classifications; no producer classification is reused.'])
    budget()
    return result


def self_test():
    import torch
    native = np.zeros((448, 448), bool); native[3:5, 4:6] = True
    _, support, geo = geometry(native, 0)
    need(geo['selected_site_count'] == 2, 'Two-site fixture')
    occupied = set()
    for site in geo['selected_sites']:
        coords = [tuple(c) for c in site['coordinates_yx']]
        need(all(not support[y, x] for y, x in coords) and occupied.isdisjoint(coords), 'Normal sites')
        occupied.update(coords)
    rgb = np.random.default_rng(12).integers(0, 256, (448, 448, 3), dtype=np.uint8)
    _, energy = rebuild_edits(rgb, geo['D_coordinates_yx'], geo['selected_sites'][0]['coordinates_yx'], geo['patch_yx_yx'])
    need(energy['NN'] == energy['DD'], 'Reciprocal exact energy')
    for expected, values in [('D_SOURCE_PREFERENCE', dict(DN=1, NN=0, DD=2, ND=1)),
                              ('N_SOURCE_PREFERENCE', dict(DN=-1, NN=0, DD=-2, ND=-1)),
                              ('MIXED', dict(DN=-1, NN=0, DD=8, ND=-1)),
                              ('INCONCLUSIVE', dict(DN=0, NN=0, DD=0, ND=0))]:
        result = site_contrasts(values, 2e-5)
        need(result['classification'] == expected, 'Conditional sign gate')
        need(abs(result['marginal_at_D_site']+result['marginal_at_N_site']-result['all_D_vs_all_N']) < 1e-12, 'Factorial identity')
    need(stable_image_classification(['D_SOURCE_PREFERENCE']) == 'INCONCLUSIVE', 'One site is insufficient')
    need(stable_image_classification(['D_SOURCE_PREFERENCE', 'N_SOURCE_PREFERENCE']) == 'MIXED', 'Site reversal')
    need(stable_image_classification(['D_SOURCE_PREFERENCE']*2) == 'D_SOURCE_PREFERENCE', 'Stable sites')
    banks = [torch.tensor([[1., 0.], [0., 1.], [1., 0.]], dtype=torch.float32) for _ in range(3)]
    distances, indices, scalars = all_matching(np.array([[1., 0.], [0., 1.]], np.float32), banks, 0, (0, 0), (0, 2), lambda: None)
    need(distances.shape == indices.shape == (3, 2), 'Full per-reference arrays')
    need((scalars['nearest_reference_index'], scalars['nearest_token_index']) == (0, 0), 'Stable original ties')
    need((scalars['drop_reference_index'], scalars['drop_token_index']) == (0, 2), 'Same-reference DROP competitor')
    need(scalars['fixed_r0_margin'] == scalars['dynamic_nontarget_margin'] == 0., 'Scalar float subtraction')
    return dict(status='PASS', scientific_cases_opened=0, model_forwards=0,
                checks=['geometry/order/exclusion', 'original-byte reciprocal edits', 'exact equal energy',
                        'four conditional signs', 'interaction reversal', 'deadband', 'image/site denominators',
                        'full matching arrays', 'stable ties', 'same-reference DROP competitor'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source-root', 'project-root', 'protocol', 'producer-bundle', 'geometry', 'preflight', 'bundle', 'token-bundle', 'feature-manifest', 'out'):
        parser.add_argument('--'+name, type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test()))
    else:
        need(all(getattr(args, key) is not None for key in ('source_root', 'project_root', 'protocol', 'producer_bundle', 'geometry', 'preflight', 'bundle', 'token_bundle', 'feature_manifest', 'out')), 'All input paths required')
        out = args.out.resolve()
        protected = [args.source_root, args.project_root, args.producer_bundle.parent, args.geometry.parent,
                     args.bundle.parent, args.token_bundle.parent, args.feature_manifest.parent, args.preflight.parent,
                     args.protocol.parent, *[Path(r['path']).parent for r in read(args.feature_manifest)['features']]]
        for item in protected:
            root = item.resolve()
            need(out != root and out not in root.parents and root not in out.parents, 'Output overlaps protected input/source')
        need(not out.exists(), 'Refusing existing output directory')
        out.mkdir(parents=True, exist_ok=False)
        try:
            result = audit(args); result['self_test'] = self_test()
            save(out/'audit.json', result)
            print(json.dumps({key: result[key] for key in ('status', 'model_forwards', 'csv_rows', 'maximum_absolute_error', 'elapsed_seconds', 'gpu_peak_allocated_bytes')}))
        except Exception as error:
            save(out/'failure.json', dict(status='FAILED', auditor_source_sha256=sha(__file__), exception=repr(error), traceback=traceback.format_exc()))
            raise
