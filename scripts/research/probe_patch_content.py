#!/usr/bin/env python3
"""Geometry preflight and sealed forward-only reciprocal two-site diagnostic.

D is the positive support of PIL F-mode BILINEAR resize(native GT, 448x448),
intersected with the already selected 14x14 query patch. N is an integer
translation of the identical D shape, within that patch and disjoint from
the GLOBAL projected GT support. Sort by (dy*dy+dx*dx, dy, dx); select the
first candidate, then the first disjoint from it. No fallback or scores.

Every edit reads original uint8 RGB: NN copies N to D, DD copies D to N,
ND swaps both simultaneously. GT is used to design this exposed-development
diagnostic; these are synthetic interventions, not verified clean images.
The default preflight uses no encoder. --execute requires a separately frozen
protocol and saves raw features/matching scalars; it performs no training,
thresholding, content-preference classification, or effectiveness evaluation.
"""
import argparse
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


def projected_support(native_gt, size=448):
    """Same PIL bilinear spatial resize family as RGB, without mask rounding."""
    native_gt = np.asarray(native_gt)
    need(native_gt.ndim == 2 and native_gt.dtype == np.bool_, 'Native GT must be a boolean image')
    resized = np.asarray(Image.fromarray(native_gt.astype(np.float32)).resize(
        (size, size), Image.Resampling.BILINEAR), dtype=np.float32)
    need(np.isfinite(resized).all() and np.all((resized >= 0) & (resized <= 1)), 'Invalid bilinear mask projection')
    return resized, resized > 0


def enumerate_sites(global_support, token, grid=32, patch_size=14):
    """Return D coordinates, every eligible shift, and at most two fixed N sites."""
    global_support = np.asarray(global_support)
    side = grid * patch_size
    need(global_support.shape == (side, side) and global_support.dtype == np.bool_, 'Support geometry')
    need(type(token) is int and 0 <= token < grid * grid, 'Token outside grid')
    row, col = divmod(token, grid)
    y0, x0 = row * patch_size, col * patch_size
    y1, x1 = y0 + patch_size, x0 + patch_size
    d = np.argwhere(global_support[y0:y1, x0:x1]) + np.array([y0, x0])
    candidates = []
    if len(d):
        for dy in range(-(patch_size - 1), patch_size):
            for dx in range(-(patch_size - 1), patch_size):
                n = d + [dy, dx]
                if (np.all((n[:, 0] >= y0) & (n[:, 0] < y1))
                        and np.all((n[:, 1] >= x0) & (n[:, 1] < x1))
                        and not global_support[n[:, 0], n[:, 1]].any()):
                    candidates.append(dict(dy=dy, dx=dx, squared_distance=dy*dy+dx*dx))
    candidates.sort(key=lambda c: (c['squared_distance'], c['dy'], c['dx']))
    selected = []
    occupied = set()
    for rank, candidate in enumerate(candidates):
        n = d + [candidate['dy'], candidate['dx']]
        codes = set((n[:, 0] * side + n[:, 1]).tolist())
        if not (codes & occupied):
            selected.append(dict(**candidate, candidate_rank=rank, coordinates_yx=n.tolist()))
            occupied |= codes
            if len(selected) == 2:
                break
    region = global_support[y0:y1, x0:x1]
    return dict(token=token, row=row, col=col, patch_yx_yx=[y0, x0, y1, x1],
                D_size=len(d), D_coordinates_yx=d.tolist(),
                eligible_nonGT_pixels=int((~region).sum()), candidate_count=len(candidates),
                candidates=candidates, selected_site_count=len(selected), selected_sites=selected,
                availability='TWO_SITES' if len(selected) == 2 else 'ONE_SITE' if selected else 'NO_SITE')


def reciprocal_edits(rgb, d_coordinates, n_coordinates, patch_box):
    """All sources come from original RGB. Return edits and exact energy evidence."""
    rgb = np.asarray(rgb)
    need(rgb.dtype == np.uint8 and rgb.ndim == 3 and rgb.shape[2] == 3, 'Expected uint8 RGB')
    d, n = np.asarray(d_coordinates, np.int64), np.asarray(n_coordinates, np.int64)
    need(d.shape == n.shape and d.ndim == 2 and d.shape[1] == 2 and len(d) > 0, 'D/N shape mismatch')
    y0, x0, y1, x1 = patch_box
    for c in (d, n):
        need(np.all((c[:, 0] >= y0) & (c[:, 0] < y1) & (c[:, 1] >= x0) & (c[:, 1] < x1)), 'Edit outside patch')
        need(len(np.unique(c, axis=0)) == len(c), 'Repeated site coordinate')
    need(not (set(map(tuple, d)) & set(map(tuple, n))), 'D and N overlap')
    need(np.all(n-d == n[0]-d[0]), 'N is not a translated D shape')
    edits = {name: rgb.copy() for name in ('NN', 'DD', 'ND')}
    edits['NN'][d[:, 0], d[:, 1]] = rgb[n[:, 0], n[:, 1]]
    edits['DD'][n[:, 0], n[:, 1]] = rgb[d[:, 0], d[:, 1]]
    edits['ND'][d[:, 0], d[:, 1]] = rgb[n[:, 0], n[:, 1]]
    edits['ND'][n[:, 0], n[:, 1]] = rgb[d[:, 0], d[:, 1]]
    region = np.zeros(rgb.shape[:2], bool); region[y0:y1, x0:x1] = True
    energy = {}
    for name, edited in edits.items():
        need(np.array_equal(edited[~region], rgb[~region]), 'Outside-patch bytes changed')
        delta = edited.astype(np.int64)-rgb.astype(np.int64)
        squared = int(np.sum(delta*delta, dtype=np.int64))
        energy[name] = dict(delta_squared_sum_uint8=squared, total_input_delta_L2=math.sqrt(squared)/255.,
                            changed_pixels=int(np.count_nonzero(np.any(delta != 0, axis=2))),
                            outside_patch_exact=True)
    need(energy['NN']['delta_squared_sum_uint8'] == energy['DD']['delta_squared_sum_uint8'], 'Reciprocal single-edit energy differs')
    need(energy['ND']['delta_squared_sum_uint8'] == 2*energy['NN']['delta_squared_sum_uint8'], 'Swap energy is not twice single-edit squared energy')
    return edits, energy


def contact_pages(rows, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    files = []
    # Fixed pages of three original cases; never select pages by edit appearance.
    for page in range(0, len(rows), 3):
        entries = [(r, site) for r in rows[page:page+3] for site in (r['sites'] or [None])]
        fig, axes = plt.subplots(len(entries), 5, figsize=(15, 2.7*len(entries)), squeeze=False, dpi=150)
        for row, (record, site) in zip(axes, entries):
            rgb, geometry = record['rgb'], record['geometry']
            y, x, y1, x1 = geometry['patch_yx_yx']; cy, cx = max(0, y-14), max(0, x-14)
            cy1, cx1 = min(448, y1+14), min(448, x1+14)
            images = [rgb]+([site['edits'][name] for name in ('NN', 'DD', 'ND')] if site else [None]*3)
            for ax, image, title in zip(row[:4], images, ('Original D,N', 'NN: D <- N', 'DD: N <- D', 'ND: simultaneous swap')):
                if image is not None:
                    ax.imshow(image[cy:cy1, cx:cx1], interpolation='nearest')
                    ax.add_patch(Rectangle((x-cx-.5, y-cy-.5), 14, 14, fill=False, edgecolor='yellow', linewidth=.7))
                else:
                    ax.text(.5, .5, 'No eligible N site', ha='center', va='center')
                ax.set_title(title, fontsize=9)
            mask = np.zeros((448, 448, 3), np.uint8)
            d = np.asarray(geometry['D_coordinates_yx'], np.int64).reshape(-1, 2)
            if len(d): mask[d[:, 0], d[:, 1]] = [255, 60, 60]
            if site:
                n = np.asarray(site['site']['coordinates_yx']); mask[n[:, 0], n[:, 1]] = [0, 220, 255]
            row[4].imshow(mask[cy:cy1, cx:cx1], interpolation='nearest')
            row[4].add_patch(Rectangle((x-cx-.5, y-cy-.5), 14, 14, fill=False, edgecolor='yellow', linewidth=.7))
            shift = f"N{site['number']} shift({site['site']['dy']},{site['site']['dx']})" if site else 'NO SITE'
            row[4].set_title(f"D red / N cyan; size {geometry['D_size']}", fontsize=9)
            row[0].set_ylabel(Path(record['image']).stem+' '+shift, fontsize=9)
            for ax in row:
                ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle('CPU-only synthetic reciprocal edits; fixed original FOCUS9 positions\nD = bilinear native-GT support within patch; N = translated shape outside global support', fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, .95))
        path = out/f'contact_sheet_{page//3+1:02d}.png'
        need(not path.exists(), 'Contact sheet exists'); fig.savefig(path); plt.close(fig)
        files.append(dict(path=path.name, sha256=sha(path), original_case_count=len(rows[page:page+3]), displayed_sites=len(entries)))
    return files


def preflight(args):
    start = time.monotonic()
    need(not args.out.exists(), 'Refusing existing output directory')
    bundle, observation, manifest = read(args.bundle), read(args.observations), read(args.manifest)
    need(bundle['status'] == 'PASS', 'Parent bundle not PASS')
    lookup = {c['key']: c for c in bundle['cases']}; samples = {s['image']: s for s in manifest['samples']}
    cases = observation['cases']
    need(len(cases) == 9 and len({c['key'] for c in cases}) == 9, 'Expected the fixed nine observations')
    records, plotting = [], []
    for obs in cases:
        c = lookup[obs['key']]
        need(c['class_name'] == 'capsules' and c['seed'] == 17 and c['image'] == obs['image'], 'Observation identity mismatch')
        path = (args.bundle.resolve().parent/c['npz']).resolve()
        need(args.bundle.resolve().parent in path.parents and sha(path) == c['npz_sha256'], 'Case NPZ path/hash')
        ip, mp = args.data_root/c['image'], args.data_root/samples[c['image']]['mask']
        with np.load(path, allow_pickle=False) as z:
            rgb, native, gt, fraction = z['rgb448'], z['gt_native'], z['gt448'], z['gt_frac32']
        original = Image.open(ip).convert('RGB')
        need(np.array_equal(rgb, np.asarray(original.resize((448, 448), Image.Resampling.BILINEAR))), 'RGB cache differs from original pipeline')
        need(np.array_equal(native, np.asarray(Image.open(mp).convert('L')) > 0), 'Native GT differs')
        need(np.array_equal(gt, np.asarray(Image.fromarray(native).resize((448, 448), Image.Resampling.NEAREST)) > 0), 'Nearest GT448 differs')
        projected, support = projected_support(native)
        token = int(obs['fixed_gt_token']); geometry = enumerate_sites(support, token)
        y, x, y1, x1 = geometry['patch_yx_yx']
        sites, evidence = [], []
        for number, site in enumerate(geometry['selected_sites'], 1):
            edited, energy = reciprocal_edits(rgb, geometry['D_coordinates_yx'], site['coordinates_yx'], geometry['patch_yx_yx'])
            sites.append(dict(number=number, site=site, edits=edited))
            evidence.append(dict(site_number=number, energy=energy,
                                 reciprocal_single_energy_exact=True, source_is_original_for_all_edits=True))
        record = dict(key=c['key'], image=c['image'], image_path=str(ip), image_sha256=sha(ip),
                      mask_path=str(mp), mask_sha256=sha(mp), npz_path=str(path), npz_sha256=sha(path),
                      native_size_wh=list(original.size), geometry=geometry, edit_evidence=evidence,
                      original_nearest_GT_patch_pixels=int(gt[y:y1, x:x1].sum()),
                      original_nearest_GT_patch_fraction=float(gt[y:y1, x:x1].mean()),
                      original_native_area_fraction=float(fraction[geometry['row'], geometry['col']]),
                      projected_GT_support_global_pixels=int(support.sum()),
                      projected_GT_patch_weight_sum=float(projected[y:y1, x:x1].sum(dtype=np.float64)),
                      input_rgb_and_native_GT_and_nearest_GT_exact=True)
        records.append(record); plotting.append(dict(image=c['image'], rgb=rgb, geometry=geometry, sites=sites))
    args.out.mkdir(parents=True, exist_ok=False)
    save(args.out/'geometry.json', dict(cases=records, coordinates='zero-based y,x; boxes have exclusive bottom/right'))
    artifacts = contact_pages(plotting, args.out)
    result = dict(status='CPU_PREFLIGHT_COMPLETE', source_sha256=sha(__file__),
                  input_hashes={name: dict(path=str(getattr(args, name)), sha256=sha(getattr(args, name))) for name in ('bundle', 'observations', 'manifest')},
                  geometry_sha256=sha(args.out/'geometry.json'), cases=len(records),
                  selected_sites=sum(r['geometry']['selected_site_count'] for r in records),
                  availability={name: sum(r['geometry']['availability'] == name for r in records) for name in ('TWO_SITES', 'ONE_SITE', 'NO_SITE')},
                  artifacts=artifacts, model_forwards=0, training_updates=0, scientific_effectiveness='NOT_EVALUATED',
                  elapsed_seconds=time.monotonic()-start,
                  notes=['No model outcomes or scores enter position, site, or image selection.',
                         'Bilinear support is a mask-projection footprint; RGB uint8 rounding and annotation uncertainty remain.',
                         'N is outside projected GT support, not a guarantee of semantically pristine material.',
                         'All edits use original RGB; no source is a sequentially edited image.',
                         'Reciprocal equal L2 does not guarantee equal perceptual realism or eliminate seam artifacts.',
                         '14x14 describes input support, not the contextual transformer receptive field.'])
    save(args.out/'preflight.json', result)
    print(json.dumps({k: result[k] for k in ('status', 'cases', 'selected_sites', 'availability', 'model_forwards', 'source_sha256')}))


def match_features(features, banks, query_token, target, r0, budget=lambda: None):
    """Original full-query GEMM shape, then read one frozen query row.

    Legacy NN identities use per-reference max, clamped distance, then lowest
    reference argmin. The dynamic margin instead uses the actual raw maximum
    cosine excluding only the target token. Both identities are recorded.
    Python float subtraction preserves the declared FP64 margin arithmetic.
    """
    import torch
    import torch.nn.functional as F
    q = F.normalize(torch.from_numpy(features).to(banks[0].device), dim=1)
    distances, indices, fixed_rows = [], [], []
    for bank in banks:
        ds, ids, selected = [], [], None
        for start in range(0, len(q), 512):
            sim = q[start:start+512] @ bank.T
            value, where = sim.max(dim=1)
            ds.append((1-value).clamp_min(0).cpu().numpy()); ids.append(where.cpu().numpy())
            if start <= query_token < start+len(sim):
                selected = sim[query_token-start].clone()
            del sim
            budget()
        distances.append(np.concatenate(ds)); indices.append(np.concatenate(ids)); fixed_rows.append(selected)
    distances, indices = np.stack(distances), np.stack(indices)
    target_cos = float(fixed_rows[target[0]][target[1]].item())
    r0_cos = float(fixed_rows[r0[0]][r0[1]].item())
    remaining_cos, remaining_tokens = [], []
    for r, row in enumerate(fixed_rows):
        if r == target[0]:
            row = row.clone(); row[target[1]] = -torch.inf
        val, idx = row.max(dim=0)
        remaining_cos.append(float(val.item())); remaining_tokens.append(int(idx.item()))
    winner = int(np.argmin(distances[:, query_token]))
    # Clamp AFTER each reference's token reduction, exactly as the baseline.
    remaining_dist = np.maximum(np.float32(0), np.float32(1)-np.asarray(remaining_cos, np.float32))
    drop = int(np.argmin(remaining_dist)); raw_best = int(np.argmax(remaining_cos))
    scalars = dict(target_similarity=target_cos, fixed_r0_similarity=r0_cos,
                   max_nontarget_similarity=remaining_cos[raw_best],
                   fixed_r0_margin=target_cos-r0_cos,
                   dynamic_nontarget_margin=target_cos-remaining_cos[raw_best],
                   nearest_reference_index=winner, nearest_token_index=int(indices[winner, query_token]),
                   nearest_distance=float(distances[winner, query_token]),
                   drop_reference_index=drop, drop_token_index=remaining_tokens[drop],
                   drop_distance=float(remaining_dist[drop]),
                   max_nontarget_reference_index=raw_best, max_nontarget_token_index=remaining_tokens[raw_best])
    return dict(per_reference_distances=distances, per_reference_indices=indices), scalars


def bound_case(bundle_path, case):
    base = Path(bundle_path).resolve().parent
    path = (base/case['npz']).resolve()
    need(base in path.parents and sha(path) == case['npz_sha256'], 'Case path/hash mismatch')
    return path


def execute(args):
    """Frozen bounded forward-only diagnostic; no classification or GT metrics."""
    started = time.monotonic()
    p, parent, token_bundle, fm = [read(path) for path in
                                  (args.protocol, args.bundle, args.token_bundle, args.feature_manifest)]
    need(p['status'] == 'FROZEN_BEFORE_EXECUTION' and sha(__file__) == p['producer_source_sha256'], 'Producer/protocol not frozen')
    need(not args.out.exists(), 'Refusing existing output')
    need(p['budget']['training_updates'] == 0 and p['numerical']['tf32'] is False
         and p['numerical']['matmul_query_chunk'] == 512, 'Unsupported execution arithmetic/training')
    file_hashes = []

    def bind(role, path, expected):
        path = Path(path).resolve()
        need(sha(path) == expected, 'Input/source SHA differs: '+role)
        file_hashes.append(dict(role=role, path=str(path), sha256=expected))
        return path

    bind('protocol', args.protocol, sha(args.protocol))
    for role, path, field in [('producer', Path(__file__), 'producer_source_sha256'),
                              ('parent_bundle', args.bundle, 'parent_bundle_sha256'),
                              ('token_bundle', args.token_bundle, 'token_bundle_sha256'),
                              ('feature_manifest', args.feature_manifest, 'feature_manifest_sha256'),
                              ('geometry', args.geometry, 'geometry_sha256'), ('preflight', args.preflight, 'preflight_sha256')]:
        bind(role, path, p[field])
    paths = {'observations': args.source_root/'research/outputs/reference_full_cohort_v1/descriptive_token_observation.json',
             'course_manifest': args.source_root/'research/outputs/course_p1p2/manifest.json',
             'source_snapshots': args.source_root/'research/course/source_snapshots.json',
             'weights': args.project_root/'weights/dinov2_vits14_pretrain.pth',
             'materialization': args.project_root/'data/visa_course/materialization.json'}
    for role, path in paths.items():
        bind(role, path, p[role+'_sha256'])
    for relative, expected in p['original_source_sha256'].items():
        bind('original_source:'+relative, args.project_root/relative, expected)
    snapshots = read(paths['source_snapshots'])
    for package in ('AnomalyDINO', 'dinov2'):
        for relative, expected in snapshots[package]['files'].items():
            if relative.endswith('.py'):
                bind('third_party:'+package+'/'+relative, args.project_root/'third_party'/package/relative, expected)
    need(parent['status'] == token_bundle['status'] == 'PASS', 'Input bundle not PASS')
    need(token_bundle['input_bundle_sha256'] == p['parent_bundle_sha256']
         and token_bundle['feature_manifest_sha256'] == p['feature_manifest_sha256'], 'Stage A input binding differs')
    geometry, pf = read(args.geometry), read(args.preflight)
    need(pf['status'] == 'CPU_PREFLIGHT_COMPLETE' and pf['geometry_sha256'] == p['geometry_sha256'], 'Preflight/geometry binding')
    old = {c['key']: c for c in parent['cases']}; old_token = {c['key']: c for c in token_bundle['cases']}
    geos = {c['key']: c for c in geometry['cases']}; observations = {c['key']: c for c in read(paths['observations'])['cases']}
    keys = p['case_keys']
    need(len(keys) == len(set(keys)) == len(geos) == p['counts']['source_images'] == 9, 'Nine fixed case keys required')
    need([c['key'] for c in geometry['cases']] == keys and set(observations) == set(keys), 'Fixed observation/geometry identities differ')
    cases = [old[key] for key in keys]
    refs, angles = cases[0]['references'], p['angles']
    need(len(refs) == len(set(refs)) == 8 and angles == list(range(0, 360, 45)), 'Reference bank identity')
    need(all(c['references'] == refs and c['angles'] == angles for c in cases), 'Case reference bank differs')
    target = (p['target_reference_index'], p['target_token_index'])
    need(target == (5, 458), 'Unexpected fixed target')
    need(token_bundle['target_reference_index'] == target[0]
         and token_bundle['target_reference'] == refs[target[0]], 'Stage A target identity differs')
    selected_sites = sum(geos[key]['geometry']['selected_site_count'] for key in keys)
    expected_views = len(keys)+3*selected_sites
    need(selected_sites == p['counts']['sites'] == pf['selected_sites'] and
         expected_views == p['counts']['expected_views'] == p['budget']['expected_forward_images_per_stage'], 'Declared view counts differ')
    for name, count in [('two_site_images', 2), ('one_site_images', 1), ('no_site_images', 0)]:
        need(sum(geos[key]['geometry']['selected_site_count'] == count for key in keys) == p['counts'][name], 'Availability count differs')
    need(sum(geos[key]['geometry']['selected_site_count'] > 0 for key in keys) == p['counts']['available_images'], 'Available image count differs')
    features = {(r['image'], r['angle']): r for r in fm['features']}
    required = {(c['image'], 0) for c in cases} | {(r, a) for r in refs for a in angles}
    need(len(features) == len(fm['features']) == 224 and len(required) == 73 and required <= set(features), 'Feature manifest/view set differs')
    protected = [args.source_root, args.project_root, args.bundle.parent, args.token_bundle.parent,
                 args.protocol.parent, args.geometry.parent, args.preflight.parent, args.feature_manifest.parent,
                 *[Path(r['path']).parent for r in features.values()]]
    output = args.out.resolve()
    for value in protected:
        value = Path(value).resolve()
        need(output != value and output not in value.parents and value not in output.parents, 'Output overlaps protected input/source tree')
    args.out.mkdir(parents=True, exist_ok=False)
    forward_images, views, parity, output_cases = 0, [], [], []
    torch, device = None, None

    def budget():
        need(time.monotonic()-started <= p['budget']['max_wall_seconds_per_stage'], 'Wall-time cap exceeded')
        need(sum(f.stat().st_size for f in args.out.rglob('*') if f.is_file()) <= p['budget']['max_output_bytes_per_stage'], 'Output cap exceeded')
        if torch is not None:
            need(torch.cuda.max_memory_allocated(device) <= p['budget']['max_gpu_bytes'], 'GPU memory cap exceeded')

    try:
        feature_hashes = []
        for identity, record in sorted(features.items()):
            path = Path(record['path'])
            need(path.is_absolute() and sha(path) == record['sha256'], 'Cached feature path/hash differs')
            feature_hashes.append(dict(image=identity[0], angle=identity[1], path=str(path), sha256=record['sha256'], loaded=identity in required))
            budget()
        sample_map = {c['image']: c for c in read(paths['course_manifest'])['samples']}
        material = {c['path']: c for c in read(paths['materialization'])['files']}
        data_root = args.project_root/'data/visa_course/raw'
        case_hashes, prepared = [], {}
        names = token_bundle['arm_names']; drop_arm = names.index('DROP_458'); k8_arm = names.index('K8')
        target_column = token_bundle['token_ids'].index(target[1])
        for c in cases:
            key = c['key']; g = geos[key]; path = bound_case(args.bundle, c); tp = bound_case(args.token_bundle, old_token[key])
            ip, mp = data_root/c['image'], data_root/sample_map[c['image']]['mask']
            need(sha(ip) == material[c['image']]['sha256'] == g['image_sha256'], 'Original image hash differs')
            need(sha(mp) == material[sample_map[c['image']]['mask']]['sha256'] == g['mask_sha256'], 'Original mask hash differs')
            case_hashes.append(dict(key=key, parent_npz_path=str(path), parent_npz_sha256=c['npz_sha256'],
                                    token_npz_path=str(tp), token_npz_sha256=old_token[key]['npz_sha256'],
                                    image_path=str(ip), image_sha256=sha(ip), mask_path=str(mp), mask_sha256=sha(mp)))
            with np.load(path, allow_pickle=False) as z:
                rgb, native, old_distances = z['rgb448'], z['gt_native'], z['distances_by_ref']
            need(np.array_equal(rgb, np.asarray(Image.open(ip).convert('RGB').resize((448, 448), Image.Resampling.BILINEAR))), 'Original RGB448 differs')
            need(np.array_equal(native, np.asarray(Image.open(mp).convert('L')) > 0), 'Original native GT differs')
            _, support = projected_support(native); token = int(observations[key]['fixed_gt_token'])
            computed = enumerate_sites(support, token)
            need(computed == g['geometry'], 'Frozen site geometry changed')
            with np.load(tp, allow_pickle=False) as z:
                arm_d, arm_r, arm_t, token_d = z['arm_distances'], z['arm_winner_reference_indices'], z['arm_winner_token_indices'], z['token_distances']
            r0 = (int(arm_r[drop_arm, token]), int(arm_t[drop_arm, token]))
            need(r0 != target and (int(arm_r[k8_arm, token]), int(arm_t[k8_arm, token])) == target, 'Original target/r0 identity differs')
            selected = [('DN', 0, rgb)]
            for number, site in enumerate(computed['selected_sites'], 1):
                edits, energy = reciprocal_edits(rgb, computed['D_coordinates_yx'], site['coordinates_yx'], computed['patch_yx_yx'])
                need(energy == g['edit_evidence'][number-1]['energy'], 'Frozen edit energy changed')
                selected.extend((arm, number, edits[arm]) for arm in ('NN', 'DD', 'ND'))
            prepared[key] = dict(views=selected, query_token=token, r0=r0, old_distances=old_distances,
                                 stage_a_target_distance=float(token_d[target_column, token]), stage_a_drop_distance=float(arm_d[drop_arm, token]))
            output_cases.append(dict(key=key, image=c['image'], query_token=token, r0_reference_index=r0[0], r0_token_index=r0[1], selected_site_count=computed['selected_site_count']))
            budget()
        save(args.out/'input_hashes.json', dict(files=file_hashes, features=feature_hashes, cases=case_hashes))
        os.environ['XFORMERS_DISABLED'] = '1'; os.environ['PYTHONDONTWRITEBYTECODE'] = '1'; sys.dont_write_bytecode = True
        import torch as tm
        import torch.nn.functional as F
        from torchvision.transforms import functional as TF
        import PIL
        torch, device = tm, tm.device(args.device)
        need(device.type == 'cuda' and torch.cuda.is_available(), 'Frozen execution requires CUDA')
        torch.set_num_threads(6); torch.manual_seed(17); np.random.seed(17)
        torch.set_float32_matmul_precision('highest'); torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False; torch.backends.cudnn.benchmark = False
        torch.cuda.set_per_process_memory_fraction(min(1., p['budget']['max_gpu_bytes']/torch.cuda.get_device_properties(device).total_memory), device)
        torch.cuda.reset_peak_memory_stats(device)
        sys.path[:0] = [str(args.project_root/'scripts/p1'), str(args.project_root/'third_party/dinov2'), str(args.project_root/'third_party/AnomalyDINO')]
        from run_diagnostic import load_frozen_model
        wrapper = load_frozen_model(str(device), {'smaller_edge': 448})
        loaded = set()

        def feature(identity):
            with np.load(features[identity]['path'], allow_pickle=False) as z:
                f, grid = z['features'], z['grid']
            need(f.dtype == np.float32 and f.shape == (1024, 384) and np.isfinite(f).all() and grid.tolist() == [32, 32], 'Cached feature format')
            loaded.add(identity)
            return f

        banks = [F.normalize(torch.from_numpy(np.concatenate([feature((r, a)) for a in angles])).to(device), dim=1) for r in refs]
        (args.out/'views').mkdir()
        with torch.inference_mode():
            for c in cases:
                key, info = c['key'], prepared[c['key']]
                cached = feature((c['image'], 0))
                cache_arrays, cache_scalars = match_features(cached, banks, info['query_token'], target, info['r0'], budget)
                cached_target_exact = (cache_scalars['nearest_reference_index'], cache_scalars['nearest_token_index']) == target
                cached_drop_exact = (cache_scalars['drop_reference_index'], cache_scalars['drop_token_index']) == info['r0']
                cache_error = float(np.abs(cache_arrays['per_reference_distances'].astype(float)-info['old_distances']).max())
                need(cached_target_exact and cached_drop_exact and cache_error <= p['numerical']['scalar_atol'], 'Cached bank parity failed')
                for arm, site_number, rgb in info['views']:
                    budget(); need(forward_images < p['budget']['producer_max_forward_images'], 'Forward cap exceeded')
                    tensor = TF.normalize(TF.to_tensor(rgb), (.485, .456, .406), (.229, .224, .225))
                    forward_images += 1
                    view_id = key+'__DN' if arm == 'DN' else key+'__N'+str(site_number)+'_'+arm
                    save(args.out/f'progress_{forward_images:02d}.json', dict(view_id=view_id, attempted_forward_images=forward_images))
                    fresh = wrapper.extract_features(tensor).astype(np.float32)
                    need(fresh.shape == (1024, 384) and np.isfinite(fresh).all(), 'Fresh feature format')
                    arrays, scalars = match_features(fresh, banks, info['query_token'], target, info['r0'], budget)
                    if arm == 'DN':
                        scalar_names = ('target_similarity', 'fixed_r0_similarity', 'max_nontarget_similarity', 'fixed_r0_margin', 'dynamic_nontarget_margin')
                        check = dict(key=key, feature_maxabs=float(np.abs(fresh.astype(float)-cached).max()),
                                     per_reference_distance_maxabs=float(np.abs(arrays['per_reference_distances'].astype(float)-info['old_distances']).max()),
                                     cached_per_reference_distance_maxabs=cache_error,
                                     scalars_maxabs=max(abs(scalars[n]-cache_scalars[n]) for n in scalar_names),
                                     original_target_winner_exact=(scalars['nearest_reference_index'], scalars['nearest_token_index']) == target,
                                     original_drop_winner_exact=(scalars['drop_reference_index'], scalars['drop_token_index']) == info['r0'],
                                     cached_target_winner_exact=cached_target_exact, cached_drop_winner_exact=cached_drop_exact,
                                     target_distance_vs_stageA_maxabs=abs(max(0., 1-scalars['target_similarity'])-info['stage_a_target_distance']),
                                     drop_distance_vs_stageA_maxabs=abs(scalars['drop_distance']-info['stage_a_drop_distance']))
                        need(check['feature_maxabs'] <= p['numerical']['feature_atol'], 'Original feature parity failed')
                        need(all(check[n] for n in ('original_target_winner_exact', 'original_drop_winner_exact', 'cached_target_winner_exact', 'cached_drop_winner_exact')), 'Original fixed-row NN parity failed')
                        need(all(v <= p['numerical']['scalar_atol'] for n, v in check.items() if n.endswith('maxabs') and n != 'feature_maxabs'), 'Original scalar/bank parity failed')
                        parity.append(check)
                    destination = args.out/'views'/(view_id+'.npz')
                    with destination.open('xb') as stream:
                        np.savez(stream, features=fresh, grid=np.array([32, 32], np.int64), rgb448=rgb, **arrays)
                    views.append(dict(view_id=view_id, key=key, site_number=site_number, arm=arm,
                                      npz=str(destination.relative_to(args.out)), npz_sha256=sha(destination),
                                      rgb448_sha256=hashlib.sha256(rgb.tobytes(order='C')).hexdigest(), scalars=scalars))
                    budget()
        torch.cuda.synchronize(device)
        need(loaded == required and len(views) == forward_images == expected_views and len(parity) == 9, 'Final views/features/parity count differs')
        result = dict(status='PASS', producer_source_sha256=sha(__file__), protocol_sha256=sha(args.protocol),
                      parent_bundle_sha256=sha(args.bundle), token_bundle_sha256=sha(args.token_bundle),
                      feature_manifest_sha256=sha(args.feature_manifest), preflight_sha256=sha(args.preflight), geometry_sha256=sha(args.geometry),
                      input_hashes_sha256=sha(args.out/'input_hashes.json'), cases=output_cases, views=views, parity=parity,
                      feature_files_hashed=len(features), feature_files_loaded=len(loaded), forward_images=forward_images,
                      training_updates=0, elapsed_seconds=time.monotonic()-started, gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                      versions=dict(python=platform.python_version(), numpy=np.__version__, pillow=PIL.__version__, torch=torch.__version__, cuda=torch.version.cuda),
                      device=str(device), rgb_hash_definition='sha256 of uint8 HWC C-order raw RGB bytes',
                      limitations=['No thresholds, maps, calibration, detector effectiveness, or content-preference classification computed.',
                                   'Only declared local RGB interventions; reference bank remains fixed.',
                                   'The four unavailable-site images retain original views and remain in the source denominator.',
                                   'Raw similarity max and legacy clamped-distance NN identities are separately recorded.'])
        byte_count = sum(f.stat().st_size for f in args.out.rglob('*') if f.is_file())
        need(byte_count+len((json.dumps(result, indent=2, allow_nan=False)+'\n').encode()) <= p['budget']['max_output_bytes_per_stage'], 'Bundle would exceed byte cap')
        budget(); save(args.out/'patch_bundle.json', result)
        print(json.dumps({k: result[k] for k in ('status', 'forward_images', 'feature_files_loaded', 'elapsed_seconds', 'gpu_peak_allocated_bytes')}))
    except Exception as error:
        save(args.out/'failure.json', dict(status='FAILED', producer_source_sha256=sha(__file__), protocol_sha256=sha(args.protocol),
                                          attempted_forward_images=forward_images, saved_views=len(views), exception=repr(error), traceback=traceback.format_exc()))
        raise


def self_test():
    native = np.zeros((20, 30), bool); native[10, 15] = True
    value, support = projected_support(native, 28)
    need(support.any() and np.array_equal(support, value > 0), 'Float bilinear support')
    mask = np.zeros((28, 28), bool); mask[3:5, 4:6] = True; mask[2, 4] = True
    geometry = enumerate_sites(mask, 0, grid=2, patch_size=14)
    need(geometry['selected_site_count'] == 2, 'Two sites fixture')
    candidates = geometry['candidates']
    need(candidates == sorted(candidates, key=lambda c: (c['squared_distance'], c['dy'], c['dx'])), 'Shift ordering')
    used = set()
    for site in geometry['selected_sites']:
        coords = np.asarray(site['coordinates_yx']); need(not mask[coords[:, 0], coords[:, 1]].any(), 'N intersects global GT')
        current = set(map(tuple, coords)); need(not current & used, 'N sites overlap'); used |= current
    rgb = np.random.default_rng(17).integers(0, 256, (28, 28, 3), dtype=np.uint8)
    edited, evidence = reciprocal_edits(rgb, geometry['D_coordinates_yx'], geometry['selected_sites'][0]['coordinates_yx'], geometry['patch_yx_yx'])
    d = np.asarray(geometry['D_coordinates_yx']); n = np.asarray(geometry['selected_sites'][0]['coordinates_yx'])
    need(np.array_equal(edited['ND'][d[:, 0], d[:, 1]], rgb[n[:, 0], n[:, 1]]) and np.array_equal(edited['ND'][n[:, 0], n[:, 1]], rgb[d[:, 0], d[:, 1]]), 'Simultaneous original sources')
    full = np.ones((28, 28), bool); need(enumerate_sites(full, 0, 2, 14)['selected_site_count'] == 0, 'No fallback')
    half = np.zeros((28, 28), bool); half[:7, :14] = True
    need(enumerate_sites(half, 0, 2, 14)['selected_site_count'] == 1, 'Only one site must stay one')
    empty = np.zeros((28, 28), bool); need(enumerate_sites(empty, 0, 2, 14)['selected_site_count'] == 0, 'Empty D')
    import torch
    banks = [torch.tensor([[1., 0.], [0., 1.], [1., 0.]], dtype=torch.float32) for _ in range(3)]
    raw = np.array([[1., 0.], [0., 1.]], np.float32)
    arrays, scalars = match_features(raw, banks, 0, (0, 0), (0, 2))
    need(scalars['nearest_reference_index'] == 0 and scalars['nearest_token_index'] == 0, 'Global stable tie')
    need(scalars['drop_reference_index'] == 0 and scalars['drop_token_index'] == 2, 'DROP retains same-reference alternative')
    need(scalars['fixed_r0_margin'] == scalars['dynamic_nontarget_margin'] == 0., 'FP64 scalar margins')
    need(arrays['per_reference_distances'].shape == (3, 2), 'All query/reference rows saved')
    return dict(status='PASS', model_forwards=0, scientific_images_opened=0,
                checks=['bilinear support', 'shape translation', 'deterministic order', 'global GT exclusion',
                        'two sites disjoint', 'original sources', 'exact reciprocal energy', 'outside bytes', 'zero/one site no fallback',
                        'stable global NN', 'same-reference DROP competitor', 'FP64 raw-cos margins', 'full query matching'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('bundle', 'observations', 'manifest', 'data-root', 'out', 'protocol', 'source-root', 'project-root',
                 'geometry', 'preflight', 'token-bundle', 'feature-manifest'):
        parser.add_argument('--'+name, type=Path)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test()))
    elif args.execute:
        required = ('bundle', 'out', 'protocol', 'source_root', 'project_root', 'geometry', 'preflight', 'token_bundle', 'feature_manifest')
        if not all(getattr(args, key) is not None for key in required):
            parser.error('--execute requires all frozen input paths and a new --out')
        execute(args)
    elif all(getattr(args, key) is not None for key in ('bundle', 'observations', 'manifest', 'data_root', 'out')):
        preflight(args)
    else:
        parser.error('Use --self-test or provide all input/output paths')
