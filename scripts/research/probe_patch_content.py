#!/usr/bin/env python3
"""CPU-only geometry preflight for fixed reciprocal two-site RGB edits.

D is the positive support of PIL F-mode BILINEAR resize(native GT, 448x448),
intersected with the already selected 14x14 query patch. N is an integer
translation of the identical D shape, within that patch and disjoint from
the GLOBAL projected GT support. Sort by (dy*dy+dx*dx, dy, dx); select the
first candidate, then the first disjoint from it. No fallback or scores.

Every edit reads original uint8 RGB: NN copies N to D, DD copies D to N,
ND swaps both simultaneously. GT is used to design this exposed-development
diagnostic; these are synthetic interventions, not verified clean images.
No encoder, training, model score, or scientific effectiveness is computed.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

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
    return dict(status='PASS', model_forwards=0, scientific_images_opened=0,
                checks=['bilinear support', 'shape translation', 'deterministic order', 'global GT exclusion',
                        'two sites disjoint', 'original sources', 'exact reciprocal energy', 'outside bytes', 'zero/one site no fallback'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('bundle', 'observations', 'manifest', 'data-root', 'out'):
        parser.add_argument('--'+name, type=Path)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test()))
    elif all(getattr(args, key) is not None for key in ('bundle', 'observations', 'manifest', 'data_root', 'out')):
        preflight(args)
    else:
        parser.error('Use --self-test or provide all input/output paths')
