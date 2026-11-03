#!/usr/bin/env python3
"""Sealed normal-only views for a paired-response necessity check.

This producer does not select pairs, compute detector scores, fit a model or
open anomaly images/masks. It saves four physically aligned token vectors for
18 deterministic views of each normal image. Evaluation is a separate consumer.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback

import numpy as np
from PIL import Image

CLASSES = ('candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'pipe_fryum')
SITES = ((10, 10), (10, 21), (21, 10), (21, 21))
PROBES = ('contrast', 'rotate')


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def array_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def sites(view):
    need(view in ('x', 'g'), 'Unknown base view')
    return list(SITES) if view == 'x' else [(31-x, y) for y, x in SITES]


def configuration():
    return dict(classes=list(CLASSES), image_side=448, grid=[32, 32], patch_side=14,
                source_sites_yx=[list(v) for v in SITES],
                view_sites_yx={v: [list(s) for s in sites(v)] for v in ('x', 'g')},
                global_view=dict(rotate_ccw_quarters=1, multiplier=0.8, offset=16.,
                                 arithmetic='float64', rounding='numpy.rint', dtype='uint8'),
                local_probes=dict(contrast=dict(multiplier=0.5, center='per-channel original patch mean in float64', rounding='numpy.rint'),
                                  rotate=dict(rotate_ccw_quarters=1)),
                selection='per class: train/label0/maskNone; sort by (sha256(image UTF-8), image); first8; first4 fit, last4 screen',
                views_per_image=18, feature_order='view, original physical source slot, raw final-layer feature channel')


def select_samples(course):
    all_samples = course['samples']
    need(len({s['image'] for s in all_samples}) == len(all_samples), 'Duplicate course image IDs')
    result = []
    for name in CLASSES:
        rows = [s for s in all_samples if s['class_name'] == name and s['role'] == 'train' and s['label'] == 0]
        rows.sort(key=lambda s: (hashlib.sha256(s['image'].encode()).hexdigest(), s['image']))
        need(len(rows) >= 8, 'Not enough normal train images: '+name)
        for i, item in enumerate(rows[:8]):
            image = item['image']
            need(item['mask'] is None and '/Normal/' in image and '/Anomaly/' not in image, 'Not a mask-free normal image')
            need(not Path(image).is_absolute() and '..' not in Path(image).parts, 'Unsafe relative image path')
            result.append(dict(key=hashlib.sha256(image.encode()).hexdigest()[:20], image=image,
                               class_name=name, source_role='train', role='fit' if i < 4 else 'screen',
                               normal_selection_rank=i, label=0, mask=None))
    need(len(result) == len({r['key'] for r in result}) == 48, 'Selection denominator')
    return result


def view_records(rgb):
    """Return immutable-original-derived views and exact pixel edit receipts."""
    need(rgb.shape == (448, 448, 3) and rgb.dtype == np.uint8, 'RGB448 schema')
    g = np.rint(0.8*np.rot90(rgb, 1).astype(np.float64)+16.).astype(np.uint8)
    g = np.ascontiguousarray(g)
    need(int(g.min()) >= 16 and int(g.max()) <= 220, 'Global-view range')
    bases = {'x': rgb, 'g': g}
    base_means = np.empty((2, 4, 3), np.float64)
    for vi, view in enumerate(('x', 'g')):
        for slot, (y, x) in enumerate(sites(view)):
            base_means[vi, slot] = bases[view][14*y:14*(y+1), 14*x:14*(x+1)].astype(np.float64).mean(axis=(0, 1))
    outputs = []

    def append(view, probe, slot, image, baseline, patch_box=None):
        delta = image.astype(np.int64)-baseline.astype(np.int64)
        changed = np.any(delta != 0, axis=2)
        outside = changed.copy()
        if patch_box is not None:
            y0, x0, y1, x1 = patch_box
            outside[y0:y1, x0:x1] = False
        need(not outside.any(), 'Pixels outside local patch changed')
        record = dict(index=len(outputs), view_id=view+'__base' if probe == 'none' else view+'__s'+str(slot)+'_'+probe,
                      view=view, probe=probe, slot=slot, rgb448_sha256=array_sha(image),
                      patch_yx_yx=patch_box, delta_squared_sum_uint8=int(np.sum(delta*delta, dtype=np.int64)),
                      changed_pixels=int(changed.sum()), outside_patch_exact=True,
                      rgb_min=int(image.min()), rgb_max=int(image.max()),
                      token_indices=[32*y+x for y, x in sites(view)])
        outputs.append((record, image))

    for view in ('x', 'g'):
        append(view, 'none', -1, bases[view], bases[view])
    for view in ('x', 'g'):
        base = bases[view]
        original_hash = array_sha(base)
        for slot, (y, x) in enumerate(sites(view)):
            box = [14*y, 14*x, 14*(y+1), 14*(x+1)]
            y0, x0, y1, x1 = box
            patch = base[y0:y1, x0:x1]
            for probe in PROBES:
                edit = base.copy()
                if probe == 'contrast':
                    values = patch.astype(np.float64)
                    replacement = np.rint(.5*values+.5*values.mean(axis=(0, 1), keepdims=True)).astype(np.uint8)
                else:
                    replacement = np.rot90(patch, 1)
                edit[y0:y1, x0:x1] = replacement
                append(view, probe, slot, edit, base, box)
        need(array_sha(base) == original_hash, 'A local probe mutated its source')
    need(len(outputs) == 18 and len({r['view_id'] for r, _ in outputs}) == 18, 'View order/count')
    return outputs, base_means


def normal_inputs(course_path, project_root):
    """Open only the deterministically selected normal RGB files."""
    material_path = project_root/'data/visa_course/materialization.json'
    materials = {r['path']: r for r in read(material_path)['files']}
    selected = select_samples(read(course_path))
    records, prepared = [], {}
    for item in selected:
        path = project_root/'data/visa_course/raw'/item['image']
        h = sha(path)
        need(h == materials[item['image']]['sha256'] and path.stat().st_size == materials[item['image']]['bytes'], 'Normal input differs from materialization')
        image = Image.open(path).convert('RGB')
        rgb = np.asarray(image.resize((448, 448), Image.Resampling.BILINEAR)).copy()
        views, means = view_records(rgb)
        record = dict(**item, image_sha256=h, image_bytes=path.stat().st_size, native_size_wh=list(image.size),
                      rgb448_sha256=array_sha(rgb), views=[r for r, _ in views], base_patch_rgb_mean=means.tolist())
        records.append(record)
        # Keep original RGB only; edits are regenerated immediately before encoding.
        prepared[item['key']] = rgb
    need(len({r['image_sha256'] for r in records}) == 48, 'Exact image duplicates across selected sources')
    manifest = dict(schema='paired_response_normal_manifest_v1', status='NORMAL_INPUTS_PREFLIGHT_COMPLETE',
                    course_manifest_sha256=sha(course_path), materialization_sha256=sha(material_path),
                    configuration=configuration(), counts=dict(source_images=48, fit_images=24, screen_images=24,
                                                              views_per_image=18, expected_views=864),
                    samples=records)
    return manifest, prepared


def protect_output(out, inputs):
    out = out.resolve()
    for path in inputs:
        path = path.resolve()
        need(out != path and out not in path.parents and path not in out.parents, 'Output overlaps protected input/source')
    need(not out.exists(), 'Refusing existing output directory')


def preflight(args):
    protect_output(args.out, [args.project_root, args.course_manifest.parent])
    args.out.mkdir(parents=True, exist_ok=False)
    try:
        manifest, _ = normal_inputs(args.course_manifest, args.project_root)
        save(args.out/'manifest.json', manifest)
        records = [r for sample in manifest['samples'] for r in sample['views']]
        result = dict(status='CPU_PREFLIGHT_COMPLETE', utc=datetime.now(timezone.utc).isoformat(),
                      producer_source_sha256=sha(__file__), manifest_sha256=sha(args.out/'manifest.json'),
                      course_manifest_sha256=manifest['course_manifest_sha256'], materialization_sha256=manifest['materialization_sha256'],
                      counts=manifest['counts'], normal_images_read=48, anomaly_images_read=0, masks_read=0,
                      model_forwards=0, training_updates=0, unique_input_hashes=48,
                      generated_view_count=len(records), all_outside_patch_exact=all(r['outside_patch_exact'] for r in records),
                      zero_energy_edited_views=sum(r['probe'] != 'none' and r['delta_squared_sum_uint8'] == 0 for r in records),
                      role_counts=dict(Counter(r['role'] for r in manifest['samples'])),
                      limitations=['Known same-source physical correspondence under rotation/photometry is a normal-only proxy.',
                                   'Train normal exposure is not a clean holdout; fit/screen identities are disjoint within this check.',
                                   'Fixed sites may be background; no foreground or model-score selection is performed.',
                                   'Synthetic local edits do not certify naturally normal or anomalous views.'])
        save(args.out/'preflight.json', result)
        print(json.dumps({k: result[k] for k in ('status', 'counts', 'zero_energy_edited_views', 'model_forwards')}))
    except Exception as error:
        save(args.out/'failure.json', dict(status='FAILED', exception=repr(error), traceback=traceback.format_exc()))
        raise


def execute(args):
    started = time.monotonic()
    p, m, pf = read(args.protocol), read(args.manifest), read(args.preflight)
    need(p['status'] == 'FROZEN_BEFORE_EXECUTION', 'Protocol not frozen')
    need(sha(__file__) == p['producer_source_sha256'] == pf['producer_source_sha256'], 'Producer source binding')
    need(p['numerical']['tf32'] is False, 'Unreviewed numerical backend')
    need(p['dataset']['classes'] == list(CLASSES) and p['views']['sites_yx'] == [list(v) for v in SITES], 'Protocol classes/sites differ')
    need(m['configuration'] == configuration(), 'View configuration differs')
    need(m['counts'] == pf['counts'] and all(p['counts'].get(k) == v for k, v in m['counts'].items()), 'Count contract differs')
    need(m['status'] == 'NORMAL_INPUTS_PREFLIGHT_COMPLETE' and pf['status'] == 'CPU_PREFLIGHT_COMPLETE' and pf['model_forwards'] == 0, 'Invalid CPU preflight')
    file_hashes = []

    def bind(role, path, expected):
        actual = sha(path)
        need(actual == expected, 'Source binding failed: '+role)
        file_hashes.append(dict(role=role, path=str(path), sha256=actual))

    bind('protocol', args.protocol, sha(args.protocol))
    bind('manifest', args.manifest, p['manifest_sha256'])
    bind('preflight', args.preflight, p['preflight_sha256'])
    need(pf['manifest_sha256'] == p['manifest_sha256'], 'Preflight manifest binding')
    paths = dict(course_manifest=args.source_root/'research/outputs/course_p1p2/manifest.json',
                 source_snapshots=args.source_root/'research/course/source_snapshots.json',
                 materialization=args.project_root/'data/visa_course/materialization.json',
                 weights=args.project_root/'weights/dinov2_vits14_pretrain.pth')
    for role, path in paths.items():
        bind(role, path, p[role+'_sha256'])
    need(m['course_manifest_sha256'] == p['course_manifest_sha256'] and m['materialization_sha256'] == p['materialization_sha256'], 'Manifest original input binding')
    for relative, expected in p['original_source_sha256'].items():
        bind('original_source:'+relative, args.project_root/relative, expected)
    for package, info in read(paths['source_snapshots']).items():
        if package in ('AnomalyDINO', 'dinov2'):
            for relative, expected in info['files'].items():
                if relative.endswith('.py'):
                    bind('third_party:'+package+'/'+relative, args.project_root/'third_party'/package/relative, expected)
    protect_output(args.out, [args.source_root, args.project_root, args.manifest.parent, args.preflight.parent, args.protocol.parent])
    args.out.mkdir(parents=True, exist_ok=False)
    forward_count, samples = 0, []
    torch, device = None, None

    def budget():
        need(time.monotonic()-started <= p['budget']['max_wall_seconds_per_stage'], 'Producer time cap')
        need(sum(f.stat().st_size for f in args.out.rglob('*') if f.is_file()) <= p['budget']['max_output_bytes_per_stage'], 'Producer output cap')
        if torch is not None:
            need(torch.cuda.max_memory_allocated(device) <= p['budget']['max_gpu_bytes'], 'Producer GPU cap')
        need(forward_count <= p['budget']['producer_max_forward_images'], 'Producer forward cap')

    try:
        rebuilt, prepared = normal_inputs(paths['course_manifest'], args.project_root)
        need(rebuilt == m, 'Normal selection, inputs or view recipes changed after preflight')
        inputs = [dict(image=s['image'], image_path=str(args.project_root/'data/visa_course/raw'/s['image']),
                       image_sha256=s['image_sha256'], image_bytes=s['image_bytes'], role=s['role']) for s in m['samples']]
        save(args.out/'input_hashes.json', dict(files=file_hashes, normal_images=inputs, anomaly_images_read=0, masks_read=0))
        budget()
        os.environ['XFORMERS_DISABLED'] = '1'; os.environ['PYTHONDONTWRITEBYTECODE'] = '1'; sys.dont_write_bytecode = True
        import torch as tm
        from torchvision.transforms import functional as TF
        import PIL
        torch, device = tm, tm.device(args.device)
        need(str(device) == 'cuda:0' and torch.cuda.is_available(), 'Declared CUDA backend required')
        torch.set_num_threads(6); torch.manual_seed(17); np.random.seed(17)
        torch.set_float32_matmul_precision('highest'); torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False; torch.backends.cudnn.benchmark = False
        torch.cuda.set_per_process_memory_fraction(min(1., p['budget']['max_gpu_bytes']/torch.cuda.get_device_properties(device).total_memory), device)
        torch.cuda.reset_peak_memory_stats(device)
        sys.path[:0] = [str(args.project_root/'scripts/p1'), str(args.project_root/'third_party/dinov2'), str(args.project_root/'third_party/AnomalyDINO')]
        from run_diagnostic import load_frozen_model
        wrapper = load_frozen_model(str(device), {'smaller_edge': 448})
        (args.out/'features').mkdir()
        with torch.inference_mode():
            for sample in m['samples']:
                views, means = view_records(prepared[sample['key']])
                need([r for r, _ in views] == sample['views'] and means.tolist() == sample['base_patch_rgb_mean'], 'Prepared view mismatch')
                vectors = np.empty((18, 4, 384), np.float32)
                for record, rgb in views:
                    budget(); need(forward_count < p['budget']['producer_max_forward_images'], 'No remaining forward budget')
                    tensor = TF.normalize(TF.to_tensor(rgb), (.485, .456, .406), (.229, .224, .225))
                    forward_count += 1
                    full = wrapper.extract_features(tensor)
                    need(full.shape == (1024, 384) and full.dtype == np.float32 and np.isfinite(full).all(), 'Encoder schema differs')
                    vectors[record['index']] = full[record['token_indices']]
                file = args.out/'features'/(sample['key']+'.npz')
                np.savez_compressed(file, features=vectors, base_patch_rgb_mean=means,
                                    source_sites_yx=np.asarray(SITES, np.int64),
                                    view_token_indices=np.asarray([v['token_indices'] for v in sample['views']], np.int64))
                samples.append(dict(key=sample['key'], image=sample['image'], class_name=sample['class_name'], role=sample['role'],
                                    image_sha256=sample['image_sha256'], npz=str(file.relative_to(args.out)), npz_sha256=sha(file),
                                    features_sha256=array_sha(vectors), views=sample['views']))
                save(args.out/('progress_'+str(len(samples)).zfill(2)+'.json'), dict(completed_images=len(samples), forward_images=forward_count,
                                                                                elapsed_seconds=time.monotonic()-started))
                budget()
        need(forward_count == m['counts']['expected_views'] == 864 and len(samples) == 48, 'Incomplete image/view production')
        result = dict(status='PASS', utc=datetime.now(timezone.utc).isoformat(), producer_source_sha256=sha(__file__),
                      protocol_sha256=sha(args.protocol), manifest_sha256=sha(args.manifest), preflight_sha256=sha(args.preflight),
                      input_hashes_sha256=sha(args.out/'input_hashes.json'), configuration=configuration(), counts=m['counts'],
                      samples=samples, forward_images=forward_count, normal_images_read=48, anomaly_images_read=0, masks_read=0,
                      training_updates=0, pair_labels_created=0, scoring_or_threshold_fit=False,
                      elapsed_seconds=time.monotonic()-started, gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                      versions=dict(python=platform.python_version(), numpy=np.__version__, pillow=PIL.__version__, torch=torch.__version__, cuda=torch.version.cuda),
                      feature_semantics='Raw FP32 final-layer vectors; four source physical slots retained for every view; no normalization/readout applied here.',
                      limitations=pf['limitations'])
        budget()
        need(sum(f.stat().st_size for f in args.out.rglob('*') if f.is_file())+len(json.dumps(result, indent=2).encode())+1 <= p['budget']['max_output_bytes_per_stage'], 'Bundle would exceed output cap')
        save(args.out/'bundle.json', result)
        print(json.dumps({k: result[k] for k in ('status', 'forward_images', 'elapsed_seconds', 'gpu_peak_allocated_bytes')}))
    except Exception as error:
        save(args.out/'failure.json', dict(status='FAILED', producer_source_sha256=sha(__file__), protocol_sha256=sha(args.protocol),
                                          attempted_forward_images=forward_count, completed_images=len(samples), exception=repr(error), traceback=traceback.format_exc()))
        raise


def self_test():
    rng = np.random.default_rng(17)
    rgb = rng.integers(0, 256, (448, 448, 3), dtype=np.uint8)
    original = rgb.copy(); outputs, means = view_records(rgb)
    need(np.array_equal(rgb, original), 'Source mutation')
    need(len(outputs) == 18 and means.shape == (2, 4, 3), 'View/mean schema')
    g = outputs[1][1]
    for slot, ((y, x), (gy, gx)) in enumerate(zip(SITES, sites('g'))):
        patch = rgb[14*y:14*(y+1), 14*x:14*(x+1)]
        transformed = np.rint(.8*np.rot90(patch, 1).astype(np.float64)+16).astype(np.uint8)
        need(np.array_equal(g[14*gy:14*(gy+1), 14*gx:14*(gx+1)], transformed), 'Physical slot rotation')
        need(np.array_equal(means[1, slot], transformed.mean(axis=(0, 1))), 'RGB mean slot order')
    for record, image in outputs:
        need(record['rgb448_sha256'] == array_sha(image), 'View RGB hash')
        if record['probe'] != 'none':
            need(record['changed_pixels'] <= 196 and record['delta_squared_sum_uint8'] > 0, 'Local edit footprint')
    flat = np.full((448, 448, 3), 87, np.uint8)
    constant_views, _ = view_records(flat)
    need(all(r['delta_squared_sum_uint8'] == 0 for r, _ in constant_views), 'Flat patch zero-response receipt')
    synthetic = dict(samples=[dict(image=c+'/Normal/'+str(i), class_name=c, role='train', label=0, mask=None)
                             for c in CLASSES for i in range(12)])
    chosen = select_samples(synthetic)
    need(Counter(s['role'] for s in chosen) == dict(fit=24, screen=24), 'Role counts')
    need(not {s['image'] for s in chosen if s['role'] == 'fit'} & {s['image'] for s in chosen if s['role'] == 'screen'}, 'Source split overlap')
    need(chosen == select_samples(dict(samples=list(reversed(synthetic['samples'])))), 'Input-order dependent selection')
    return dict(status='PASS', scientific_images_opened=0, model_forwards=0,
                checks=['source immutability', '18 view order', 'four-slot physical rotation', 'base RGB means',
                        'outside-patch equality', 'exact edit energy', 'view hashes', 'zero-energy retained',
                        'normal source selection', '24/24 source split', 'selection independent of manifest order'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('course-manifest', 'project-root', 'out', 'protocol', 'source-root', 'manifest', 'preflight'):
        parser.add_argument('--'+name, type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test()))
    elif args.execute:
        need(all(getattr(args, k) is not None for k in ('project_root', 'out', 'protocol', 'source_root', 'manifest', 'preflight')), 'Missing execute inputs')
        execute(args)
    else:
        need(all(getattr(args, k) is not None for k in ('course_manifest', 'project_root', 'out')), 'Missing CPU preflight inputs')
        preflight(args)
