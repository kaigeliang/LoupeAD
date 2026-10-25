#!/usr/bin/env python3
"""Prepare/export the COMPLETE crop6 test H cohort, never selected by alarms/GT.

Default --stage plan reads only sealed metadata (no RGB, features, torch or CUDA).
--stage preflight is CPU-only: authenticate inputs and materialize hashes of all
960 RGB x 4 conditions, plus 12 clean normal parity images. This is a separate,
explicit command; plan does not imply it has run.

Both future GPU stages require feature_export.authorization.gpu_export=true AND
--authorize-gpu-export. parity needs a pinned PREFLIGHT_PASS receipt; export also
needs a pinned PASS_PARITY receipt. No CPU encoder fallback or resume exists.
The parent protocol's feature_export object has schema, exporter_sha256,
authorization, sources.{crop6_protocol,manifest,inventory,geometry} {path,sha256},
normal_bundle {path,sha256}, cpu {threads,max_wall_seconds,min_free_disk_bytes},
and gpu_resources (null until separately authorized; same fields as the frozen
crop exporter). Paths in the protocol are relative to --repo-root, or absolute.
"""
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
import argparse
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import shutil
import sys
import time

import numpy as np

sys.dont_write_bytecode = True
SCHEMA = 'context-normal-feature-export-v1'
BUNDLE_SCHEMA = 'context-normal-H-bundle-v1'
HELPER_SHA = '3785c1b67c27e2ba0138172f519a2c3fe53f07250a8cb4170ddff34c32abfdb9'
GEOMETRY_SHA = '424aaf1250198e1cdac8374798fbc46240cba6ff2a64dc1b7a7722407c1a498f'
CLASSES = ('candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'pipe_fryum')
COUNTS = (200, 160, 150, 150, 150, 150)
CONDITIONS = ('clean', 'dim_070', 'bright_130', 'shift_12_m8')
SEEDS = (17, 29, 43)
SHAPE = (4, 32, 32, 384)
PARITY_ATOL = 2e-5


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def payload_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    return sha(path)


def valid_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def safe_relative(value):
    require(isinstance(value, str) and value != '', 'empty path')
    path = Path(value)
    require(not path.is_absolute() and '..' not in path.parts, 'unsafe relative path')
    return path


def pinned_path(root, record):
    require(set(record) == {'path', 'sha256'} and valid_sha(record['sha256']), 'invalid file pin')
    path = Path(record['path'])
    return path.resolve() if path.is_absolute() else (root / safe_relative(record['path'])).resolve()


def verify_file(path, expected):
    require(Path(path).is_file(), 'missing source: ' + str(path))
    require(sha(path) == expected, 'source hash mismatch: ' + str(path))


def source_file(root, relative, allowed):
    path = (root / safe_relative(relative)).resolve()
    require(any(path.is_relative_to(Path(parent).resolve()) for parent in allowed), 'source escapes allowed roots: ' + relative)
    return path


def frozen_helper():
    path = Path(__file__).with_name('export_crop_features.py')
    verify_file(path, HELPER_SHA)
    spec = importlib.util.spec_from_file_location('_context_normal_frozen_export', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    require('torch' not in sys.modules, 'CPU helper imported torch')
    return module


def validate_authorization(config, stage, explicit_gpu, shared_gpu):
    """Called before any source loading, weight loading, GPU query or encoder."""
    require(config['schema'] == SCHEMA, 'feature export schema mismatch')
    require(config['exporter_sha256'] == sha(__file__), 'exporter code pin mismatch')
    require(type(config['authorization']['gpu_export']) is bool, 'GPU authorization must be boolean')
    cpu = config['cpu']
    require(cpu['threads'] == 1 and type(cpu['threads']) is int, 'CPU thread cap must be one')
    require(isinstance(cpu['max_wall_seconds'], (int, float)) and
            math.isfinite(cpu['max_wall_seconds']) and cpu['max_wall_seconds'] > 0, 'CPU wall cap required')
    require(type(cpu['min_free_disk_bytes']) is int and cpu['min_free_disk_bytes'] >= 0, 'disk reserve required')
    if stage not in ('parity', 'export'):
        require(not explicit_gpu and not shared_gpu, 'GPU flags forbidden in CPU stages')
        return
    require(config['authorization']['gpu_export'] is True and explicit_gpu,
            'GPU export/parity is not authorized by BOTH protocol and explicit CLI flag')
    r = config['gpu_resources']
    require(isinstance(r, dict), 'future GPU resources are not frozen')
    require(isinstance(r['gpu_uuid'], str) and r['gpu_uuid'].startswith('GPU-') and ',' not in r['gpu_uuid'], 'exact GPU UUID required')
    require(type(r['batch_size']) is int and 1 <= r['batch_size'] <= 8, 'batch size must be 1..8')
    require(0 < r['max_memory_fraction'] <= .45, 'invalid GPU memory fraction')
    require(type(r['max_allocated_bytes']) is int and r['max_allocated_bytes'] > 0, 'GPU byte cap required')
    require(type(r['allow_shared_gpu']) is bool and r['allow_shared_gpu'] == shared_gpu, 'GPU sharing authorization mismatch')
    require(math.isfinite(r['stage_timeout_seconds'][stage]) and r['stage_timeout_seconds'][stage] > 0, 'GPU stage wall cap required')
    require(r.get('cpu_threads', 1) == 1, 'GPU stage must retain one CPU thread')


def budget():
    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(header, {'descr': '<f4', 'fortran_order': False, 'shape': SHAPE})
    payload = math.prod(SHAPE) * 4
    return dict(test_images=960, conditions=4, query_condition_arrays=3840,
                seeds_reusing_each_array=list(SEEDS), views_per_array=4, test_encoder_views=15360,
                parity_images=12, parity_encoder_views=48, total_future_encoder_views=15408,
                shape=list(SHAPE), dtype='float32', order='C', feature_payload_bytes_per_array=payload,
                feature_payload_bytes=3840 * payload, npy_header_bytes_per_array=header.tell(),
                npy_files_bytes=3840 * (payload + header.tell()),
                metadata_bytes='Measured after writing; not included in exact NPY budget',
                plan_encoder_forwards=0, preflight_encoder_forwards=0)


def cohort(manifest, original):
    """Only fixed ID lists: never records, labels, GT, masks, scores or witnesses."""
    require(tuple(manifest['class_order']) == CLASSES and tuple(manifest['conditions']) == CONDITIONS and
            tuple(manifest['seeds']) == SEEDS, 'frozen cohort axes changed')
    require(tuple(original['classes']) == CLASSES and tuple(original['conditions']) == CONDITIONS and
            tuple(original['seeds']) == SEEDS, 'crop6 protocol axes changed')
    rows, parity, seen = [], [], set()
    for cls, count in zip(CLASSES, COUNTS):
        group = manifest['classes'][cls]
        ids = group['test']
        fit, threshold = group['normal_fit'], group['normal_threshold']
        require(len(fit) == len(threshold) == 50 and len(set(fit + threshold)) == 100, 'normal membership changed')
        refs = {image for seed in SEEDS for image in group['references'][str(seed)]}
        require(len(ids) == count and len(set(ids)) == count and not set(ids) & (set(fit + threshold) | refs), 'test membership/budget/overlap')
        require(not seen & set(ids), 'duplicate cohort image across classes')
        seen.update(ids)
        for image in sorted(ids):
            safe_relative(image)
            require(image.startswith(cls + '/'), 'class/image identity mismatch')
            source_hash = original['input_files']['assets/rgb/' + image]
            require(valid_sha(source_hash), 'missing RGB source hash')
            for condition in CONDITIONS:
                rows.append(dict(image_id=image, class_name=cls, condition=condition,
                                 seeds=list(SEEDS), source_image_file_sha256=source_hash))
        for image in sorted(fit)[:2]:
            safe_relative(image)
            require(image.startswith(cls + '/') and '/Normal/' in image, 'invalid normal parity identity')
            parity.append(dict(image_id=image, class_name=cls, condition='clean',
                               source_image_file_sha256=original['input_files']['assets/rgb/' + image]))
    require(len(seen) == 960 and len(rows) == 3840 and len(parity) == 12, 'fixed export count changed')
    return rows, parity


def load_context(protocol_path, protocol_sha, repo_root, source_root):
    verify_file(protocol_path, protocol_sha)
    config = read(protocol_path)['feature_export']
    require(set(config['sources']) == {'crop6_protocol', 'manifest', 'inventory', 'geometry'}, 'unexpected/missing metadata input')
    paths, verified = {}, {}
    for name, record in config['sources'].items():
        paths[name] = pinned_path(repo_root, record)
        verify_file(paths[name], record['sha256'])
        verified[name] = record['sha256']
    require(verified['geometry'] == GEOMETRY_SHA, 'frozen crop6 geometry changed')
    original, manifest, inventory = (read(paths[k]) for k in ('crop6_protocol', 'manifest', 'inventory'))
    require(original['version'] == 'crop6-v1', 'wrong crop6 protocol')
    require(original['source_sha256']['geometry.py'] == verified['geometry'] and
            original['input_files']['assets/manifest.json'] == verified['manifest'], 'source/protocol binding mismatch')
    require(inventory['weight_sha256'] == original['input_files']['assets/weights/dinov2_vits14_pretrain.pth'], 'weight identity disagreement')
    normal_path = pinned_path(repo_root, config['normal_bundle'])  # Mandatory even for a plan; content deferred.
    allowed = [source_root.resolve()]
    for path in config.get('allowed_source_roots', []):
        require(Path(path).is_absolute(), 'allowed source roots must be absolute')
        allowed.append(Path(path).resolve())
    rows, parity = cohort(manifest, original)
    plan = dict(schema=SCHEMA, status='PLANNED_NOT_PREFLIGHT', protocol_sha256=protocol_sha,
                exporter_sha256=sha(__file__), frozen_export_helper_sha256=HELPER_SHA,
                source_binding_sha256=verified, source_root=str(source_root),
                normal_bundle=config['normal_bundle'], budget=budget(), images=rows, parity_images=parity,
                selection='All sealed test IDs x all four conditions, independent of GT, labels and HF alarms',
                test_rgb_or_feature_payload_read=False, normal_bundle_payload_read=False)
    return dict(config=config, paths=paths, original=original, manifest=manifest, inventory=inventory,
                normal_path=normal_path, source_root=source_root, allowed=allowed, plan=plan)


def geometry_module(context, helper):
    module = helper.load_geometry(context['paths']['geometry'])
    import cv2
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    require('torch' not in sys.modules, 'geometry unexpectedly imported torch')
    return module


def h_views(original_rgb, condition, geometry):
    """Frozen stress/boxes plus identical PIL crop/resize; only H is materialized."""
    from PIL import Image
    h, w = original_rgb.shape[:2]
    stressed = geometry.stress_rgb(original_rgb, condition)
    source = Image.fromarray(stressed)
    views = [np.asarray(source.crop(box).resize((448, 448), Image.Resampling.BILINEAR))
             for box in geometry.boxes(w, h)]
    require(len(views) == 4 and all(a.shape == (448, 448, 3) and a.dtype == np.uint8 for a in views), 'H views shape/dtype')
    record = dict(native_wh=[w, h], crop_order=['TL', 'TR', 'BL', 'BR'],
                  boxes_native_half_open=[list(b) for b in geometry.boxes(w, h)],
                  boxes_canvas_half_open=[list(b) for b in geometry.canvas_boxes(w, h)],
                  canvas_boxes=[list(b) for b in geometry.canvas_boxes(w, h)],
                  rotation_degrees=0, token_grid=[32, 32], patch_size=14,
                  source_rgb_payload_sha256=payload_sha(original_rgb),
                  transformed_rgb_payload_sha256=payload_sha(stressed),
                  view_payload_sha256=[payload_sha(a) for a in views])
    record['transform_recipe_sha256'] = digest({'geometry_source_sha256': GEOMETRY_SHA, 'condition': condition,
        'sequence': 'source RGB -> native stress_rgb -> native boxes -> PIL bilinear448; no rotation'})
    record['geometry_sha256'] = digest({k: record[k] for k in ('native_wh', 'crop_order', 'boxes_native_half_open',
                                                             'boxes_canvas_half_open', 'rotation_degrees', 'token_grid', 'patch_size')})
    return views, record


def read_rgb(context, image, expected):
    from PIL import Image
    path = source_file(context['source_root'], 'assets/rgb/' + image, context['allowed'])
    verify_file(path, expected)
    with Image.open(path) as source:
        array = np.asarray(source.convert('RGB'))
    require(array.dtype == np.uint8 and array.ndim == 3 and array.shape[2] == 3, 'invalid RGB decode')
    return array


def verify_encoder_sources(context):
    pins = {'assets/weights/dinov2_vits14_pretrain.pth': context['inventory']['weight_sha256']}
    pins.update({'assets/third_party/dinov2/' + path: value for path, value in context['inventory']['dinov2_source_sha256'].items()})
    require(pins.keys() >= {'assets/third_party/dinov2/dinov2/hub/backbones.py'}, 'encoder source inventory incomplete')
    for relative, expected in pins.items():
        verify_file(source_file(context['source_root'], relative, context['allowed']), expected)
    return pins


def normal_parity_assets(context, helper):
    """Reauthenticate selected existing H arrays and the original geometry/view seals."""
    bundle_path = context['normal_path']
    verify_file(bundle_path, context['config']['normal_bundle']['sha256'])
    bundle = read(bundle_path)
    require(bundle['schema'] == 'crop-feature-bundle-v1', 'wrong baseline bundle schema')
    bindings = bundle['source_binding_sha256']
    require(bindings['geometry.py'] == GEOMETRY_SHA and
            bindings['resources/manifest.json'] == context['config']['sources']['manifest']['sha256'] and
            bundle['weight_sha256'] == context['inventory']['weight_sha256'], 'normal baseline source binding mismatch')
    root, lineage = bundle_path.parent, bundle['lineage']
    pins = {'token_geometry.json': lineage['token_geometry_manifest_sha256'],
            'view_hashes_H.json': lineage['view_hash_manifest_sha256_by_branch']['H'],
            'recipe_H.json': lineage['preprocessing_recipe_sha256_by_branch']['H']}
    for rel, expected in pins.items():
        verify_file(source_file(root, rel, [root]), expected)
    geometry = {r['image_id']: r for r in read(root / 'token_geometry.json')['images']}
    views = {r['image_id']: r for r in read(root / 'view_hashes_H.json')}
    entries = {r['image_id']: r for r in bundle['images']}
    require(len(entries) == len(bundle['images']), 'duplicate baseline image identity')
    selected = {}
    for row in context['plan']['parity_images']:
        image = row['image_id']
        entry = entries[image]
        require(entry['role'] == 'normal_fit' and entry['condition'] == 'clean' and
                entry['class_name'] == row['class_name'] and
                entry['source_image_file_sha256'] == row['source_image_file_sha256'], 'parity normal identity mismatch')
        desc = entry['H']
        require(desc['shape'] == list(SHAPE) and desc['dtype'] == 'float32' and desc['order'] == 'C', 'baseline H descriptor mismatch')
        path = source_file(root, desc['path'], [root])
        verify_file(path, desc['sha256'])
        array = np.load(path, mmap_mode='r', allow_pickle=False)
        helper.validate_features(array, SHAPE)
        require(payload_sha(array) == desc['payload_sha256'] and path.stat().st_size == desc['bytes'], 'baseline H payload mismatch')
        selected[image] = dict(H=desc, geometry=geometry[image], views=views[image]['view_payload_sha256'])
        del array
    return selected, pins


def compare_baseline_geometry(observed, baseline):
    for field in ('native_wh', 'crop_order', 'boxes_native_half_open', 'boxes_canvas_half_open'):
        require(observed[field] == baseline['geometry'][field], 'normal parity geometry mismatch: ' + field)
    require(observed['view_payload_sha256'] == baseline['views'], 'normal parity view hash mismatch')


def cpu_preflight(context, helper, geometry, output):
    baseline, baseline_pins = normal_parity_assets(context, helper)
    encoder_pins = verify_encoder_sources(context)  # Hash only, never load weights.
    rows = []
    # Contiguous image blocks preserve all conditions while decoding each RGB once.
    for start in range(0, len(context['plan']['images']), 4):
        block = context['plan']['images'][start:start + 4]
        rgb = read_rgb(context, block[0]['image_id'], block[0]['source_image_file_sha256'])
        for row in block:
            _, coordinates = h_views(rgb, row['condition'], geometry)
            rows.append(dict(**row, **coordinates))
    parity_rows = []
    for row in context['plan']['parity_images']:
        rgb = read_rgb(context, row['image_id'], row['source_image_file_sha256'])
        _, coordinates = h_views(rgb, 'clean', geometry)
        compare_baseline_geometry(coordinates, baseline[row['image_id']])
        parity_rows.append(dict(**row, **coordinates, baseline_H=baseline[row['image_id']]['H']))
    require('torch' not in sys.modules, 'CPU preflight imported torch')
    result = dict(schema=SCHEMA, plan_sha256=digest(context['plan']),
                  protocol_sha256=context['plan']['protocol_sha256'], source_root=str(context['source_root']),
                  images=rows, parity_images=parity_rows, encoder_source_sha256=encoder_pins,
                  baseline_metadata_sha256=baseline_pins, normal_bundle=context['config']['normal_bundle'],
                  encoder_imported=False, new_encoder_forwards=0, GT_or_alarm_inputs_read=False)
    return write(output / 'preflight_manifest.json', result)


def checked_receipt(path, expected_sha, status, context):
    require(path is not None and valid_sha(expected_sha), 'pinned ' + status + ' receipt required')
    verify_file(path, expected_sha)
    receipt = read(path)
    require(receipt['status'] == status and receipt['protocol_sha256'] == context['plan']['protocol_sha256'] and
            receipt['plan_sha256'] == digest(context['plan']) and receipt['exporter_sha256'] == sha(__file__),
            status + ' receipt identity mismatch')
    return receipt


def reauthenticate_preflight(path, expected_sha, context, helper):
    receipt = checked_receipt(path, expected_sha, 'PREFLIGHT_PASS', context)
    manifest_path = path.parent / 'preflight_manifest.json'
    verify_file(manifest_path, receipt['preflight_manifest_sha256'])
    preflight = read(manifest_path)
    require(preflight['plan_sha256'] == digest(context['plan']), 'preflight manifest plan mismatch')
    fields = ('image_id', 'class_name', 'condition', 'seeds', 'source_image_file_sha256')
    require([{k: r[k] for k in fields} for r in preflight['images']] == context['plan']['images'], 'preflight cohort changed')
    parity_fields = ('image_id', 'class_name', 'condition', 'source_image_file_sha256')
    require([{k: r[k] for k in parity_fields} for r in preflight['parity_images']] == context['plan']['parity_images'], 'preflight parity cohort changed')
    require(verify_encoder_sources(context) == preflight['encoder_source_sha256'], 'encoder pins changed')
    baseline, baseline_pins = normal_parity_assets(context, helper)
    require(baseline_pins == preflight['baseline_metadata_sha256'], 'baseline metadata changed')
    for row in preflight['images'][::4] + preflight['parity_images']:
        verify_file(source_file(context['source_root'], 'assets/rgb/' + row['image_id'], context['allowed']), row['source_image_file_sha256'])
    for row in preflight['parity_images']:
        require(row['baseline_H'] == baseline[row['image_id']]['H'], 'baseline array descriptor changed')
        compare_baseline_geometry(row, baseline[row['image_id']])
    return preflight, receipt


def verify_view_record(context, row, geometry):
    rgb = read_rgb(context, row['image_id'], row['source_image_file_sha256'])
    views, observed = h_views(rgb, row['condition'], geometry)
    require(all(row[k] == value for k, value in observed.items()), 'RGB transform/view/geometry changed since CPU preflight')
    return views


def numerical_parity(context, preflight, helper, geometry, encoder):
    rows = []
    for row in preflight['parity_images']:
        views = verify_view_record(context, row, geometry)
        array = encoder.encode(views).reshape(SHAPE)
        helper.validate_features(array, SHAPE)
        path = source_file(context['normal_path'].parent, row['baseline_H']['path'], [context['normal_path'].parent])
        old = np.load(path, mmap_mode='r', allow_pickle=False)
        error = float(np.max(np.abs(array.astype(np.float64) - old)))
        require(error <= PARITY_ATOL, 'normal numerical parity failed: ' + row['image_id'])
        rows.append(dict(image_id=row['image_id'], class_name=row['class_name'], max_abs_error=error,
                         baseline_payload_sha256=row['baseline_H']['payload_sha256'], new_payload_sha256=payload_sha(array)))
    require(encoder.views == 48 and len(rows) == 12, 'parity encoder budget mismatch')
    return dict(status='PASS_PARITY', atol=PARITY_ATOL, rtol=0, images=rows, encoder_views=48)


def validate_parity_result(parity, preflight):
    require(parity['status'] == 'PASS_PARITY' and parity['atol'] == PARITY_ATOL and parity['rtol'] == 0 and
            parity['encoder_views'] == 48, 'invalid numerical parity settings')
    rows = parity['images']
    require([r['image_id'] for r in rows] == [r['image_id'] for r in preflight['parity_images']],
            'parity image identity/order mismatch')
    require(len(rows) == 12, 'parity count mismatch')
    for row, expected in zip(rows, preflight['parity_images']):
        require(row['class_name'] == expected['class_name'] and
                row['baseline_payload_sha256'] == expected['baseline_H']['payload_sha256'] and
                valid_sha(row['new_payload_sha256']) and math.isfinite(row['max_abs_error']) and
                0 <= row['max_abs_error'] <= PARITY_ATOL, 'invalid numerical parity image result')


def export_arrays(context, preflight, helper, geometry, encoder, output):
    entries = []
    for row in preflight['images']:
        views = verify_view_record(context, row, geometry)
        array = np.ascontiguousarray(encoder.encode(views).reshape(SHAPE), dtype=np.float32)
        name = digest([row['image_id'], row['condition']]) + '_H.npy'
        desc = helper.save_array(output, 'arrays/' + name, array, SHAPE)
        require(desc['bytes'] == budget()['npy_files_bytes'] // 3840, 'NPY budget mismatch')
        entries.append(dict(**row, H=desc, role='test'))
        with (output / 'completed_images.jsonl').open('a') as stream:
            stream.write(json.dumps(entries[-1], sort_keys=True) + '\n')
        print(json.dumps(dict(stage='export', arrays_completed=len(entries), encoder_views=encoder.views)), flush=True)
    require(len(entries) == 3840 and encoder.views == 15360, 'test export budget mismatch')
    bundle = dict(schema=BUNDLE_SCHEMA, images=entries, protocol_sha256=context['plan']['protocol_sha256'],
                  source_protocol_sha256=context['plan']['source_binding_sha256']['crop6_protocol'],
                  exporter_sha256=sha(__file__),
                  source_code_sha256={'exporter': sha(__file__), 'encoder_helper': HELPER_SHA, 'geometry': GEOMETRY_SHA},
                  source_binding_sha256=context['plan']['source_binding_sha256'],
                  weight_sha256=context['inventory']['weight_sha256'], budget=budget(),
                  lineage=dict(origin_kind='separately_authorized_new_encoding',
                               frozen_export_helper_sha256=HELPER_SHA, geometry_source_sha256=GEOMETRY_SHA,
                               runtime_versions=encoder.versions,
                               normal_bundle=context['config']['normal_bundle'],
                               sample_geometry='Token sampling coordinates; not transformer receptive-field boundaries',
                               feature_recipe='H only; native stress then four TL/TR/BL/BR crops; PIL bilinear448; no rotation; frozen exporter Encoder FP32 L2-normalized DINOv2 ViT-S/14',
                               seed_reuse=list(SEEDS)))
    return write(output / 'bundle.json', bundle)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('plan', 'preflight', 'parity', 'export'), default='plan')
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--protocol-sha256', required=True)
    parser.add_argument('--repo-root', type=Path, required=True)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preflight-receipt', type=Path)
    parser.add_argument('--preflight-receipt-sha256')
    parser.add_argument('--parity-receipt', type=Path)
    parser.add_argument('--parity-receipt-sha256')
    parser.add_argument('--authorize-gpu-export', action='store_true')
    parser.add_argument('--allow-shared-gpu', action='store_true')
    args = parser.parse_args(argv)
    started = time.monotonic()
    # Reject unauthorized GPU stages before dynamic imports, file output or weights.
    verify_file(args.protocol, args.protocol_sha256)
    config = read(args.protocol)['feature_export']
    validate_authorization(config, args.stage, args.authorize_gpu_export, args.allow_shared_gpu)
    helper = frozen_helper()
    context = load_context(args.protocol.resolve(), args.protocol_sha256,
                           args.repo_root.resolve(), args.source_root.resolve())
    output = args.output.resolve()
    forbidden = context['allowed'] + [context['normal_path'].parent]
    require(not any(output.is_relative_to(p) for p in forbidden), 'output must be outside immutable source/baseline roots')
    require(output.parent.is_dir() and not output.exists(), 'new output directory with existing parent required')
    output.mkdir()
    receipt = dict(schema=SCHEMA, stage=args.stage, status='STARTED',
                   protocol_sha256=args.protocol_sha256, exporter_sha256=sha(__file__),
                   plan_sha256=digest(context['plan']), new_encoder_forwards=0)
    encoder = None
    try:
        seconds = config['cpu']['max_wall_seconds'] if args.stage in ('plan', 'preflight') else config['gpu_resources']['stage_timeout_seconds'][args.stage]
        with helper.task_lock(args.protocol_sha256), helper.time_limit(seconds):
            reserve = config['cpu']['min_free_disk_bytes']
            if args.stage == 'export':
                reserve += budget()['npy_files_bytes'] + 512 * 1024**2
            require(shutil.disk_usage(output).free >= reserve, 'insufficient free disk/reserve')
            receipt['plan_file_sha256'] = write(output / 'plan.json', context['plan'])
            if args.stage == 'plan':
                receipt.update(status='PLAN_COMPLETE_NOT_PREFLIGHT', encoder_imported=False,
                               test_rgb_or_features_read=False, budget=budget())
            else:
                geometry = geometry_module(context, helper)
                if args.stage == 'preflight':
                    os.environ['CUDA_VISIBLE_DEVICES'] = ''
                    receipt['preflight_manifest_sha256'] = cpu_preflight(context, helper, geometry, output)
                    receipt.update(status='PREFLIGHT_PASS', encoder_imported=False)
                else:
                    preflight, pref_receipt = reauthenticate_preflight(args.preflight_receipt,
                        args.preflight_receipt_sha256, context, helper)
                    receipt['preflight_receipt_sha256'] = args.preflight_receipt_sha256
                    receipt['preflight_manifest_sha256'] = pref_receipt['preflight_manifest_sha256']
                    if args.stage == 'export':
                        prior = checked_receipt(args.parity_receipt, args.parity_receipt_sha256, 'PASS_PARITY', context)
                        require(prior['preflight_receipt_sha256'] == args.preflight_receipt_sha256 and
                                prior['preflight_manifest_sha256'] == pref_receipt['preflight_manifest_sha256'], 'parity/preflight binding mismatch')
                        parity_path = args.parity_receipt.parent / 'parity.json'
                        verify_file(parity_path, prior['parity_sha256'])
                        parity = read(parity_path)
                        validate_parity_result(parity, preflight)
                        receipt['parity_receipt_sha256'] = args.parity_receipt_sha256
                    execution = {'resources': config['gpu_resources'], 'required_runtime_versions': config.get('required_runtime_versions', {})}
                    encoder = helper.Encoder(execution, context['source_root'], args.allow_shared_gpu)
                    if args.stage == 'export':
                        require(isinstance(prior.get('runtime_versions'), dict) and
                                encoder.versions == prior['runtime_versions'],
                                'export runtime differs from the successful normal parity runtime')
                    if args.stage == 'parity':
                        receipt['parity_sha256'] = write(output / 'parity.json', numerical_parity(context, preflight, helper, geometry, encoder))
                        receipt['status'] = 'PASS_PARITY'
                    else:
                        receipt['bundle_sha256'] = export_arrays(context, preflight, helper, geometry, encoder, output)
                        receipt['status'] = 'EXPORT_COMPLETE'
                    receipt.update(new_encoder_forwards=encoder.views, runtime_versions=encoder.versions,
                                   gpu=encoder.snapshot, peak_gpu_allocated_bytes=encoder.torch.cuda.max_memory_allocated())
            receipt['wall_seconds'] = time.monotonic() - started
            write(output / 'receipt.json', receipt)
        print(json.dumps(dict(status=receipt['status'], receipt=str(output / 'receipt.json'))), flush=True)
        return 0
    except Exception as exc:
        receipt.update(status='FAILED', error_type=type(exc).__name__, error=str(exc),
                       wall_seconds=time.monotonic() - started, partial_output_preserved=True, automatic_retry=False)
        if encoder is not None:
            receipt['new_encoder_forwards'] = encoder.views
        write(output / 'failure.json', receipt)
        print(json.dumps(dict(status='FAILED', error=str(exc))), file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
