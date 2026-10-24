#!/usr/bin/env python3
"""Independent, CPU-only MVTec AD artifact/data review. Never imports preparer.

Reads the fixed original archive, all extracted files, and all PNG pixels.
Writes only the explicitly chosen NEW review JSON outside the project.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import platform
import sys
import tarfile
import time

from PIL import Image, __version__ as PILLOW_VERSION

OFFICIAL = {
    'bottle': (209, 20, 63), 'cable': (224, 58, 92),
    'capsule': (219, 23, 109), 'carpet': (280, 28, 89),
    'grid': (264, 21, 57), 'hazelnut': (391, 40, 70),
    'leather': (245, 32, 92), 'metal_nut': (220, 22, 93),
    'pill': (267, 26, 141), 'screw': (320, 41, 119),
    'tile': (230, 33, 84), 'toothbrush': (60, 12, 30),
    'transistor': (213, 60, 40), 'wood': (247, 19, 60),
    'zipper': (240, 32, 119),
}
ARCHIVE_SHA = 'cf4313b13603bec67abb49ca959488f7eedce2a9f7795ec54446c649ac98cd3d'
PROTOCOL_SHA = '35aac4a5b1ad350b3aa3dc95849d8b614f4ddb36f9dfcf327ef226cf9a6edf10'
MANIFEST_SHA = 'd4c22a566b3eb1a77a1ebb112138807f1d5186ca82a39b113de6fe45749d8929'
PREPARER_SHA = '02810ceb7788d95e3f6455dd5fab346e3ccf3135ca7e2dfe9c3a982570d08349'
ROLES = ('train', 'validation', 'calibration', 'test')


def need(value, message):
    if not value:
        raise ValueError(message)


def digest_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def path_checked(name):
    p = PurePosixPath(name)
    need(isinstance(name, str) and name and not p.is_absolute()
         and '..' not in name.split('/') and '\\' not in name
         and '\x00' not in name and ':' not in p.parts[0], 'Unsafe path')
    need(p.as_posix() == name, 'Noncanonical manifest path: ' + name)
    return p


def rank_paths(paths, class_name, seed, domain):
    def key(p):
        payload = (domain + '\0' + str(seed) + '\0' + class_name + '\0' + p).encode('utf-8')
        return hashlib.sha256(payload).hexdigest(), p
    return sorted(paths, key=key)


def progress(stage, **fields):
    print(json.dumps(dict(stage=stage, **fields)), file=sys.stderr, flush=True)


def inspect_file(item):
    name, path, expected, kind = item
    before = path.stat()
    raw = path.read_bytes()
    h = hashlib.sha256(raw).hexdigest()
    need(h == expected['sha256'], 'File SHA256 mismatch: ' + name)
    need(len(raw) == expected['bytes'], 'File size mismatch: ' + name)
    result = {'path': name, 'sha256': h, 'bytes': len(raw), 'kind': kind}
    if kind != 'ancillary':
        with Image.open(io.BytesIO(raw)) as im:
            need(im.format == 'PNG', 'Not PNG: ' + name)
            im.verify()
        with Image.open(io.BytesIO(raw)) as im:
            im.load()
            need(getattr(im, 'n_frames', 1) == 1, 'Multiple frames: ' + name)
            mode = 'L' if kind == 'mask' else 'RGB'
            pixels = im.convert(mode).tobytes()
            details = {'mode': im.mode, 'size_wh': list(im.size), 'format': im.format,
                       'decoded_mode': mode, 'decoded_sha256': hashlib.sha256(pixels).hexdigest()}
            for k, v in details.items():
                need(expected[k] == v, 'Decoded field mismatch ' + k + ': ' + name)
            if kind == 'mask':
                # Check all pixels, independently of preparer's getcolors implementation.
                hist = im.convert('L').histogram()
                values = [v for v, count in enumerate(hist) if count]
                need(values and set(values) <= {0, 255} and hist[255] > 0,
                     'Nonbinary/empty mask: ' + name)
                need(expected['binary_values'] == values and expected['positive_pixels'] == hist[255],
                     'Mask pixel-count mismatch: ' + name)
            result.update(details)
    after = path.stat()
    need((before.st_size, before.st_mtime_ns, before.st_ino) ==
         (after.st_size, after.st_mtime_ns, after.st_ino), 'File changed during read: ' + name)
    return result


def review(root, threads, report):
    data = root / 'data/mvtec_ad/raw'
    base = root / 'research/course/mvtec_ad_v1'
    paths = {'protocol': base / 'protocol.json', 'manifest': base / 'audit_run/manifest.json',
             'audit': base / 'audit_run/audit.json', 'checks': base / 'audit_run/checks.json',
             'preparer': root / 'scripts/mvtec_ad/prepare_dataset.py'}
    hashes = {k: digest_file(p) for k, p in paths.items()}
    p, m, a, checks = (json.loads(paths[k].read_text()) for k in ('protocol', 'manifest', 'audit', 'checks'))
    report['artifact_sha256'] = hashes
    need(hashes['protocol'] == PROTOCOL_SHA and hashes['manifest'] == MANIFEST_SHA
         and hashes['preparer'] == PREPARER_SHA, 'Frozen input/source identity mismatch')
    need(a['source_sha256'] == PREPARER_SHA and a['manifest_sha256'] == MANIFEST_SHA
         and a['protocol_sha256'] == PROTOCOL_SHA and a['checks_sha256'] == hashes['checks'],
         'Audit binding mismatch')
    need(m['protocol_sha256'] == PROTOCOL_SHA and m['archive_sha256'] == ARCHIVE_SHA,
         'Manifest binding mismatch')
    need(a['schema'] == 'mvtec_ad_integrity_audit_v1' and m['schema'] == 'mvtec_ad_manifest_v1'
         and checks['schema'] == 'mvtec_ad_checks_v1'
         and p['schema'] == 'mvtec-ad-course-data-protocol-v1', 'Schema mismatch')
    need(a['status'] == m['audit_status'] == checks['status'] == 'PASS'
         and a['fixture_only'] is False and m['fixture_only'] is False
         and not p.get('fixture_only', False), 'Not a formal successful data audit')
    expected_checks = {'protocol', 'archive_identity', 'safe_extraction_and_existing_bytes',
        'official_counts', 'normal_role_disjointness', 'nested_fit_references',
        'distinct_k8_seed_sets', 'image_and_mask_decode', 'binary_nonempty_masks',
        'image_mask_geometry', 'no_encoded_image_duplicates', 'no_decoded_image_duplicates',
        'input_identity_stable'}
    need(len(checks['checks']) == len(expected_checks)
         and {x['name'] for x in checks['checks']} == expected_checks
         and all(x['status'] == 'PASS' for x in checks['checks']), 'Missing/failed source checks')
    need(a['no_model_execution'] is True and a['no_threshold_selection'] is True,
         'Source audit has unexpected model scope')
    need(Path(a['data_root']) == data and Path(a['protocol_path']) == paths['protocol'], 'Root mismatch')
    need(p['dataset'] == 'mvtec_ad' and set(p['classes']) == set(OFFICIAL)
         and len(p['classes']) == 15 and set(m['classes']) == set(OFFICIAL), 'Class mismatch')
    need(p['partition_seed'] == 20261025 and p['calibration_per_class'] == 20
         and p['validation_per_class'] == 10 and p['shots'] == [1, 2, 4, 8]
         and p['seeds'] == [17, 29, 43] and p['archive_prefix'] == '', 'Frozen parameters mismatch')
    need(m['partition']['uses_test_contents_or_labels'] is False, 'Unexpected partition basis')
    expected = {c: dict(zip(('train_good', 'test_good', 'test_anomaly'), v)) for c, v in OFFICIAL.items()}
    need(p['expected_counts'] == expected, 'Official Table 1 count mismatch')
    need(a['image_count'] == 5354 and a['mask_count'] == 1258 and a['total_decoded_files'] == 6612,
         'Source totals mismatch')
    report['checks'].append({'name': 'frozen_artifact_source_protocol_bindings', 'status': 'PASS'})

    files, dirs = set(), []
    need(data.is_dir() and not data.is_symlink(), 'Invalid raw root')
    for q in data.rglob('*'):
        need(not q.is_symlink(), 'Symlink in raw data')
        if q.is_file():
            files.add(q.relative_to(data).as_posix())
        else:
            need(q.is_dir(), 'Special raw filesystem entry')
            dirs.append(q.relative_to(data).as_posix())
    need(len(files) == 6644, 'Raw regular-file count mismatch')
    records = {}
    for sample in m['samples']:
        name = sample['image']; parts = path_checked(name).parts
        need(name not in records and len(parts) == 4, 'Duplicate/invalid sample path')
        c, split, defect, filename = parts
        need(c in OFFICIAL and split in ('train', 'test') and filename.endswith('.png'), 'Sample layout mismatch')
        need(split != 'train' or defect == 'good', 'Anomaly in official train')
        label = int(defect != 'good')
        mask = None if not label else f'{c}/ground_truth/{defect}/{filename[:-4]}_mask.png'
        need(sample['class_name'] == c and sample['official_split'] == split
             and type(sample['label']) is int and sample['label'] == label and sample['mask'] == mask,
             'Sample label/split/mask mismatch: ' + name)
        need(sample['sample_id'] == hashlib.sha256(name.encode()).hexdigest()[:20], 'Sample ID mismatch')
        need(sample['role'] in ROLES and (sample['role'] == 'test') == (split == 'test'), 'Role/split mismatch')
        records[name] = sample
    need(len(records) == 5354 and len({x['sample_id'] for x in records.values()}) == 5354,
         'Sample/ID count mismatch')
    counts, role_totals = {}, Counter()
    for c, original in expected.items():
        normal = sorted(n for n in records if n.startswith(c + '/train/good/'))
        test = sorted(n for n in records if n.startswith(c + '/test/'))
        actual = {'train_good': len(normal), 'test_good': sum(records[n]['label'] == 0 for n in test),
                  'test_anomaly': sum(records[n]['label'] == 1 for n in test)}
        need(actual == original, 'Observed official count mismatch: ' + c)
        ranked = rank_paths(normal, c, 20261025, 'mvtec-ad-normal-partition-v1')
        independently_selected = {'calibration': sorted(ranked[:20]), 'validation': sorted(ranked[20:30]),
                                  'train': sorted(ranked[30:]), 'test': test}
        spec = m['classes'][c]
        all_roles = []
        for role, names in independently_selected.items():
            need(spec[role] == names, 'Independent partition mismatch: ' + c + '/' + role)
            need(all(records[n]['role'] == role for n in names), 'Sample/class role disagreement')
            role_totals[role] += len(names); all_roles.extend(names)
        need(len(set(all_roles)) == len(all_roles), 'Role intersection')
        need(set(spec['references']) == {'17', '29', '43'}, 'Reference seed mismatch')
        k8sets = []
        for seed in (17, 29, 43):
            ordered = rank_paths(independently_selected['train'], c, seed, 'mvtec-ad-reference-v1')
            refs = spec['references'][str(seed)]
            need(set(refs) == {'1', '2', '4', '8'}, 'Reference K mismatch')
            for k in (1, 2, 4, 8):
                need(refs[str(k)] == ordered[:k] and len(set(refs[str(k)])) == k,
                     'Ordered nested reference mismatch: ' + c + '/' + str(seed) + '/' + str(k))
                need(set(refs[str(k)]) <= set(independently_selected['train']), 'Reference leaks outside fit')
            k8sets.append(tuple(sorted(refs['8'])))
        need(len(set(k8sets)) == 3, 'Identical K8 reference seed sets')
        counts[c] = dict(actual, **{role: len(names) for role, names in independently_selected.items()})
    need(counts == m['counts'] == a['counts'], 'Declared role counts mismatch')
    need(dict(role_totals) == {'train': 3179, 'validation': 150, 'calibration': 300, 'test': 1725}, 'Role totals mismatch')
    report.update(per_class_counts=counts, role_totals=dict(role_totals), reference_sequences_checked=180)
    report['checks'].append({'name': 'independent_official_counts_roles_and_ordered_nested_references', 'status': 'PASS'})

    payloads, jobs = {}, []
    masks = set()
    for name, sample in records.items():
        payloads[name] = sample['image_audit']; jobs.append((name, data/name, payloads[name], 'image'))
        if sample['mask']:
            name2 = sample['mask']; path_checked(name2)
            need(name2 not in masks and sample['mask_audit'] is not None, 'Repeated/missing mask')
            masks.add(name2); payloads[name2] = sample['mask_audit']
            need(sample['mask_audit']['size_wh'] == sample['image_audit']['size_wh'], 'Mask geometry mismatch')
            jobs.append((name2, data/name2, payloads[name2], 'mask'))
        else:
            need(sample['mask_audit'] is None, 'Normal sample has mask audit')
    for item in m['ancillary_files']:
        name = item['path']; path_checked(name)
        need(name not in payloads and Path(name).suffix.lower() not in {'.png','.jpg','.jpeg','.bmp','.tif','.tiff','.webp'},
             'Repeated/image ancillary entry')
        payloads[name] = item; jobs.append((name, data/name, item, 'ancillary'))
    need(len(masks) == 1258 and len(m['ancillary_files']) == 32 and set(payloads) == files,
         'Raw file coverage or orphan/missing file mismatch')
    need(len(jobs) == 6644 and a['extraction']['file_count'] == 6644, 'Payload count mismatch')
    report['checks'].append({'name': 'all_raw_files_accounted_for_and_mask_bijection', 'status': 'PASS'})

    archive = Path(a['archive']['path'])
    need(archive.is_file() and archive.stat().st_size == 5264982680, 'Archive size mismatch')
    progress('archive_full_sha256')
    actual_archive_sha = digest_file(archive)
    need(actual_archive_sha == ARCHIVE_SHA == p['archive_sha256'] == a['archive']['sha256']
         == a['archive']['expected_sha256'], 'Independent archive hash mismatch')
    report['archive'] = {'path': str(archive), 'sha256': actual_archive_sha, 'bytes': archive.stat().st_size}
    progress('archive_member_payload_sha256')
    members, regular, total = 0, set(), 0
    # Sequential decompression independently binds every extracted payload to original archive bytes.
    with tarfile.open(archive, 'r|xz') as tar:
        seen = set()
        for member in tar:
            members += 1
            need(not member.name.startswith('/') and '..' not in member.name.split('/')
                 and '\\' not in member.name, 'Unsafe original archive member')
            name = PurePosixPath(member.name).as_posix()
            need(name not in seen, 'Repeated original archive member'); seen.add(name)
            need(member.isdir() or member.isfile(), 'Nonregular original archive payload')
            if member.isdir():
                continue
            need(name in payloads and name not in regular, 'Archive/extracted inventory mismatch')
            regular.add(name); total += member.size
            h = hashlib.sha256()
            with tar.extractfile(member) as f:
                for chunk in iter(lambda: f.read(1024*1024), b''):
                    h.update(chunk)
            need(member.size == payloads[name]['bytes'] and h.hexdigest() == payloads[name]['sha256'],
                 'Original archive payload mismatch: ' + name)
            if len(regular) % 1000 == 0:
                progress('archive_members', completed=len(regular), total=6644)
    need(regular == files and members == 6880 and total == 5271247124
         and a['extraction']['member_count'] == members
         and a['extraction']['uncompressed_file_bytes'] == total, 'Archive inventory total mismatch')
    report['archive'].update(member_count=members, payload_count=len(regular), uncompressed_bytes=total)
    report['checks'].append({'name': 'independent_full_archive_hash_and_every_member_payload_hash', 'status': 'PASS'})

    progress('raw_file_hash_and_png_decode', workers=threads)
    results = []
    with ThreadPoolExecutor(max_workers=threads) as pool:
        for i, result in enumerate(pool.map(inspect_file, jobs), 1):
            results.append(result)
            if i % 1000 == 0:
                progress('raw_files', completed=i, total=len(jobs))
    encoded, decoded = {}, {}
    modes, dimensions = Counter(), Counter()
    for r in results:
        if r['kind'] != 'image':
            continue
        key = (tuple(r['size_wh']), r['decoded_mode'], r['decoded_sha256'])
        need(r['sha256'] not in encoded, 'Duplicate encoded original image')
        need(key not in decoded, 'Duplicate decoded original image')
        encoded[r['sha256']] = r['path']; decoded[key] = r['path']
        modes[r['mode']] += 1; dimensions[str(r['size_wh'])] += 1
    report.update(image_count=len(records), mask_count=len(masks), decoded_png_count=6612,
                  regular_file_count=len(results), ancillary_count=32,
                  image_original_modes=dict(modes), image_dimensions=dict(dimensions),
                  duplicate_encoded_images=0, duplicate_decoded_images=0,
                  original_payloads_match_archive=True,
                  recomputed_file_inventory_sha256=hashlib.sha256(json.dumps(
                      sorted(results, key=lambda r:r['path']), sort_keys=True, separators=(',',':')).encode()).hexdigest())
    report['checks'].append({'name': 'all_files_rehashed_all_pngs_redecoded_mask_geometry_binary_nonempty_no_exact_leakage', 'status': 'PASS'})
    need(hashes == {k: digest_file(p) for k, p in paths.items()}, 'Audit/source artifacts changed during review')
    report['checks'].append({'name': 'artifact_source_identity_unchanged_through_review', 'status': 'PASS'})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--threads', type=int, default=4, choices=(1,2,3,4))
    args = ap.parse_args()
    root, out = args.root.resolve(), args.out.resolve()
    need(root not in out.parents and out != root, 'Review output must be outside repository')
    need(not out.exists(), 'Refusing to replace review result')
    start = time.monotonic()
    report = {'schema':'mvtec_ad_independent_data_review_v1', 'status':'FAIL', 'checks':[],
              'started_at_utc':datetime.now(timezone.utc).isoformat(), 'root':str(root),
              'reviewer_source_sha256':digest_file(__file__),
              'reviewed_preparer_commit':'d810f6699ddd19b4ce36c1c12f3509cd3e0ead68',
              'runtime':{'python':platform.python_version(),'pillow':PILLOW_VERSION,'threads':args.threads},
              'scope':'Independent CPU archive/file/data-role integrity review. No model, threshold, GPU, visualization or evaluation.',
              'limitations':['Exact duplicate exclusion does not prove absence of near duplicates or source-group dependence.',
                             'Data review PASS is not GPU execution authorization or method-effectiveness evidence.',
                             'No independent foundation pretraining contamination certification.']}
    try:
        review(root, args.threads, report)
        report['status'] = 'PASS'
    except Exception as e:
        report['error'] = {'type':type(e).__name__, 'message':str(e)}
    report['elapsed_seconds'] = time.monotonic()-start
    with out.open('x') as f:
        json.dump(report, f, indent=2, sort_keys=True, allow_nan=False); f.write('\n')
    print(json.dumps({'status':report['status'], 'out':str(out), 'review_sha256':digest_file(out),
                      'reviewer_source_sha256':report['reviewer_source_sha256'],
                      'elapsed_seconds':report['elapsed_seconds'], 'error':report.get('error')}), flush=True)
    return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
