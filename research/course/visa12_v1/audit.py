"""CPU-only VisA archive audit and deterministic protocol manifest preparation.

No extraction, model import, training, metric computation, or existing-file writes.
Requires Pillow and NumPy. Exit 0 means integrity checks passed; protocol approval
and complete materialization remain separate gates. Failed runs retain audit.json.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import platform
import random
import subprocess
import sys
import tarfile
import time

import numpy as np
from PIL import Image, __version__ as pillow_version


OLD_CLASSES = ('candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'pipe_fryum')
NEW_CLASSES = ('macaroni1', 'macaroni2', 'pcb1', 'pcb2', 'pcb3', 'pcb4')
CLASSES = OLD_CLASSES + NEW_CLASSES
ARCHIVE_SHA256 = '2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362'
ROLES = ('train', 'validation', 'calibration', 'test')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def key(path):
    return hashlib.sha256(path.encode('utf-8')).hexdigest()[:20]


def safe_path(path):
    p = PurePosixPath(path)
    if not path or p.is_absolute() or '..' in p.parts or '\\' in path or str(p) != path:
        raise ValueError(f'Unsafe or noncanonical dataset path: {path!r}')
    return path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def freeze(rows, old, pilot, protocol):
    """Preserve old class specs exactly; extend the original freeze algorithm."""
    require(protocol['classes'] == list(CLASSES), 'Protocol class order differs')
    require(protocol['seeds'] == [17, 29, 43] and protocol['shots'] == [1, 2, 4, 8],
            'Unapproved seed/shot change')
    require(protocol['normal_calibration_per_class'] == 100 and
            protocol['normal_validation_per_class'] == 64, 'Unapproved normal budget change')
    require(set(old['classes']) == set(OLD_CLASSES), 'Old manifest does not contain exactly six classes')
    by_image = {}
    for row in rows:
        image = safe_path(row['image'])
        require(image not in by_image, f'Duplicate split CSV image: {image}')
        require(row['object'] in CLASSES and image.split('/')[0] == row['object'],
                f'Class/path mismatch: {image}')
        require(row['split'] in ('train', 'test'), f'Unknown split: {image}')
        require(row['label'] in ('normal', 'anomaly'), f'Unknown label: {image}')
        require(row['split'] != 'train' or row['label'] == 'normal', f'Abnormal official train: {image}')
        if row['label'] == 'normal':
            require(not row['mask'], f'Normal image unexpectedly has mask: {image}')
        else:
            mask = safe_path(row['mask'])
            expected = PurePosixPath(image.replace('/Images/', '/Masks/')).with_suffix('.png')
            require(mask == str(expected), f'Unexpected image/mask mapping: {image} -> {mask}')
        expected_label_dir = 'Normal' if row['label'] == 'normal' else 'Anomaly'
        require(f'/Data/Images/{expected_label_dir}/' in image, f'Label/path mismatch: {image}')
        by_image[image] = row
    require(set(r['object'] for r in rows) == set(CLASSES), 'CSV class inventory differs')
    pilot_by_image = {}
    for s in pilot['samples']:
        require(s['image'] in by_image, f'Historical pilot ID missing in official CSV: {s["image"]}')
        require(s['image'] not in pilot_by_image, f'Duplicate historical pilot ID: {s["image"]}')
        row = by_image[s['image']]
        require(s['class_name'] == row['object'] and s['label'] == row['label'] and
                s['official_split'] == row['split'] and (s.get('mask') or None) == (row['mask'] or None),
                f'Historical pilot metadata mismatch: {s["image"]}')
        pilot_by_image[s['image']] = s
    specs = copy.deepcopy(old['classes'])
    for cls in NEW_CLASSES:
        train = sorted(r['image'] for r in rows if r['object'] == cls and r['split'] == 'train')
        require(len(train) >= 100 + 64 + 8, f'Insufficient official training normals: {cls} {len(train)}')
        random.Random(f'course-p1p2-v1/{cls}/partition17').shuffle(train)
        historical = pilot['classes'].get(cls, {}).get('calibration', [])
        require(len(historical) <= 100 and len(set(historical)) == len(historical),
                f'Invalid historical calibration budget: {cls}')
        require(set(historical) <= set(train), f'Historical calibration outside official train: {cls}')
        calibration = historical + [x for x in train if x not in historical][:100-len(historical)]
        rest = [x for x in train if x not in calibration]
        validation, fit = rest[:64], sorted(rest[64:])
        refs = {}
        for seed in protocol['seeds']:
            ordered = fit.copy()
            random.Random(f'course-p1p2-v1/{cls}/{seed}').shuffle(ordered)
            refs[str(seed)] = {str(k): ordered[:k] for k in protocol['shots']}
        specs[cls] = dict(train=fit, validation=validation, calibration=calibration,
                          references=refs, test=[r['image'] for r in rows
                                                if r['object'] == cls and r['split'] == 'test'])
    samples, p3, separation = [], {}, {}
    old_samples = {s['image']: s for s in old['samples']}
    for cls, spec in specs.items():
        assigned = []
        for role in ROLES:
            require(len(spec[role]) == len(set(spec[role])), f'Duplicate role IDs: {cls}/{role}')
            for path in spec[role]:
                row = by_image[path]
                require(row['object'] == cls, f'Wrong class in manifest: {path}')
                require(row['split'] == ('test' if role == 'test' else 'train'),
                        f'Official split leakage: {path}')
                prior = pilot_by_image.get(path, {}).get('role')
                sample = dict(image=path, class_name=cls, role=role,
                              label=int(row['label'] == 'anomaly'), mask=row['mask'] or None,
                              prior_role=prior)
                if cls in OLD_CLASSES:
                    require(sample == old_samples.get(path), f'Old six sample changed: {path}')
                sample.update(sample_id=key(path), official_split=row['split'],
                              exposure='old_six_development' if cls in OLD_CLASSES else
                              ('historical_pilot_' + prior if prior else 'exposure_not_established'))
                samples.append(sample)
            assigned.extend(spec[role])
        require(len(set(assigned)) == len(assigned), f'Cross-role path overlap: {cls}')
        require(set(assigned) == {r['image'] for r in rows if r['object'] == cls},
                f'Incomplete or extra class assignment: {cls}')
        require(len(spec['calibration']) == 100 and len(spec['validation']) == 64,
                f'Wrong held-out normal count: {cls}')
        require(len(spec['train']) >= 8, f'Insufficient reference pool: {cls}')
        require(set(spec['references']) == {'17', '29', '43'}, f'Wrong reference seeds: {cls}')
        for seed, shots in spec['references'].items():
            require(set(shots) == {'1', '2', '4', '8'}, f'Wrong reference shots: {cls}/{seed}')
            for k, paths in shots.items():
                require(len(paths) == int(k) and len(set(paths)) == len(paths), f'Wrong reference count: {cls}')
                require(paths == shots['8'][:int(k)], f'Non-nested references: {cls}/{seed}')
                require(set(paths) <= set(spec['train']), f'Reference outside fit training: {cls}')
        ordered = sorted(spec['calibration'], key=lambda x: hashlib.sha256(('p3-readout-v1|' + x).encode()).hexdigest())
        p3[cls] = dict(normal_fit=ordered[:50], normal_threshold=ordered[50:])
        ref_union = set(x for shots in spec['references'].values() for x in shots['8'])
        separation[cls] = dict(disjoint_primary_roles=True, references_subset_of_train=True,
                               unique_references_all_seeds_k8=len(ref_union),
                               reference_train_overlap_intentional=len(ref_union),
                               p3_fit_threshold_disjoint=True, p3_union_is_calibration=True,
                               normal_train_available=len(spec['train'])+164,
                               normal_train_required_minimum=172)
    require(len({s['sample_id'] for s in samples}) == len(samples), 'Truncated sample ID hash collision')
    return dict(classes=specs, samples=samples, counts={c: {r: len(specs[c][r]) for r in ROLES} for c in CLASSES},
                p3_normal_split=p3), separation


class DigestReader:
    """Hash every archive byte during a single sequential tar scan."""
    def __init__(self, stream):
        self.stream, self.digest, self.bytes = stream, hashlib.sha256(), 0

    def read(self, n=-1):
        block = self.stream.read(n)
        self.digest.update(block)
        self.bytes += len(block)
        return block


def decode_asset(payload, is_mask):
    result = dict(sha256=hashlib.sha256(payload).hexdigest(), bytes=len(payload))
    # Pillow truncation tolerance is intentionally not enabled.
    with Image.open(io.BytesIO(payload)) as im:
        im.load()
        result.update(size_wh=list(im.size), mode=im.mode, format=im.format)
        converted = im.convert('L' if is_mask else 'RGB')
        array = np.asarray(converted)
        shape = 'x'.join(map(str, array.shape)).encode() + b'|'
        result['decoded_sha256'] = hashlib.sha256(shape + array.tobytes()).hexdigest()
        if is_mask:
            result['unique_values_l'] = np.unique(array).tolist()
            result['positive_pixels'] = int(np.count_nonzero(array > 0))
            result['binary_rule'] = 'Pillow convert(L) > 0 (same as course evaluator)'
    return result


def scan_archive(args, manifest, audit):
    images = {s['image']: s for s in manifest['samples']}
    masks = {s['mask']: s for s in manifest['samples'] if s['mask']}
    require(len(masks) == sum(bool(s['mask']) for s in manifest['samples']), 'Mask shared by multiple sample IDs')
    wanted = set(images) | set(masks)
    found, meta = set(), {}
    inventory = Counter()
    unexpected = []
    root = args.existing_root.resolve()
    archive_started = time.perf_counter()
    before = args.archive.stat()
    with args.archive.open('rb') as stream:
        reader = DigestReader(stream)
        with tarfile.open(fileobj=reader, mode='r|*') as tar:
            for member in tar:
                name = member.name[2:] if member.name.startswith('./') else member.name
                inventory['members'] += 1
                if member.isfile():
                    inventory['regular_files'] += 1
                    inventory['regular_file_bytes'] += member.size
                if name not in wanted:
                    if member.isfile() and ('/Data/Images/' in name or '/Data/Masks/' in name):
                        unexpected.append(name)
                    continue
                safe_path(name)
                if name in found:
                    audit['errors'].append(dict(kind='duplicate_archive_path', path=name))
                    continue
                found.add(name)
                if not member.isfile():
                    audit['errors'].append(dict(kind='not_regular_file', path=name))
                    continue
                try:
                    with tar.extractfile(member) as f:
                        payload = f.read()
                    require(len(payload) == member.size, f'Truncated archive member: {name}')
                    info = decode_asset(payload, name in masks)
                    disk = root / name
                    require(disk.resolve().is_relative_to(root), f'Existing-root symlink escapes root: {name}')
                    if disk.exists():
                        require(disk.is_file(), f'Existing path is not regular file: {name}')
                        info['existing_root_status'] = 'sha256_match' if sha(disk) == info['sha256'] else 'sha256_mismatch'
                        if info['existing_root_status'] == 'sha256_mismatch':
                            audit['errors'].append(dict(kind='existing_file_hash_mismatch', path=name))
                    else:
                        info['existing_root_status'] = 'not_materialized'
                    meta[name] = info
                except Exception as exc:
                    audit['errors'].append(dict(kind='asset_decode_or_read_error', path=name,
                                                detail=f'{type(exc).__name__}: {exc}'))
                if len(found) % 500 == 0:
                    print(json.dumps(dict(stage='archive_cpu_audit', assets_seen=len(found),
                                          expected=len(wanted), elapsed_seconds=round(time.perf_counter()-archive_started, 1))), flush=True)
        # tarfile can stop at the first end-of-archive block. Include all trailing bytes.
        while reader.read(4 * 1024 * 1024):
            pass
        audit['archive'] = dict(path=str(args.archive), sha256=reader.digest.hexdigest(),
                                bytes=reader.bytes, expected_sha256=args.expected_archive_sha256,
                                inventory=dict(inventory), expected_assets=len(wanted),
                                seen_assets=len(found), decoded_assets=len(meta),
                                missing_paths=sorted(wanted-found), unlisted_image_or_mask_paths=unexpected,
                                elapsed_seconds=round(time.perf_counter()-archive_started, 3))
    after = args.archive.stat()
    audit['archive']['stable_stat_during_read'] = (
        (before.st_size, before.st_mtime_ns, before.st_ino) ==
        (after.st_size, after.st_mtime_ns, after.st_ino))
    if not audit['archive']['stable_stat_during_read']:
        audit['errors'].append(dict(kind='archive_changed_during_read'))
    if reader.digest.hexdigest() != args.expected_archive_sha256:
        audit['errors'].append(dict(kind='archive_sha256_mismatch'))
    if wanted-found:
        audit['errors'].append(dict(kind='missing_archive_assets', count=len(wanted-found)))
    if unexpected:
        audit['errors'].append(dict(kind='unlisted_archive_images_or_masks', count=len(unexpected)))
    for sample in manifest['samples']:
        image = meta.get(sample['image'])
        sample['image_audit'] = image
        sample['mask_audit'] = meta.get(sample['mask']) if sample['mask'] else None
        if sample['mask'] and sample['mask_audit'] and image:
            mask = sample['mask_audit']
            if mask['size_wh'] != image['size_wh']:
                audit['errors'].append(dict(kind='mask_image_size_mismatch', path=sample['image']))
            if mask['positive_pixels'] == 0:
                audit['errors'].append(dict(kind='anomaly_mask_empty', path=sample['image']))
    audit['materialization'] = {
        c: dict(Counter(meta[x]['existing_root_status'] for x in wanted
                        if x.startswith(c + '/') and x in meta)) for c in CLASSES}
    audit['decoded_asset_bytes'] = sum(m['bytes'] for m in meta.values())
    audit['required_materialization_bytes'] = sum(m['bytes'] for m in meta.values()
                                                  if m['existing_root_status'] == 'not_materialized')
    return meta


def summarize(manifest, pilot, audit):
    samples = manifest['samples']
    audit['per_class'] = {}
    for cls in CLASSES:
        selected = [s for s in samples if s['class_name'] == cls]
        audit['per_class'][cls] = dict(
            official_split_label=dict(Counter(f'{s["official_split"]}/{s["label"]}' for s in selected)),
            protocol_role_counts=manifest['counts'][cls],
            image_bytes=sum((s['image_audit'] or {}).get('bytes', 0) for s in selected),
            mask_bytes=sum((s['mask_audit'] or {}).get('bytes', 0) for s in selected),
            image_sizes_wh=dict(Counter('x'.join(map(str,s['image_audit']['size_wh'])) for s in selected if s['image_audit'])),
            mask_unique_values_l=sorted({v for s in selected if s['mask_audit'] for v in s['mask_audit']['unique_values_l']}))
    duplicates = {}
    p3_role = {x: role for spec in manifest['p3_normal_split'].values()
               for role, paths in spec.items() for x in paths}
    for field in ('sha256', 'decoded_sha256'):
        buckets = defaultdict(list)
        for s in samples:
            if s['image_audit']:
                buckets[s['image_audit'][field]].append(s)
        groups = []
        for digest, block in buckets.items():
            if len(block) < 2:
                continue
            group = dict(hash=digest, images=[s['image'] for s in block],
                         roles=sorted({s['role'] for s in block}),
                         p3_roles=sorted({p3_role.get(s['image'], s['role']) for s in block}),
                         official_splits=sorted({s['official_split'] for s in block}),
                         classes=sorted({s['class_name'] for s in block}))
            groups.append(group)
            if len(group['roles']) > 1:
                audit['errors'].append(dict(kind='cross_role_content_duplicate', hash_type=field,
                                            hash=digest, images=group['images']))
            if len(group['p3_roles']) > 1:
                audit['errors'].append(dict(kind='p3_cross_role_content_duplicate', hash_type=field,
                                            hash=digest, images=group['images']))
        duplicates[field] = groups
    audit['image_duplicate_groups'] = duplicates
    # Identical mask shapes across distinct images are logged, not called image leakage.
    mask_buckets = defaultdict(list)
    for s in samples:
        if s['mask_audit']:
            mask_buckets[s['mask_audit']['sha256']].append(s['mask'])
    audit['mask_duplicate_groups'] = [dict(sha256=h, masks=ps) for h, ps in mask_buckets.items() if len(ps)>1]
    by_image = {s['image']: s for s in samples}
    audit['historical_pilot_samples'] = []
    for prior in pilot['samples']:
        s = by_image[prior['image']]
        audit['historical_pilot_samples'].append(dict(sample_id=s['sample_id'], image=s['image'],
            class_name=s['class_name'], prior_role=prior['role'], role=s['role'],
            official_split=s['official_split'], label=s['label'],
            image_sha256=(s['image_audit'] or {}).get('sha256'),
            decoded_sha256=(s['image_audit'] or {}).get('decoded_sha256')))
    audit['historical_pilot_counts'] = {c: dict(Counter(s['role'] for s in pilot['samples'] if s['class_name']==c))
                                        for c in pilot['classes']}
    audit['exposure_scope'] = dict(old_six='All old-six benchmark samples are development data.',
        new_pilot_classes=['pcb1', 'macaroni1'],
        other_ids='No independent non-exposure certification; absence from this pilot manifest is not a holdout proof.',
        this_audit='All official CSV image/mask files decoded solely for integrity; no model scores, tuning, or visual method selection.')


def compare_history(manifest, history, pilot, audit):
    """Join historical recorded hashes to freshly decoded archive identities."""
    current = {s['image']: s for s in manifest['samples']}
    require(len({s['image'] for s in history['samples']}) == len(history['samples']),
            'History review contains duplicate images')
    require({s['image'] for s in history['samples']} == {s['image'] for s in pilot['samples']},
            'History review and pilot sample IDs differ')
    comparison = dict(image_hash_matches=0, mask_hash_matches=0, mismatches=[], samples=[])
    for prior in history['samples']:
        sample = current[prior['image']]
        status = dict(image=sample['image'], sample_id=sample['sample_id'],
                      actual_scored=prior['actual_scored'], actual_bank_reference=prior['actual_bank_reference'])
        require(prior['role'] == sample['prior_role'], f'History role mismatch: {sample["image"]}')
        for asset in ('image', 'mask'):
            if asset == 'mask' and not sample['mask']:
                require(not prior['mask'], f'History mask mapping mismatch: {sample["image"]}')
                status['mask_hash_match'] = None
                continue
            require(prior[asset] == sample[asset], f'History path mismatch: {sample["image"]}/{asset}')
            actual = (sample[asset+'_audit'] or {}).get('sha256')
            match = actual is not None and actual == prior[asset+'_sha256']
            status[asset+'_hash_match'] = match
            if match:
                comparison[asset+'_hash_matches'] += 1
            else:
                comparison['mismatches'].append(dict(image=sample['image'], asset=asset,
                                                     historical_sha256=prior[asset+'_sha256'], actual_sha256=actual))
        comparison['samples'].append(status)
    audit['historical_hash_comparison'] = comparison
    if comparison['mismatches']:
        audit['errors'].append(dict(kind='historical_hash_mismatch', count=len(comparison['mismatches'])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('archive', 'split-csv', 'old-manifest', 'pilot-manifest', 'protocol', 'existing-root', 'out-dir'):
        parser.add_argument('--'+arg, type=Path, required=True)
    parser.add_argument('--expected-archive-sha256', default=ARCHIVE_SHA256)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name in ('audit.json', 'manifest.json'):
        if (args.out_dir/name).exists():
            parser.error(f'Refusing to replace existing artifact: {args.out_dir/name}')
    start = time.perf_counter()
    audit = dict(schema='visa12-cpu-audit-v1', evidence_id='V12-AUDIT-001',
                 evidence_type='OUR_EXPERIMENT', verification_status='BLOCKED',
                 scope='CPU data integrity only; no model experiments',
                 started_utc=datetime.now(timezone.utc).isoformat(), errors=[], warnings=[],
                 environment=dict(python=sys.version, platform=platform.platform(),
                                  numpy=np.__version__, pillow=pillow_version),
                 source_sha256={'audit.py': sha(__file__)}, invocation=sys.argv[1:])
    audit['hash_definitions'] = dict(sample_id='SHA256(UTF8(relative official image path))[:20]',
        file='SHA256(original encoded file bytes)',
        decoded='SHA256(ASCII(array.shape joined by x) + b"|" + C-order decoded uint8 bytes); RGB images / L masks')
    manifest = None
    try:
        for name in ('split_csv', 'old_manifest', 'pilot_manifest', 'protocol'):
            audit['source_sha256'][name] = sha(getattr(args, name))
        repo = Path(__file__).resolve().parents[3]
        result = subprocess.run(['git', '-C', str(repo), 'rev-parse', 'HEAD'], capture_output=True, text=True)
        audit['source_git_commit'] = result.stdout.strip() if result.returncode == 0 else None
        source_paths = ('scripts/course/prepare.py', 'research/course/common.py', 'research/course/p3_readout.py',
                        'scripts/course/evaluate.py', 'scripts/course/run_p3_readout.py',
                        'research/outputs/p3_design_20261022/normal_split_design.json')
        for path in source_paths:
            audit['source_sha256'][path] = sha(repo/path)
        with args.split_csv.open(newline='') as f:
            rows = list(csv.DictReader(f))
        require(len(rows) == 10821, f'Official CSV expected 10821 samples, found {len(rows)}')
        old = json.loads(args.old_manifest.read_text())
        pilot = json.loads(args.pilot_manifest.read_text())
        protocol = json.loads(args.protocol.read_text())
        history_path = args.protocol.parent / 'history_review.json'
        audit['source_sha256']['history_review.json'] = sha(history_path)
        history = json.loads(history_path.read_text())
        require(old['split_csv_sha256'] == audit['source_sha256']['split_csv'], 'CSV differs from old six frozen source')
        require(old['protocol_sha256'] == protocol['baseline_protocol_sha256'], 'Baseline protocol pin mismatch')
        manifest, audit['role_separation'] = freeze(rows, old, pilot, protocol)
        manifest.update(schema='visa12-manifest-v1', protocol_sha256=audit['source_sha256']['protocol'],
                        split_csv_sha256=audit['source_sha256']['split_csv'],
                        old_manifest_sha256=audit['source_sha256']['old_manifest'],
                        pilot_manifest_sha256=audit['source_sha256']['pilot_manifest'])
        legacy_p3 = json.loads((repo/source_paths[-1]).read_text())
        require(legacy_p3['source_manifest_sha256'] == audit['source_sha256']['old_manifest'],
                'Legacy P3 source manifest pin mismatch')
        for cls in OLD_CLASSES:
            require(manifest['classes'][cls] == old['classes'][cls], f'Old class changed: {cls}')
            require(manifest['p3_normal_split'][cls] == legacy_p3['classes'][cls], f'Old P3 split changed: {cls}')
        audit['old_six_exact_spec_preservation'] = True
        audit['old_six_exact_p3_split_preservation'] = True
        scan_archive(args, manifest, audit)
        summarize(manifest, pilot, audit)
        compare_history(manifest, history, pilot, audit)
        if not args.existing_root.exists():
            audit['warnings'].append('Existing data root absent; archive integrity does not imply baseline readiness.')
        audit['verification_status'] = 'VERIFIED' if not audit['errors'] else 'CONTRADICTED'
    except Exception as exc:
        audit['errors'].append(dict(kind='audit_blocked', detail=f'{type(exc).__name__}: {exc}'))
    audit['finished_utc'] = datetime.now(timezone.utc).isoformat()
    audit['elapsed_seconds'] = round(time.perf_counter()-start, 3)
    audit['model_training_and_evaluation'] = 'NOT_RUN'
    audit['protocol_approval'] = 'PENDING_A_REVIEW'
    if manifest is not None:
        manifest['audit_status'] = audit['verification_status']
        # Do not silently omit missing asset records in blocked/partial scans.
        for sample in manifest['samples']:
            sample.setdefault('image_audit', None)
            sample.setdefault('mask_audit', None)
        with (args.out_dir/'manifest.json').open('x') as f:
            json.dump(manifest, f, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
            f.write('\n')
        audit['manifest_sha256'] = sha(args.out_dir/'manifest.json')
    with (args.out_dir/'audit.json').open('x') as f:
        json.dump(audit, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps(dict(status=audit['verification_status'], errors=len(audit['errors']),
                          elapsed_seconds=audit['elapsed_seconds'], out_dir=str(args.out_dir)), ensure_ascii=False))
    return 0 if audit['verification_status'] == 'VERIFIED' else 2


if __name__ == '__main__':
    raise SystemExit(main())
