"""CPU-only, fail-closed import and integrity audit of classic MVTec AD.

Required protocol keys: dataset='mvtec_ad', classes, partition_seed,
calibration_per_class, validation_per_class, shots, seeds, expected_counts.
expected_counts[c] contains train_good, test_good and test_anomaly. Formal
protocols require all 15 classes and the fixed 20/10, K=1/2/4/8, 17/29/43 plan.
Optional archive_sha256 and archive_prefix bind the archive and its outer folder.
A reduced synthetic protocol requires BOTH fixture_only=true and the CLI flag
--allow-fixture-protocol; such output is marked FIXTURE_ONLY, never formal-ready.

No model imports, scores, tuning, or image inspection UI. Test images and masks
are decoded only for integrity, geometry, and exact-content leakage checks.
Normal roles and references depend solely on predeclared seeds and train paths.
The output directory must be new. A failed attempt retains its failure receipts;
extracted files may remain, but no existing file is overwritten. Rerun into a
new output directory: identical existing dataset bytes may be reused.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import sys
import tarfile
import time
import warnings

from PIL import Image, __version__ as PILLOW_VERSION


CLASSES = (
    'bottle', 'cable', 'capsule', 'carpet', 'grid', 'hazelnut', 'leather',
    'metal_nut', 'pill', 'screw', 'tile', 'toothbrush', 'transistor', 'wood',
    'zipper',
)
SCHEMA = 'mvtec_ad_manifest_v1'
MAX_MEMBERS = 100000
MAX_FILE_BYTES = 256 * 1024 ** 2
MAX_TOTAL_BYTES = 64 * 1024 ** 3


class AuditError(RuntimeError):
    """A data/protocol integrity condition failed; no qualification is granted."""


def require(condition, message):
    if not condition:
        raise AuditError(message)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_new(path, value):
    with Path(path).open('x', encoding='utf-8') as handle:
        json.dump(value, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write('\n')


def checked_name(name, allow_root=False):
    require(isinstance(name, str) and '\\' not in name and '\x00' not in name,
            'Unsafe archive/path name: ' + repr(name))
    require(not name.startswith('/'), 'Absolute archive/path name: ' + name)
    # Reject traversal before PurePosixPath can normalize anything away.
    require('..' not in name.split('/'), 'Traversal archive/path name: ' + name)
    parts = PurePosixPath(name).parts
    require(not parts or ':' not in parts[0], 'Drive-like archive/path name: ' + name)
    normalized = '/'.join(parts)
    require(normalized or allow_root, 'Empty archive/path name')
    return normalized


def load_protocol(path, allow_fixture=False):
    protocol = json.loads(Path(path).read_text(encoding='utf-8'))
    require(isinstance(protocol, dict), 'Protocol must be a JSON object')
    fixture = protocol.get('fixture_only', False)
    require(type(fixture) is bool, 'fixture_only must be boolean')
    require(fixture == bool(allow_fixture),
            'Fixture protocol and --allow-fixture-protocol must be explicit together')
    require(protocol.get('dataset') == 'mvtec_ad', 'Expected classic mvtec_ad protocol')
    classes = protocol.get('classes')
    require(isinstance(classes, list) and classes and len(set(classes)) == len(classes),
            'classes must be a nonempty unique list')
    require(all(c in CLASSES for c in classes), 'Unknown classic MVTec AD class')
    require(fixture or set(classes) == set(CLASSES), 'Formal protocol requires all 15 classes')
    fixed = {'partition_seed': 20261025, 'calibration_per_class': 20,
             'validation_per_class': 10, 'shots': [1, 2, 4, 8], 'seeds': [17, 29, 43]}
    for key, expected in fixed.items():
        require(protocol.get(key) == expected, 'Protocol must freeze ' + key + '=' + str(expected))
        # bool is an int in Python; do not accept it as a declared seed/count.
        actual = protocol[key]
        require(all(type(v) is int for v in actual) if isinstance(actual, list)
                else type(actual) is int, 'Invalid integer declaration: ' + key)
    counts = protocol.get('expected_counts')
    require(isinstance(counts, dict) and set(counts) == set(classes),
            'expected_counts must cover exactly the declared classes')
    for c in classes:
        require(isinstance(counts[c], dict), 'Expected count object for ' + c)
        for key in ('train_good', 'test_good', 'test_anomaly'):
            require(type(counts[c].get(key)) is int and counts[c][key] > 0,
                    'Missing/invalid expected count ' + c + '/' + key)
        require(counts[c]['train_good'] >= 38, 'Insufficient fit budget for K8: ' + c)
    prefix = protocol.get('archive_prefix', '')
    require(isinstance(prefix, str), 'archive_prefix must be a string')
    require(prefix == checked_name(prefix, allow_root=True), 'archive_prefix must be canonical')
    if 'archive_sha256' in protocol:
        digest = protocol['archive_sha256']
        require(isinstance(digest, str) and len(digest) == 64
                and all(ch in '0123456789abcdef' for ch in digest), 'Invalid archive_sha256')
    return protocol


def destination_root(path):
    """Resolve the user-chosen parent (e.g. macOS /tmp), not a dataset symlink."""
    path = Path(os.path.abspath(path))
    require(not path.is_symlink(), 'Dataset/output root must not be a symlink: ' + str(path))
    return path.parent.resolve() / path.name


def safe_destination(root, relative):
    current = root
    for part in PurePosixPath(relative).parts:
        current = current / part
        require(not current.is_symlink(), 'Symlink at destination: ' + str(current))
    return current


def scan_regular_files(root):
    files = set()
    if not root.exists():
        return files
    require(root.is_dir() and not root.is_symlink(), 'Dataset root must be a real directory')
    for directory, subdirs, names in os.walk(root, followlinks=False):
        for name in subdirs + names:
            path = Path(directory) / name
            require(not path.is_symlink(), 'Symlink in existing dataset: ' + str(path))
            require(path.is_dir() or path.is_file(), 'Special file in dataset: ' + str(path))
        files.update((Path(directory) / n).relative_to(root).as_posix() for n in names)
    return files


def extract_archive(archive, root, prefix=''):
    """Preflight all headers and existing bytes, then copy without tar.extract."""
    seen, members, regular, directories = set(), [], {}, set()
    total_bytes = 0
    with tarfile.open(archive, 'r:*') as tar:
        for number, member in enumerate(tar, 1):
            require(number <= MAX_MEMBERS, 'Archive exceeds member limit')
            name = checked_name(member.name, allow_root=member.isdir())
            require(name not in seen, 'Duplicate archive member: ' + repr(name))
            seen.add(name)
            require(member.isdir() or member.isfile(),
                    'Links/special files are forbidden: ' + repr(name))
            require(not member.issparse(), 'Sparse files are forbidden: ' + repr(name))
            if prefix and (name == prefix or prefix.startswith(name + '/') or not name):
                require(member.isdir(), 'Archive prefix ancestor is not a directory')
                continue
            require(not prefix or name.startswith(prefix + '/'),
                    'Archive member is outside declared archive_prefix: ' + name)
            relative = name[len(prefix) + 1:] if prefix else name
            if not relative:
                continue
            safe_destination(root, relative)
            if member.isdir():
                directories.add(relative)
                continue
            require(0 <= member.size <= MAX_FILE_BYTES, 'Archive file exceeds size limit: ' + name)
            total_bytes += member.size
            require(total_bytes <= MAX_TOTAL_BYTES, 'Archive exceeds total extracted-byte limit')
            regular[relative] = member
            members.append((relative, member))
        require(regular, 'Archive contains no files')
        # A regular-file ancestor would turn extraction into a path/type conflict.
        for relative in set(regular) | directories:
            for ancestor in PurePosixPath(relative).parents:
                require(ancestor.as_posix() not in regular, 'File is an archive path ancestor')
        existing = scan_regular_files(root)
        require(existing <= set(regular), 'Existing dataset has files absent from archive: '
                + ', '.join(sorted(existing - set(regular))[:8]))
        for relative in directories:
            dest = safe_destination(root, relative)
            require(not dest.exists() or dest.is_dir(), 'Existing directory path is a file: ' + relative)
        # All existing files are byte-checked before writing any new files.
        reused = 0
        for relative, member in members:
            dest = safe_destination(root, relative)
            require(not dest.exists() or dest.is_file(), 'Existing file path is a directory: ' + relative)
            if dest.exists():
                with tar.extractfile(member) as handle:
                    digest = hashlib.sha256()
                    for chunk in iter(lambda: handle.read(1024 * 1024), b''):
                        digest.update(chunk)
                require(dest.stat().st_size == member.size and sha256_file(dest) == digest.hexdigest(),
                        'Existing bytes differ; refusing overwrite: ' + relative)
                reused += 1
        root.mkdir(parents=True, exist_ok=True)
        written_bytes, written_files = 0, 0
        for relative, member in members:
            dest = safe_destination(root, relative)
            if relative in existing:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            safe_destination(root, relative)
            with tar.extractfile(member) as source, dest.open('xb') as target:
                count = 0
                for chunk in iter(lambda: source.read(1024 * 1024), b''):
                    target.write(chunk)
                    count += len(chunk)
            require(count == member.size, 'Incomplete archive extraction: ' + relative)
            written_bytes += count
            written_files += 1
    return {'member_count': len(seen), 'file_count': len(regular),
            'uncompressed_file_bytes': total_bytes, 'reused_identical_files': reused,
            'written_files': written_files, 'written_bytes': written_bytes}, set(regular)


def order_key(domain, seed, class_name, relative_path):
    # Exact algorithm is recorded in the manifest; no contents or labels involved.
    text = '\0'.join((domain, str(seed), class_name, relative_path))
    return hashlib.sha256(text.encode('utf-8')).hexdigest(), relative_path


def decode_audit(path, mask=False):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(path) as image:
                require(image.format == 'PNG', 'Expected PNG: ' + str(path))
                image.verify()
            with Image.open(path) as image:
                image.load()
                require(getattr(image, 'n_frames', 1) == 1, 'Animated image is forbidden: ' + str(path))
                mode, size, fmt = image.mode, list(image.size), image.format
                if mask:
                    require(mode in ('1', 'L', 'P'), 'Unsupported mask mode: ' + str(path))
                    decoded = image.convert('L')
                    values = {value for count, value in decoded.getcolors(maxcolors=256) or []}
                    require(values and values <= {0, 255}, 'Nonbinary mask: ' + str(path))
                    require(255 in values, 'Empty anomaly mask: ' + str(path))
                else:
                    require(mode in ('1', 'L', 'LA', 'P', 'RGB', 'RGBA'),
                            'Unsupported image mode: ' + str(path))
                    decoded = image.convert('RGB')
                raw = decoded.tobytes()
                result = {'sha256': sha256_file(path), 'bytes': path.stat().st_size,
                          'size_wh': size, 'mode': mode, 'format': fmt,
                          'decoded_mode': decoded.mode,
                          'decoded_sha256': hashlib.sha256(raw).hexdigest(),
                          'decoded_hash_definition': 'sha256(Pillow canonical mode pixel bytes); compare with size_wh and decoded_mode'}
                if mask:
                    result['binary_values'] = sorted(values)
                    result['positive_pixels'] = raw.count(255)
                return result
    except AuditError:
        raise
    except Exception as exc:
        raise AuditError('Cannot decode ' + str(path) + ': ' + str(exc)) from exc


def build_manifest(root, files, protocol):
    classes, records, masks, ancillary = {}, {}, set(), []
    for relative in sorted(files):
        parts = PurePosixPath(relative).parts
        if len(parts) == 4 and parts[0] in protocol['classes'] and parts[1] in ('train', 'test', 'ground_truth'):
            c, split, defect, filename = parts
            require(filename.endswith('.png'), 'Non-PNG file in dataset image layout: ' + relative)
            require(defect not in ('.', '..') and filename != '.png', 'Invalid sample path: ' + relative)
            if split == 'ground_truth':
                require(defect != 'good' and filename.endswith('_mask.png'), 'Invalid mask path: ' + relative)
                masks.add(relative)
            else:
                require(split != 'train' or defect == 'good', 'Train contains anomalies: ' + relative)
                records[relative] = {'image': relative, 'class_name': c,
                                     'official_split': split, 'label': int(defect != 'good'),
                                     'mask': None if defect == 'good' else
                                     '/'.join((c, 'ground_truth', defect, filename[:-4] + '_mask.png'))}
        else:
            # Only non-image documentation outside split directories is ancillary.
            suffix = Path(relative).suffix.lower()
            require(suffix not in ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp')
                    and not any(p in ('train', 'test', 'ground_truth') for p in parts),
                    'Unexpected image/layout path: ' + relative)
            ancillary.append({'path': relative, 'sha256': sha256_file(root / relative),
                              'bytes': (root / relative).stat().st_size})
    required_masks = {s['mask'] for s in records.values() if s['mask'] is not None}
    require(required_masks == masks, 'Missing/orphan masks: missing=' + str(sorted(required_masks - masks)[:8])
            + ', orphan=' + str(sorted(masks - required_masks)[:8]))
    counts = {}
    for c in protocol['classes']:
        train = sorted(p for p, s in records.items() if s['class_name'] == c and s['official_split'] == 'train')
        test = sorted(p for p, s in records.items() if s['class_name'] == c and s['official_split'] == 'test')
        actual = {'train_good': len(train), 'test_good': sum(records[p]['label'] == 0 for p in test),
                  'test_anomaly': sum(records[p]['label'] == 1 for p in test)}
        require(all(actual[k] == protocol['expected_counts'][c][k] for k in actual),
                'Official count mismatch for ' + c + ': ' + str(actual))
        ranked = sorted(train, key=lambda p: order_key('mvtec-ad-normal-partition-v1',
                                                    protocol['partition_seed'], c, p))
        ncal, nval = protocol['calibration_per_class'], protocol['validation_per_class']
        cal, val, fit = ranked[:ncal], ranked[ncal:ncal + nval], ranked[ncal + nval:]
        references = {}
        for seed in protocol['seeds']:
            refs = sorted(fit, key=lambda p: order_key('mvtec-ad-reference-v1', seed, c, p))
            references[str(seed)] = {str(k): refs[:k] for k in protocol['shots']}
        require(len({tuple(sorted(references[str(seed)]['8'])) for seed in protocol['seeds']})
                == len(protocol['seeds']), 'K8 reference seed sets collide; no resampling permitted: ' + c)
        classes[c] = {'train': sorted(fit), 'validation': sorted(val), 'calibration': sorted(cal),
                      'test': test, 'references': references}
        for role in ('train', 'validation', 'calibration', 'test'):
            for relative in classes[c][role]:
                records[relative]['role'] = role
        counts[c] = dict(actual, train=len(fit), validation=len(val), calibration=len(cal), test=len(test))
    encoded, decoded, samples = {}, {}, []
    for relative, sample in sorted(records.items()):
        image_audit = decode_audit(root / relative)
        encoded_key = image_audit['sha256']
        decoded_key = (tuple(image_audit['size_wh']), image_audit['decoded_mode'], image_audit['decoded_sha256'])
        for kind, key, seen in (('encoded', encoded_key, encoded), ('decoded', decoded_key, decoded)):
            if key in seen:
                other = seen[key]
                raise AuditError('Duplicate/leakage ' + kind + ' image: ' + other + ' ['
                                 + records[other]['role'] + '] vs ' + relative + ' [' + sample['role'] + ']')
            seen[key] = relative
        sample['sample_id'] = hashlib.sha256(relative.encode('utf-8')).hexdigest()[:20]
        sample['image_audit'] = image_audit
        sample['mask_audit'] = decode_audit(root / sample['mask'], mask=True) if sample['mask'] else None
        if sample['mask_audit']:
            require(sample['mask_audit']['size_wh'] == image_audit['size_wh'],
                    'Image/mask geometry mismatch: ' + relative)
        samples.append(sample)
    require(len({s['sample_id'] for s in samples}) == len(samples), 'sample_id collision')
    return {'schema': SCHEMA, 'classes': classes, 'samples': samples, 'counts': counts,
            'partition': {'seed': protocol['partition_seed'],
                          'key': 'sha256(UTF8(domain + NUL + decimal_seed + NUL + class + NUL + image_path)), then image_path',
                          'normal_domain': 'mvtec-ad-normal-partition-v1',
                          'reference_domain': 'mvtec-ad-reference-v1',
                          'assignment': 'train/good paths ranked ascending; first 20 calibration, next 10 validation, remainder fit; references ranked within fit',
                          'uses_test_contents_or_labels': False},
            'ancillary_files': ancillary,
            'scope': 'CPU data integrity only; no model/threshold evaluation or human review'}, len(masks)


def prepare(archive, data_root, out, protocol_path, allow_fixture=False):
    start = time.monotonic()
    archive, protocol_path = Path(archive).resolve(), Path(protocol_path).resolve()
    root, out = destination_root(data_root), destination_root(out)
    require(out != root and root not in out.parents and out not in root.parents,
            'Output and dataset directories must be disjoint')
    require(root not in archive.parents and out not in archive.parents,
            'Archive must be outside output and dataset directories')
    out.mkdir(parents=True, exist_ok=False)
    checks = []
    receipt = {'schema': 'mvtec_ad_integrity_audit_v1', 'status': 'FAILED',
               'data_root': str(root), 'protocol_path': str(protocol_path),
               'source_sha256': sha256_file(Path(__file__)),
               'runtime': {'python': platform.python_version(), 'pillow': PILLOW_VERSION},
               'review_status': 'INDEPENDENT_REVIEW_NOT_RUN',
               'no_model_execution': True, 'no_threshold_selection': True,
               'test_access': 'integrity decode/hash/geometry/exact duplicate checks only',
               'limitations': ['Exact-content checks do not establish near-duplicate/source-group independence.',
                              'Integrity PASS is not human review, external dataset authenticity, or baseline readiness.',
                              'No images, masks, checkpoints or model scores are included in the JSON outputs.']}
    stage = 'protocol'
    try:
        protocol = load_protocol(protocol_path, allow_fixture)
        receipt['protocol_sha256'] = sha256_file(protocol_path)
        receipt['fixture_only'] = protocol.get('fixture_only', False)
        checks.append({'name': stage, 'status': 'PASS'})
        stage = 'archive_identity'
        actual_sha = sha256_file(archive)
        receipt['archive'] = {'path': str(archive), 'sha256': actual_sha, 'bytes': archive.stat().st_size,
                              'expected_sha256': protocol.get('archive_sha256'),
                              'identity_status': 'MATCHED_PROTOCOL' if 'archive_sha256' in protocol else 'HASH_RECORDED_NOT_EXTERNALLY_AUTHENTICATED'}
        require('archive_sha256' not in protocol or actual_sha == protocol['archive_sha256'], 'Archive SHA256 mismatch')
        checks.append({'name': stage, 'status': 'PASS'})
        stage = 'safe_extraction_and_existing_bytes'
        extraction, files = extract_archive(archive, root, protocol.get('archive_prefix', ''))
        receipt['extraction'] = extraction
        checks.append({'name': stage, 'status': 'PASS'})
        stage = 'layout_counts_decode_masks_and_leakage'
        manifest, mask_count = build_manifest(root, files, protocol)
        require(sha256_file(protocol_path) == receipt['protocol_sha256'], 'Protocol changed during audit')
        # Re-read archive identity after extraction, which can be a long operation.
        require(sha256_file(archive) == actual_sha, 'Archive changed during audit')
        manifest.update(protocol_sha256=receipt['protocol_sha256'], archive_sha256=actual_sha,
                        fixture_only=receipt['fixture_only'],
                        audit_status='FIXTURE_ONLY' if receipt['fixture_only'] else 'PASS')
        checks.extend({'name': name, 'status': 'PASS'} for name in
                      ('official_counts', 'normal_role_disjointness', 'nested_fit_references', 'distinct_k8_seed_sets',
                       'image_and_mask_decode', 'binary_nonempty_masks', 'image_mask_geometry',
                       'no_encoded_image_duplicates', 'no_decoded_image_duplicates', 'input_identity_stable'))
        stage = 'write_manifest'
        write_json_new(out / 'manifest.json', manifest)
        receipt.update(status='FIXTURE_ONLY' if receipt['fixture_only'] else 'PASS',
                       manifest_sha256=sha256_file(out / 'manifest.json'), counts=manifest['counts'],
                       image_count=len(manifest['samples']), mask_count=mask_count,
                       total_decoded_files=len(manifest['samples']) + mask_count)
    except Exception as exc:
        receipt['error'] = {'stage': stage, 'type': type(exc).__name__, 'message': str(exc)}
        checks.append({'name': stage, 'status': 'FAIL', 'message': str(exc)})
        raise
    finally:
        receipt['elapsed_seconds'] = time.monotonic() - start
        write_json_new(out / 'checks.json', {'schema': 'mvtec_ad_checks_v1',
                                           'status': receipt['status'], 'checks': checks})
        receipt['checks_sha256'] = sha256_file(out / 'checks.json')
        write_json_new(out / 'audit.json', receipt)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--protocol', required=True, type=Path)
    parser.add_argument('--allow-fixture-protocol', action='store_true')
    args = parser.parse_args(argv)
    try:
        result = prepare(args.archive, args.data_root, args.out, args.protocol, args.allow_fixture_protocol)
    except Exception as exc:
        print(json.dumps({'status': 'FAILED', 'error': str(exc)}), file=sys.stderr)
        return 1
    print(json.dumps({key: result[key] for key in ('status', 'image_count', 'mask_count', 'elapsed_seconds')}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
