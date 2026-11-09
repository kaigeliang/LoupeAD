#!/usr/bin/env python3
"""PNQ-P0: inventory local public data without inferring physical identities.

Only train/validation images are decoded by default. Verified normal public
images require explicit evidence rows before decoding. Never reads mask pixels.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

CATEGORIES = ('can', 'fabric', 'sheet_metal')
FIELDS = ('dataset category scene_id object_id view_id lighting_id image_path mask_path '
          'normal_or_anomaly reference_group nuisance_fit_group calibration_group '
          'evaluation_group image_sha256 decoded_rgb_sha256 pairing_status '
          'source_split identity_source normal_source lighting_source geometry_source '
          'registration_status role near_duplicate_status').split()
EVIDENCE_FIELDS = ('scene_id', 'object_id', 'view_id', 'lighting_id', 'identity_source',
                   'normal_source', 'lighting_source', 'geometry_source')
ROLES = {'unassigned', 'reference', 'nuisance_fit', 'calibration', 'evaluation'}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def audit(root, evidence, out):
    root_argument = str(root)
    root, out = Path(root).resolve(), Path(out)
    if out.exists():
        raise ValueError('Output already exists; preserve previous receipts')
    errors, rows, by_path = [], [], {}
    supplied = {}
    if evidence:
        for item in json.loads(Path(evidence).read_text()):
            key = item['image_path']
            if key in supplied:
                raise ValueError('Duplicate evidence image_path: ' + key)
            supplied[key] = item
    present = root.is_dir()
    for category in CATEGORIES:
        base = root / category
        for path in sorted(base.rglob('*')) if base.is_dir() else []:
            if not path.is_file() or path.suffix.lower() not in {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}:
                continue
            rel = path.relative_to(root).as_posix()
            # Mask paths are excluded; mask pixels are never decoded or paired.
            if any(x in {'ground_truth', 'masks', 'mask'} for x in path.relative_to(base).parts[:-1]):
                continue
            if not path.resolve().is_relative_to(root):
                errors.append(rel + ': image symlink escapes dataset root')
                continue
            parts = path.relative_to(base).parts
            split = parts[0] if len(parts) > 1 else 'unknown'
            row = dict.fromkeys(FIELDS, '')
            row.update(dataset='mvtec_ad_2', category=category, image_path=rel,
                       source_split=split, normal_or_anomaly='unknown',
                       pairing_status='UNVERIFIED', role='unassigned', near_duplicate_status='NOT_SCREENED',
                       image_sha256=digest(path))
            ev = supplied.get(rel, {})
            # Identity fields are evidence input, never parsed from a numeric filename.
            for field in EVIDENCE_FIELDS + ('registration_status', 'role', 'mask_path'):
                if field in ev:
                    row[field] = str(ev[field])
            if row['role'] not in ROLES:
                errors.append(rel + ': invalid role')
            if split in {'train', 'validation'}:
                row['normal_or_anomaly'] = 'normal'
                row['normal_source'] = row['normal_source'] or 'https://doi.org/10.1007/s11263-026-02743-0#Sec3.2'
            elif split == 'test_public' and ev.get('normal_or_anomaly') == 'normal' and row['normal_source'] and ev.get('image_sha256') == row['image_sha256']:
                row['normal_or_anomaly'] = 'normal'
            if split in {'test_private', 'test_private_mixed'} and ev.get('normal_or_anomaly') == 'normal':
                errors.append(rel + ': private label cannot qualify as normal')
            if ev and ev.get('image_sha256') != row['image_sha256']:
                errors.append(rel + ': evidence missing matching image_sha256')
            if row['normal_or_anomaly'] == 'normal':
                from PIL import Image
                try:
                    with Image.open(path) as image:
                        rgb = image.convert('RGB')
                        payload = f'{rgb.width}x{rgb.height}:RGB:'.encode() + rgb.tobytes()
                        row['decoded_rgb_sha256'] = hashlib.sha256(payload).hexdigest()
                except Exception as exc:
                    errors.append(rel + ': decode failed: ' + str(exc))
            if (row['normal_or_anomaly'] == 'normal' and all(row[f] for f in EVIDENCE_FIELDS)
                    and ev.get('image_sha256') == row['image_sha256']
                    and row['registration_status'] == 'VERIFIED' and row['decoded_rgb_sha256']):
                row['pairing_status'] = 'EVIDENCE_SUPPLIED_PENDING_REVIEW'
            role_field = {'reference': 'reference_group', 'nuisance_fit': 'nuisance_fit_group',
                          'calibration': 'calibration_group', 'evaluation': 'evaluation_group'}.get(row['role'])
            if role_field:
                row[role_field] = row['object_id'] or row['scene_id']
                if not row[role_field]:
                    errors.append(rel + ': assigned role without group identity')
            rows.append(row)
            by_path[rel] = row
    for key in supplied.keys() - by_path.keys():
        errors.append('Evidence path absent from inventory: ' + key)
    group_roles, hash_roles, groups = defaultdict(set), defaultdict(set), defaultdict(list)
    for row in rows:
        for field in ('scene_id', 'object_id'):
            if row[field]:
                group_roles[(row['dataset'], row['category'], field, row[field])].add(row['role'])
        for field in ('image_sha256', 'decoded_rgb_sha256'):
            if row[field]:
                hash_roles[(field, row[field])].add(row['role'])
        if row['pairing_status'] == 'EVIDENCE_SUPPLIED_PENDING_REVIEW':
            groups[(row['category'], row['scene_id'], row['object_id'], row['view_id'])].append(row)
    for key, roles in list(group_roles.items()) + list(hash_roles.items()):
        if len(roles - {'unassigned'}) > 1:
            errors.append('Cross-role identity/duplicate leakage: ' + repr(key))
    candidates = []
    for key, members in sorted(groups.items()):
        if len({r['lighting_id'] for r in members}) >= 2:
            if len({r['lighting_id'] for r in members}) != len(members):
                errors.append('Repeated lighting identity in group: ' + repr(key))
            candidates.append({'category': key[0], 'scene_id': key[1], 'object_id': key[2],
                               'view_id': key[3], 'images': [r['image_path'] for r in members],
                               'status': 'PENDING_SOURCE_AND_GEOMETRY_REVIEW'})
    missing = [c for c in CATEGORIES if not any(r['category'] == c for r in rows)]
    # Evidence assertions are not independently verified by a string-valued manifest.
    # P0 produces review candidates, never auto-promotes them to physical pairs.
    status = 'BLOCKED_DATA_UNAVAILABLE' if not present or not rows else 'PENDING_PAIRING_REVIEW'
    if errors:
        status = 'FAILED_INTEGRITY'
    report = {'schema_version': 1, 'status': status, 'gate_1': 'NOT_PASSED',
              'root_exists': present, 'dataset_root_argument': root_argument, 'categories': list(CATEGORIES), 'missing_categories': missing,
              'image_count': len(rows), 'counts': dict(Counter(r['category'] + '/' + r['source_split'] for r in rows)),
              'normal_decoded': sum(bool(r['decoded_rgb_sha256']) for r in rows),
              'pair_candidate_groups': len(candidates), 'verified_physical_pair_groups': None,
              'errors': errors, 'evidence_sha256': digest(Path(evidence)) if evidence else None,
              'auditor_sha256': digest(Path(__file__)), 'model_forwards': 0, 'mask_pixels_read': 0,
              'limitations': ['Source citations and registration assertions require independent review.',
                             'No near-duplicate identity inference; exact byte/RGB leakage checks only.',
                             'Public test normals reused for fitting become development data.',
                             'Missing files or unknown normal labels are never treated as qualified pairs.']}
    out.mkdir(parents=True)
    with (out / 'paired_manifest.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (out / 'pair_candidates.json').write_text(json.dumps(candidates, indent=2) + '\n')
    report['manifest_sha256'] = digest(out / 'paired_manifest.csv')
    (out / 'data_audit.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--evidence', type=Path, help='JSON list of file-level source-backed metadata')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    report = audit(args.root, args.evidence, args.out)
    print(json.dumps(report, indent=2))
    return 2 if report['status'] in {'BLOCKED_DATA_UNAVAILABLE', 'FAILED_INTEGRITY'} else 0


if __name__ == '__main__':
    raise SystemExit(main())
