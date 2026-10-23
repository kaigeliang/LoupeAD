#!/usr/bin/env python3
"""CPU-only integrity check and disposable replay preparation; never launches models."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def read(name):
    return json.loads((ROOT / name).read_text())

def verify_files(root, entries, key):
    errors = []
    for row in entries:
        p = root / row[key]
        if not p.is_file() or p.stat().st_size != row['bytes'] or sha(p) != row['sha256']:
            errors.append(row[key])
    if errors:
        raise SystemExit('MISSING_OR_CHANGED:\n' + '\n'.join(errors))
    return {'files': len(entries), 'bytes': sum(r['bytes'] for r in entries), 'status': 'SHA256_PASS'}

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=['verify', 'verify-assets', 'prepare'])
    ap.add_argument('--workspace', type=Path)
    ap.add_argument('--assets-root', type=Path)
    ap.add_argument('--profile', choices=['all', 'boundary', 'available'], default='all')
    args = ap.parse_args()
    if args.action == 'verify-assets':
        if not args.assets_root:
            ap.error('--assets-root required')
        entries = read('private_assets_manifest.json')['files']
        if args.profile == 'available':
            available = set(read('private_transfer_receipt.json')['verified_paths'])
            entries = [e for e in entries if e['path'] in available]
            if len(entries) != len(available):
                raise SystemExit('Transfer receipt does not match source manifest')
        if args.profile == 'boundary':
            prefixes = ('p3_shift_cpu_preflight_20261023/',
                        'p3_native_crop6_v1_20261023/assets/',
                        'p3_native_crop6_v1_20261023/evaluation/',
                        'p3_native_crop6_v1_20261023/groups/capsules_',
                        'p3_native_crop6_v1_20261023/groups/chewinggum_')
            entries = [e for e in entries if e['path'].startswith(prefixes) or
                       (e['path'].startswith('p3_native_crop6_v1_20261023/') and e['path'].count('/') == 1)]
        print(json.dumps(verify_files(args.assets_root, entries, 'path')))
        return
    result = verify_files(ROOT, read('publication_manifest.json')['files'], 'path')
    if args.action == 'verify':
        print(json.dumps(result))
        return
    if not args.workspace:
        ap.error('--workspace required; must be a new disposable directory')
    work = args.workspace.resolve()
    if work.exists() or work.is_symlink():
        ap.error('workspace already exists; choose a new path, never overwrite frozen evidence')
    if ROOT in work.parents or work == ROOT:
        ap.error('workspace must be outside the published artifact')
    assets = args.assets_root.resolve() if args.assets_root else None
    if assets and not (assets / 'p3_native_crop6_v1_20261023/assets/rgb').is_dir():
        ap.error('assets root missing crop6 RGB; transfer/download first')
    shutil.copytree(ROOT / 'evidence', work)
    adaptations = []
    if assets:
        data = work / 'crop6_shift_cpu_preflight_v1/data'
        data.mkdir(parents=True, exist_ok=True)
        (data / 'rgb').symlink_to(assets / 'p3_native_crop6_v1_20261023/assets/rgb', target_is_directory=True)
        for name in ('selected_rawmaps.npz', 'capsules_clean_keep.npz', 'chewinggum_clean_keep.npz'):
            source = assets / 'p3_shift_cpu_preflight_20261023' / name
            if source.is_file():
                (data / name).symlink_to(source)
        candidate = work / 'crop6_boundary_foreground_v1'
        for name in ('capsules.py', 'chewinggum_maps.py'):
            p = candidate / name
            old = p.read_text()
            replacements = {
                "Path('/mnt/data/kaigeliang/p3_native_crop6_v1_20261023')": 'Path(' + repr(str(assets / 'p3_native_crop6_v1_20261023')) + ')',
                "Path('/mnt/data/kaigeliang/p3_boundary_foreground_cpu_20261023')": 'Path(' + repr(str(candidate / 'map_results')) + ')',
            }
            new = old
            for a, b in replacements.items():
                assert new.count(a) == 1, (name, a)
                new = new.replace(a, b)
            before = sha(p)
            p.write_text(new)
            adaptations.append({'script': str(p.relative_to(work)), 'original_sha256': before,
                                'adapted_sha256': sha(p), 'changes': 'input/output Path literals only'})
    (work / 'replay_preparation.json').write_text(json.dumps({
        'purpose': 'disposable CPU replay; no model launch; not new confirmation',
        'assets_root': str(assets) if assets else None, 'adaptations': adaptations,
        'published_evidence_verification': result}, indent=2) + '\n')
    print(json.dumps({'status': 'PREPARED_NOT_EXECUTED', 'workspace': str(work), 'adapted_scripts': len(adaptations)}))

if __name__ == '__main__':
    main()
