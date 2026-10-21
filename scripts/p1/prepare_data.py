"""Freeze selections from official metadata, then decode ONLY selected image/mask files.

No image-driven selection, inference, threshold fitting, or GPU operation.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile

from common import ROOT, OUT, CONFIG, save_json, sha256


def build_selection(rows, config):
    import numpy as np
    records = []
    classes = {}
    for cls in config['classes']:
        train = sorted(r['image'] for r in rows if r['object'] == cls and r['split'] == 'train')
        assert all(r['label'] == 'normal' for r in rows
                   if r['object'] == cls and r['split'] == 'train')
        by_hash = lambda prefix, paths: sorted(paths, key=lambda p: (hashlib.sha256((prefix + p).encode()).hexdigest(), p))
        cal = by_hash(config['calibration_hash_prefix'], train)[:config['calibration_normals_per_class']]
        candidates = sorted(set(train) - set(cal))
        references = {}
        for seed in config['reference_seeds']:
            selected = np.random.default_rng(seed).permutation(candidates).tolist()[:max(config['shots'])]
            references[str(seed)] = {str(k): selected[:k] for k in config['shots']}
        selected_refs = sorted({p for d in references.values() for paths in d.values() for p in paths})
        queries = {}
        for label in ['normal', 'anomaly']:
            paths = [r['image'] for r in rows
                     if r['object'] == cls and r['split'] == 'test' and r['label'] == label]
            queries[label] = by_hash(config['query_hash_prefix'], paths)[:config['queries_per_class_per_label']]
        classes[cls] = dict(references=references, calibration=cal, queries=queries,
                            selected_unique_reference_count=len(selected_refs))
        roles = {p: 'reference' for p in selected_refs}
        roles.update({p: 'calibration' for p in cal})
        roles.update({p: 'development_query' for paths in queries.values() for p in paths})
        lookup = {r['image']: r for r in rows if r['object'] == cls}
        for p, role in sorted(roles.items()):
            row = lookup[p]
            records.append(dict(class_name=cls, role=role, label=row['label'],
                                official_split=row['split'], image=p, mask=row['mask']))
        assert not (set(selected_refs) & set(cal))
        assert not (set(roles) - set(train) - {p for paths in queries.values() for p in paths})
    dev_ids = {r['image'] for r in records if r['role'] == 'development_query'}
    reserved = [dict(class_name=r['object'], label=r['label'], image=r['image'], mask=r['mask'])
                for r in rows if r['split'] == 'test' and r['image'] not in dev_ids]
    return dict(schema='p1-selection-v1', config_sha256=sha256(CONFIG), classes=classes,
                samples=records, normal_candidate_pool_access='CSV path/label metadata only; no unselected images decoded',
                development_labels_used=True, confirmation_reserved_count=len(reserved)), reserved


def extract_selected(archive, selection):
    wanted = {r['image'] for r in selection['samples']}
    wanted |= {r['mask'] for r in selection['samples'] if r['mask']}
    found = set()
    root = ROOT / 'data/visa_p1/raw'
    with tarfile.open(archive, 'r:') as tar:
        for member in tar:
            name = member.name.removeprefix('./')
            if name not in wanted:
                continue
            if not member.isfile() or '..' in PurePosixPath(name).parts or name.startswith('/'):
                raise ValueError(f'Unsafe selected tar member: {name}')
            payload = tar.extractfile(member).read()
            dest = root / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists() and dest.read_bytes() != payload:
                raise ValueError(f'Refusing to overwrite changed data: {dest}')
            if not dest.exists():
                dest.write_bytes(payload)
            found.add(name)
    if found != wanted:
        raise ValueError(f'Missing selected archive members: {sorted(wanted - found)}')
    return root, wanted


def inspect_files(root, wanted, selection):
    from PIL import Image
    import numpy as np
    from scipy.ndimage import label
    files = []
    for name in sorted(wanted):
        path = root / name
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            item = dict(source_path=name, local_path=str(path.relative_to(ROOT)),
                        sha256=sha256(path), bytes=path.stat().st_size, size_wh=list(im.size), mode=im.mode)
            if '/Masks/' in name:
                a = np.asarray(im) > 0
                assert a.ndim == 2 and a.any(), f'Empty or non-2D anomaly mask: {name}'
                item.update(mask_positive_pixels=int(a.sum()), connected_components=int(label(a, np.ones((3, 3)))[1]))
        files.append(item)
    sizes = {f['source_path']: f['size_wh'] for f in files}
    for record in selection['samples']:
        if record['mask']:
            assert sizes[record['image']] == sizes[record['mask']], record['image']
    return files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--select-only', action='store_true')
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text())
    split = ROOT / 'third_party/spot-diff/split_csv/1cls.csv'
    with split.open(newline='') as f:
        rows = list(csv.DictReader(f))
    selection, reserved = build_selection(rows, config)
    path = OUT / 'selection_manifest.json'
    if path.exists() and json.loads(path.read_text()) != selection:
        raise ValueError('Selection already frozen; inspect a protocol amendment before changing it')
    save_json(path, selection)
    save_json(OUT / 'confirmation_reservation.json', dict(status='RESERVED_NOT_LOADED', samples=reserved))
    counts = {role: sum(r['role'] == role for r in selection['samples'])
              for role in ['reference', 'calibration', 'development_query']}
    print(json.dumps(dict(status='SELECTION_FROZEN', counts=counts), indent=2), flush=True)
    if args.select_only:
        return
    archive = ROOT / 'data/downloads/VisA_20220922.tar'
    root, wanted = extract_selected(archive, selection)
    files = inspect_files(root, wanted, selection)
    download_receipt = json.loads((ROOT / 'data/downloads/visa_download_receipt.json').read_text())
    save_json(OUT / 'prepared_files.json', dict(status='VERIFIED_SELECTED_DATA',
              selection_sha256=sha256(path), split_csv_sha256=sha256(split), archive=download_receipt,
              decoded_image_count=len(selection['samples']), decoded_mask_count=len(files)-len(selection['samples']),
              confirmation_images_decoded=0, files=files))
    print(f'Verified {len(files)} selected images/masks; no confirmation images loaded', flush=True)


if __name__ == '__main__':
    main()
