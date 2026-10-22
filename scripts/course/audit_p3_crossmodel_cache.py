"""Read-only source audit for D040; no model forward or candidate score."""
import argparse
import gzip
import hashlib
import json
import platform
import time
from pathlib import Path


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        while block := handle.read(4 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def audit(root, output):
    old = root / 'research/outputs/course_p3_readout_v1'
    inventory_path = old / 'source_inventory.json.gz'
    feature_path = old / 'scalar_features.json.gz'
    with gzip.open(inventory_path, 'rt') as handle:
        inventory = json.load(handle)
    with gzip.open(feature_path, 'rt') as handle:
        features = json.load(handle)
    assert len(inventory) == 12480 and len(features) == 6240
    started = time.monotonic()
    bytes_checked = 0
    for index, (relative, expected) in enumerate(inventory.items(), 1):
        path = root / relative
        assert sha(path) == expected['sha256'], relative
        bytes_checked += path.stat().st_size
        if index % 2000 == 0:
            print(f'source hashes verified {index}/{len(inventory)}', flush=True)
    for row in features:
        key = hashlib.sha256(row['image'].encode()).hexdigest()[:20]
        relative = f'runs/course_p1p2_v1/predictions/{row["configuration"]}/{row["class_name"]}/{key}.npz'
        assert inventory[relative]['sha256'] == row['map_sha256']
        assert relative.removesuffix('.npz') + '.json' in inventory
    assert len({(r['configuration'], r['image']) for r in features}) == 6240
    completion_path = root / 'research/outputs/course_p3_hotspot_v1/completion_receipt.json'
    completion = json.loads(completion_path.read_text())
    for section, base in [('artifact_files_sha256', completion_path.parent),
                          ('code_and_documents_sha256', root)]:
        for relative, expected in completion[section].items():
            assert sha(base / relative) == expected, (section, relative)
    record = dict(status='SOURCE_CACHE_FULL_HASH_VERIFIED', source_root=str(root),
                  source_inventory_sha256=sha(inventory_path), scalar_features_sha256=sha(feature_path),
                  source_files_verified=len(inventory), original_maps_verified=len(features),
                  map_scalar_provenance_links_verified=len(features), source_bytes_checked=bytes_checked,
                  D037_completion_sha256=sha(completion_path),
                  D037_artifacts_verified=len(completion['artifact_files_sha256']),
                  D037_code_documents_verified=len(completion['code_and_documents_sha256']),
                  candidate_scores_computed=0, labels_used=False, new_model_forward=0, gpu_used=False,
                  audit_script_sha256=sha(__file__), platform=platform.platform(),
                  elapsed_seconds=time.monotonic()-started,
                  completed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f'Preserve earlier audit; choose a new output path: {output}')
    output.write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    print(json.dumps(record), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    audit(root, args.output if args.output.is_absolute() else root / args.output)
