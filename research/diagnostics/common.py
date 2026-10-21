"""Lightweight paths, source imports and hashes; does not import torch."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/outputs/three_model_cpu_prep'
CONFIG = ROOT / 'research/diagnostics/config.json'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(4 * 1024 * 1024):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + '\n')


def load_official(name, path, package=False):
    """Load pinned local files under isolated module names, never download."""
    path = Path(path)
    if name in sys.modules:
        existing = sys.modules[name]
        if Path(existing.__file__).resolve() != path.resolve():
            raise ValueError(f'Foreign package collision: {name}')
        return existing
    spec = importlib.util.spec_from_file_location(
        name, path, submodule_search_locations=[str(path.parent)] if package else None)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


def check_source_revisions():
    config = read_json(CONFIG)
    for item in config['models'].values():
        actual = subprocess.check_output(['git', '-C', str(ROOT / item['source']),
                                          'rev-parse', 'HEAD'], text=True).strip()
        if actual != item['commit']:
            raise ValueError(f'Source revision mismatch: {item["source"]}')
    selected = ROOT / config['selection_manifest']
    if sha256(selected) != config['selection_sha256']:
        raise ValueError('Frozen selection changed')
    return config


def preflight():
    """Validate prepared assets without importing torch or probing GPUs."""
    config = check_source_revisions()
    p1 = load_official('p2_p1_common', ROOT / 'scripts/p1/common.py')
    p1.require_pins()  # Includes the DINOv2 backbone source tree and original weights.
    pins = read_json(OUT / 'asset_manifest.json')
    for item in pins['files']:
        if sha256(ROOT / item['path']) != item['sha256']:
            raise ValueError(f'Pinned file changed: {item["path"]}')
    receipt = read_json(ROOT / 'research/outputs/p1_cpu_prep/prepared_files.json')
    for item in receipt['files']:
        if sha256(ROOT / item['local_path']) != item['sha256']:
            raise ValueError(f'Data changed: {item["source_path"]}')
    return dict(status='WAIT_FOR_USER_GPU_COMMAND', real_encoder_forwards=0,
                query_count=config['development_queries'],
                model_readiness=read_json(OUT / 'preparation_receipt.json')['model_readiness'])
