"""CPU-only data/provenance utilities. No model forward functions here."""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/outputs/p1_cpu_prep'
CONFIG = ROOT / 'research/p1/configs/rotation_diagnostic.json'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        while block := f.read(4 * 1024 * 1024):
            h.update(block)
    return h.hexdigest()


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + '\n')


def git_head(path):
    return subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()


def require_pins():
    pins = json.loads((OUT / 'asset_pins.json').read_text())
    for item in pins['code']:
        path = ROOT / item['local_path']
        if git_head(path) != item['commit']:
            raise ValueError(f'Code revision mismatch: {path}')
        for name, expected in item['used_file_sha256'].items():
            if sha256(path / name) != expected:
                raise ValueError(f'Code file modified: {name}')
    for key in ['checkpoint', 'split_csv', 'config']:
        item = pins[key]
        if sha256(ROOT / item['local_path']) != item['sha256']:
            raise ValueError(f'Asset modified: {key}')
    for name, expected in pins.get('instrumentation_sha256', {}).items():
        if sha256(ROOT / name) != expected:
            raise ValueError(f'Diagnostic instrumentation modified: {name}')
    return pins


def verify_selection():
    selection = json.loads((OUT / 'selection_manifest.json').read_text())
    receipt = json.loads((OUT / 'prepared_files.json').read_text())
    if receipt['selection_sha256'] != sha256(OUT / 'selection_manifest.json'):
        raise ValueError('Selection manifest changed after data preparation')
    for item in receipt['files']:
        if sha256(ROOT / item['local_path']) != item['sha256']:
            raise ValueError(f'Selected data modified: {item["source_path"]}')
    return selection
