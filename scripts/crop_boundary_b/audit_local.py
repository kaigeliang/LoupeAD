"""Local environment and small-package audit; never constructs or runs a model."""
import argparse, hashlib, importlib.metadata, json, platform, shutil, subprocess, sys, tarfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / 'research/outputs/p3_crop_boundary_v1'
BUNDLE_SHA = '3fcf120a07c38950965f080be99017870996ab2a07ef51a44441a6b3a8100f03'

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()

def command(*args):
    p = subprocess.run(args, text=True, capture_output=True)
    return {'exit_code': p.returncode, 'stdout': p.stdout.strip(), 'stderr': p.stderr.strip()}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--assets', type=Path, required=True); ap.add_argument('--out', type=Path, required=True); args = ap.parse_args()
    assert not args.out.exists(), 'receipt already exists; preserve previous observation'
    import torch
    from PIL import Image
    versions = {}
    for package in ('numpy', 'scipy', 'Pillow', 'scikit-learn', 'matplotlib', 'opencv-python', 'torch', 'torchvision', 'timm', 'faiss-cpu', 'pytest'):
        try: versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: versions[package] = None
    assets = args.assets.resolve(); bundle = assets / 'bundle.tar.gz'
    partial = assets / 'bundle.tar.gz.part'
    if not bundle.exists():
        assert sha(partial) == BUNDLE_SHA
        partial.rename(bundle)
    assert sha(bundle) == BUNDLE_SHA
    data = assets / 'diagnostic'
    if not data.exists():
        with tarfile.open(bundle) as archive:
            members = archive.getmembers()
            for member in members:
                assert member.isfile() or member.isdir(), member.name
                assert not Path(member.name).is_absolute() and '..' not in Path(member.name).parts
            archive.extractall(data, members=members, filter='data')
    export = json.loads((EVIDENCE / 'evidence/crop6_shift_cpu_preflight_v1/data/export_receipt.json').read_text())
    checked = []; classes = {}; shape_counts = {}
    for rel, expected in sorted(export['rgb_sha256'].items()):
        p = data / rel; assert sha(p) == expected, rel
        with Image.open(p) as im:
            im.load(); width, height = im.size; mode = im.mode
        assert width > 0 and height > 0 and mode == 'RGB'
        cls = Path(rel).parts[1]; classes[cls] = classes.get(cls, 0) + 1
        key = f'{width}x{height}'; shape_counts[key] = shape_counts.get(key, 0) + 1
        checked.append({'path': rel, 'bytes': p.stat().st_size, 'sha256': expected, 'width': width, 'height': height})
    for rel, expected in export['export_sha256'].items(): assert sha(data / rel) == expected, rel
    assert len(checked) == 534
    receipt = {'evidence_id': 'CBB-LOCAL-001', 'evidence_type': 'OUR_EXPERIMENT', 'verification_status': 'VERIFIED', 'utc': datetime.now(timezone.utc).isoformat(), 'source_sha256': sha(Path(__file__)), 'handoff_commit': 'e0635e6f9d33eff81086d9a40507fd5ec0766f2c', 'environment': {'platform': platform.platform(), 'python': sys.version, 'executable': sys.executable, 'versions': versions, 'hardware': command('sysctl', '-n', 'hw.memsize', 'hw.logicalcpu', 'hw.model'), 'displays': command('system_profiler', 'SPDisplaysDataType'), 'disk_free_bytes': shutil.disk_usage(ROOT).free, 'torch_cuda_compiled': torch.version.cuda, 'cuda_available': torch.cuda.is_available(), 'mps_built': torch.backends.mps.is_built(), 'mps_available': torch.backends.mps.is_available(), 'nvidia_smi': shutil.which('nvidia-smi'), 'nvcc': shutil.which('nvcc')}, 'bundle': {'path': str(bundle), 'bytes': bundle.stat().st_size, 'sha256': BUNDLE_SHA}, 'assets_root': str(data), 'rgb_files_verified_and_decoded': len(checked), 'class_counts': classes, 'shape_counts': shape_counts, 'export_auxiliary_hashes': export['export_sha256'], 'rgb_inventory': checked, 'cuda_rebuild': 'BLOCKED: CUDA unavailable; MPS support is not CUDA producer compatibility. No model benchmark or forward executed.', 'limitations': ['Small diagnostic slices are selected development cases, not complete per-seed maps.', 'Original archive and remaining six-class originals not copied locally.', 'Foundation weight and official model source absent locally; their required hashes remain pinned by handoff; unused large assets not downloaded.'], 'server_operations': 'Read-only handoff listing and one small bundle download; baseline directories/processes not operated.'}
    args.out.parent.mkdir(parents=True, exist_ok=True); args.out.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: receipt[k] for k in ('evidence_id','verification_status','rgb_files_verified_and_decoded','class_counts','cuda_rebuild')}))

if __name__ == '__main__': main()
