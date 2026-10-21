"""Freeze CPU preparation receipt/assets; no torch import or inference."""
from pathlib import Path
import importlib.metadata
import platform
import subprocess
import importlib.util
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.diagnostics.common import ROOT, OUT, CONFIG, check_source_revisions, read_json, save_json, sha256


def main():
    config = check_source_revisions()
    weights = read_json(OUT / 'weights_receipt.json')
    assert weights['real_encoder_forward_calls'] == 0
    assert weights['anomalyclip']['prompt_strict_keys'] == 'all matched'
    assert all(weights['anomalyclip']['prompt_buffers_match_backbone'].values())
    paths = {CONFIG,
             ROOT / config['selection_manifest'],
             ROOT / 'research/outputs/p1_cpu_prep/prepared_files.json',
             ROOT / 'research/outputs/p1_cpu_prep/confirmation_reservation.json',
             ROOT / 'tests/test_three_model_diagnostics.py', ROOT / 'tests/test_p1_preparation.py',
             OUT / 'weights_receipt.json', OUT / 'data_receipt.json',
             OUT / 'official_source_search.json'}
    paths.update((ROOT / 'research/diagnostics').glob('*.py'))
    paths.update((ROOT / 'scripts/diagnostics').glob('*.py'))
    for item in config['models'].values():
        source = ROOT / item['source']
        subprocess.run(['git', '-C', str(source), 'diff', '--exit-code', 'HEAD', '--',
                        '*.py', '*.json', '*.yaml', 'README.md', 'train.sh', 'test.sh'], check=True)
        paths.update(p for p in source.rglob('*') if p.is_file() and '.git' not in p.parts
                     and (p.suffix in ['.py', '.json', '.yaml', '.gz'] or p.name in ['LICENSE', 'README.md', 'train.sh', 'test.sh']))
    paths.add(ROOT / config['models']['anomalyclip']['task_checkpoint'])
    paths.add(ROOT / config['models']['anomalyclip']['backbone'])
    # Retain all DINO/P1 code+weight pins and verify with the existing preflight.
    spec = importlib.util.spec_from_file_location('p2_p1_common', ROOT / 'scripts/p1/common.py')
    p1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p1)
    p1.require_pins()
    p1.verify_selection()
    paths.add(ROOT / 'research/outputs/p1_cpu_prep/asset_pins.json')
    paths.update(ROOT / item for item in read_json(OUT / 'data_receipt.json')['metadata_sha256'])
    packages = {d.metadata['Name']: d.version for d in importlib.metadata.distributions()}
    lock = ROOT / 'research/diagnostics/requirements-macos-arm64.lock.txt'
    lock.write_text('\n'.join(f'{k}=={v}' for k, v in sorted(packages.items(), key=lambda p:p[0].lower())) + '\n')
    paths.add(lock)
    save_json(OUT / 'asset_manifest.json', dict(
        schema='three-model-asset-manifest-v1',
        files=[dict(path=str(p.relative_to(ROOT)), bytes=p.stat().st_size, sha256=sha256(p)) for p in sorted(paths)],
        model_revisions={key: item['commit'] for key, item in config['models'].items()}))
    test_result = None
    xml_path = OUT / 'cpu_tests.xml'
    if xml_path.exists():
        suites = list(ET.parse(xml_path).getroot().iter('testsuite'))
        test_result = {key: sum(int(s.get(key, '0')) for s in suites)
                       for key in ['tests', 'failures', 'errors', 'skipped']}
    save_json(OUT / 'preparation_receipt.json', dict(
        status='CPU_PREPARED_WITH_REMP_TASK_WEIGHT_BLOCKER_WAIT_FOR_USER_GPU_COMMAND',
        goal='general improvement plugin; shared mechanism/effect unverified',
        model_readiness=dict(anomalydino='P1_CPU_PREPARED_WAIT_FOR_GPU_COMMAND',
                             anomalyclip='CPU_ASSETS_STRICT_LOADED_SCORE_INTERFACE_TESTED_WAIT_FOR_GPU_COMMAND',
                             remp_ad='DATA_BACKBONE_CODE_INTERFACE_PREPARED_BLOCKED_MISSING_TRAINED_PROJECTION'),
        actual_encoder_forwards=0, actual_gpu_jobs=0, actual_training_updates=0,
        actual_real_feature_extractions=0, actual_detector_metrics='NOT_RUN',
        cuda_runtime_verified=False, cuda_score_parity_verified=False,
        platform=platform.platform(), python=sys.version,
        new_dataset_images=0, confirmation_images_decoded=0,
        development_queries=96, calibration_normals=128, unique_reference_union=47,
        cpu_tests=test_result, asset_manifest_sha256=sha256(OUT / 'asset_manifest.json'),
        cpu_validation_note='17 unified +16 P1 in separate processes; combined single-thread 33 passed; uncapped combined process segfault recorded',
        unresolved=['ReMP-AD official trained projection checkpoint',
                    'User-selected CUDA host/runtime and explicit GPU command',
                    'Real-feature stage parity and shared failure mechanism',
                    'Pixel AP/AUPRO full reporting pipeline integration before formal evaluation']))
    print('Frozen CPU preparation; ReMP projection blocked; no inference or training')


if __name__ == '__main__':
    main()
