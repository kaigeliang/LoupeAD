"""Seal the completed bounded screen after numerical and actual visual review."""
import csv
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/outputs/course_p3_af_v1'


def read(name):
    return json.loads((OUT / name).read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert not (OUT / 'completion_receipt.json').exists(), 'Already sealed'
    expected = {
        'input_audit.json': 'PASS', 'asset_audit.json': 'PASS',
        'score_receipt.json': 'SCORES_FROZEN_BEFORE_LABEL_EVALUATION',
        'evaluation_receipt.json': 'COMPLETE', 'independent_verification.json': 'PASS',
        'numeric_audit.json': 'PASS', 'strong_control_replay.json': 'PASS',
        'visibility_audit.json': 'COMPLETE', 'tests_receipt.json': 'PASS',
        'portable_collection_receipt.json': 'COMPLETE', 'report_receipt.json': 'COMPLETE',
        'visual_review_receipt.json': 'AGENT_VISUAL_REVIEW_COMPLETE',
        'synthetic_visual_receipt.json': 'AGENT_VISUALLY_REVIEWED_12_FIXED_SYNTHETIC_CASES',
        **{f'benchmark_{mode}_receipt.json': 'COMPLETE'
           for mode in ['dino', 'ac', 'joint', 'selective']},
        **{f'{stage}_complete.json': 'COMPLETE' for stage in ['ad', 'ac', 'banks', 'heads']},
    }
    for name, status in expected.items():
        assert read(name)['status'] == status, name
    protocol = read('execution_protocol.json')
    for name, digest in protocol['source_sha256'].items():
        assert sha(ROOT / name) == digest, name
    frozen = read('score_receipt.json')
    for name, key in [('scores.json.gz', 'scores_sha256'),
                      ('execution_protocol.json', 'protocol_sha256'),
                      ('normal_fits.json', 'fits_sha256'), ('thresholds.json', 'thresholds_sha256'),
                      ('raw_inventory.json.gz', 'raw_inventory_sha256')]:
        assert sha(OUT / name) == frozen[key], name
    evaluation = read('evaluation_receipt.json')
    for name, key in [('per_class.csv', 'per_class_sha256'), ('macro.json', 'macro_sha256'),
                      ('selective.csv', 'selective_sha256')]:
        assert sha(OUT / name) == evaluation[key], name
    assert evaluation['class_arm_rows'] == 1512 and evaluation['exact_repairs'] == 31
    assert read('tests_receipt.json')['tests'] == 7
    assert read('strong_control_replay.json')['rows'] == 72
    for name, count in [('per_class.csv', 1512), ('selective.csv', 576), ('ad_b2_control.csv', 72)]:
        with (OUT / name).open() as stream:
            assert sum(1 for _ in csv.DictReader(stream)) == count, name
    assert sha(OUT / 'README.md') == read('report_receipt.json')['report_sha256']
    for name in ['visual_review_receipt.json', 'synthetic_visual_receipt.json']:
        for page in read(name)['pages']:
            assert sha(OUT / page['path']) == page['sha256'], page
    for name, source, key in [
        ('report_receipt.json', 'scripts/course/report_p3_af.py', 'source_sha256'),
        ('evaluation_receipt.json', 'scripts/course/evaluate_p3_af.py', 'evaluator_sha256'),
        ('independent_verification.json', 'scripts/course/verify_p3_af.py', 'verifier_sha256'),
        ('numeric_audit.json', 'scripts/course/check_p3_af_numeric.py', 'source_sha256'),
        ('strong_control_replay.json', 'scripts/course/replay_p3_af_strong_control.py', 'source_sha256'),
    ]:
        assert sha(ROOT / source) == read(name)[key], source
    for stage in ['pipeline_exit.json', 'postprocess_exit.json']:
        receipt = json.loads((ROOT / 'runs/course_p3_af_v1' / stage).read_text())
        assert receipt['exit_code'] == 0, receipt
    processes = subprocess.check_output(['ps', 'auxww'], text=True).splitlines()
    # Exclude this finalizer and its invoking shell; match actual experiment script paths.
    active = [line for line in processes if 'python' in line and any(
        f'scripts/course/{name}' in line for name in
        ['run_p3_af.py', 'evaluate_p3_af.py', 'benchmark_p3_af.py', 'check_p3_af_numeric.py'])
        and 'bash -' not in line and 'sh -c' not in line]
    assert not active, active
    source_paths = set(protocol['source_sha256'])
    source_paths.update(str(p.relative_to(ROOT)) for p in (ROOT / 'scripts/course').glob('*p3_af*') if p.is_file())
    source_paths.update(['tests/test_p3_af_evaluation.py', 'docs/P3_AF_REPRODUCTION.md'])
    sources = {name: sha(ROOT / name) for name in sorted(source_paths)}
    excluded = {'artifact_manifest.json', 'completion_receipt.json'}
    artifacts = {str(p.relative_to(OUT)): sha(p) for p in sorted(OUT.rglob('*'))
                 if p.is_file() and p.name not in excluded and 'evaluation_parts' not in p.parts
                 and p.suffix != '.tmp'}
    manifest = {'status': 'SEALED', 'sha256': artifacts, 'source_sha256': sources,
                'excluded': ['artifact_manifest.json', 'completion_receipt.json', 'evaluation_parts/', '*.tmp']}
    (OUT / 'artifact_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    completion = {
        'status': 'COMPLETE_VERIFIED', 'completed_utc': datetime.now(timezone.utc).isoformat(),
        'execution_dates_local': ['2026-10-22', '2026-10-23'],
        'classes': protocol['classes'], 'seeds': protocol['seeds'], 'conditions': protocol['conditions'],
        'primary_metric_rows': 1512, 'predeclared_strong_control_rows': 72, 'selective_rows': 576,
        'tests': 7, 'exact_pixel_repairs': 31, 'scores_sha256': frozen['scores_sha256'],
        'artifact_manifest_sha256': sha(OUT / 'artifact_manifest.json'), 'artifacts': len(artifacts),
        'new_image_forwards_total': {'dino': 11760, 'ac': 3486}, 'backbone_updates': 0,
        'own_experiment_processes_remaining': active,
        'checks': expected, 'human_approval': False,
        'workflow_note': 'executed_finish_p3_af.sh archives the original successful driver; current driver adds replay guards and stops for visual review. Frozen scientific prediction sources unchanged.',
        'scope': 'Six-class exposed development screening only. No expansion, extra normal audit, independent confirmation, deployment replacement, course submission or publication.',
    }
    (OUT / 'completion_receipt.json').write_text(json.dumps(completion, indent=2) + '\n')
    print(json.dumps({'status': completion['status'], 'artifacts': len(artifacts),
                      'manifest_sha256': completion['artifact_manifest_sha256']}))


if __name__ == '__main__':
    main()
