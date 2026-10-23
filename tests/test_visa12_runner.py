"""CPU checks for isolated baseline provenance, parity gating, and resume safety."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_runner(path, name):
    spec = importlib.util.spec_from_file_location(name, ROOT/path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def runner(tmp_path, monkeypatch):
    r = load_runner('scripts/visa12/run_baselines.py', 'visa12_runner_test')
    monkeypatch.setattr(r, 'RUN', tmp_path)
    monkeypatch.setattr(r, 'IDENTITY', {'identity_sha256': 'fixture-code-data-weights'})
    monkeypatch.setattr(r, 'progress', lambda *a, **kw: None)
    return r


def sample(image='normal.JPG', role='calibration', label=0):
    return dict(image=image, role=role, label=label, class_name='pcb1')


def test_parity_selection_excludes_test_even_when_manifest_test_is_first(runner):
    test = sample('anomalous.JPG', 'test', 1)
    normal = sample()
    m = {'samples': [test, normal, sample('normal2.JPG')]}
    runner.NORMAL_ONLY = True
    assert runner.selected(m, 'pcb1') == [normal]
    runner.NORMAL_ONLY = False
    assert runner.selected(m, 'pcb1') == [normal, m['samples'][2], test]
    with pytest.raises(ValueError, match='Invalid normal calibration'):
        runner.selected({'samples': [test, sample(label=1)]}, 'pcb1')


def test_prediction_resume_rejects_changed_identity_and_array(runner):
    s = sample()
    runner.export('fixture', s, np.zeros((448, 448)), .2, {})
    assert runner.output_exists('fixture', 'pcb1', s['image'])
    old = runner.IDENTITY
    runner.IDENTITY = {'identity_sha256': 'different-inputs'}
    with pytest.raises(RuntimeError, match='identity mismatch'):
        runner.output_exists('fixture', 'pcb1', s['image'])
    runner.IDENTITY = old
    array = runner.RUN/'predictions'/'fixture'/'pcb1'/f'{runner.key(s["image"])}.npz'
    array.write_bytes(b'corrupt')
    with pytest.raises(RuntimeError, match='Corrupt existing'):
        runner.output_exists('fixture', 'pcb1', s['image'])


def test_orphan_array_is_not_silently_overwritten(runner):
    p = runner.RUN/'predictions'/'fixture'/'pcb1'/f'{runner.key("normal.JPG")}.npz'
    p.parent.mkdir(parents=True)
    p.write_bytes(b'unidentified old file')
    with pytest.raises(RuntimeError, match='Orphan prediction'):
        runner.export('fixture', sample(), np.zeros((448, 448)), .1, {})
    assert p.read_bytes() == b'unidentified old file'


def test_class_receipt_requires_all_outputs(runner):
    with pytest.raises(RuntimeError, match='Incomplete class'):
        runner.class_complete('ad', 'pcb1', ['fixture'], [sample()])
    assert not runner.phase_path('ad', 'pcb1').exists()
    runner.export('fixture', sample(), np.zeros((448, 448)), .2, {})
    runner.class_complete('ad', 'pcb1', ['fixture'], [sample()])
    record = json.loads(runner.phase_path('ad', 'pcb1').read_text())
    assert record['predictions'] == 1 and record['scope'] == 'full'
    assert record['identity_sha256'] == runner.identity_sha()


def test_full_stage_parity_gate_requires_every_class_and_same_identity(runner):
    path = runner.RUN/'ad_common448_parity.json'
    with pytest.raises(RuntimeError, match='must pass first'):
        runner.check_parity_gate('ad', 'common448', ['pcb1'])
    runner.save_parity(path, [dict(class_name='pcb1', role='calibration', label=0,
                                   image='normal.JPG', faiss_vs_torch_max_abs=0., tolerance=2e-5)])
    runner.check_parity_gate('ad', 'common448', ['pcb1'])
    with pytest.raises(RuntimeError, match='must pass first'):
        runner.check_parity_gate('ad', 'common448', ['pcb1', 'pcb2'])
    runner.IDENTITY = {'identity_sha256': 'changed-code'}
    with pytest.raises(RuntimeError, match='identity mismatch'):
        runner.check_parity_gate('ad', 'common448', ['pcb1'])


def test_complete_ad_resume_does_not_load_model(runner, monkeypatch):
    cid = runner.config_id('ad', 'common448', 1, 17)
    s = sample()
    runner.export(cid, s, np.zeros((448, 448)), 0., {})
    runner.save_parity(runner.RUN/'ad_common448_parity.json', [dict(class_name='pcb1')])
    monkeypatch.setattr(runner, 'load_dino', lambda: pytest.fail('Completed class loaded model'))
    runner.run_ad({'shots': [1], 'seeds': [17]}, {'classes': {'pcb1': {}}, 'samples': [s]}, 'common448')
    assert json.loads((runner.RUN/'ad_common448_complete.json').read_text())['status'] == 'COMPLETE'


@pytest.mark.parametrize('changes', [
    {'role': 'test'}, {'label': 1}, {'faiss_vs_torch_max_abs': 3e-5},
    {'image': 'not-in-calibration.JPG'},
])
def test_gate_rejects_failed_or_test_based_parity(runner, changes):
    record = dict(class_name='pcb1', role='calibration', label=0,
                  image='normal.JPG', faiss_vs_torch_max_abs=0., tolerance=2e-5)
    record.update(changes)
    runner.save_parity(runner.RUN/'ad_common448_parity.json', [record])
    with pytest.raises(RuntimeError):
        runner.check_parity_gate('ad', 'common448', {'pcb1': {'calibration': ['normal.JPG']}})


def test_checkpoint_and_rgb_caches_reject_tampering(runner):
    import torch
    checkpoint = runner.RUN/'checkpoint.pth'
    runner.save_checkpoint(checkpoint, {'model': {'x': torch.zeros(1)}})
    assert runner.load_checkpoint(checkpoint, weights_only=True)['model']['x'].item() == 0
    checkpoint.write_bytes(b'changed')
    with pytest.raises(RuntimeError, match='Checkpoint hash mismatch'):
        runner.load_checkpoint(checkpoint, weights_only=True)
    p = runner.RUN/'rgb448'/f'{runner.key("normal.JPG")}.npy'
    p.parent.mkdir()
    np.save(p, np.zeros((448, 448, 3), dtype=np.uint8))
    runner.signed_save(p.with_suffix('.json'), dict(image='normal.JPG', array_sha256=runner.sha(p)))
    assert runner.cached_rgb('normal.JPG').shape == (448, 448, 3)
    np.save(p, np.ones((448, 448, 3), dtype=np.uint8))
    with pytest.raises(RuntimeError, match='RGB cache hash/key mismatch'):
        runner.cached_rgb('normal.JPG')


def test_template_arithmetic_matches_frozen_six_class_runner(runner, monkeypatch):
    """Same synthetic normal tensors; no dataset, GPU, or test label is consumed."""
    old = load_runner('scripts/course/run_baselines.py', 'legacy_runner_parity_test')
    rng = np.random.default_rng(12)
    images = {x: rng.integers(0, 255, (448, 448, 3), dtype=np.uint8)
              for x in ['r0', 'r1', 'r2', 'r3', 'normal.JPG']}
    m = {'classes': {'pcb1': {'references': {'17': {'4': ['r0', 'r1', 'r2', 'r3']}}}},
         'samples': [sample()]}
    expected = {}
    monkeypatch.setattr(old, 'RUN', runner.RUN/'legacy')
    monkeypatch.setattr(old, 'cached_rgb', images.__getitem__)
    monkeypatch.setattr(old, 'output_exists', lambda *a: False)
    monkeypatch.setattr(old, 'progress', lambda *a, **kw: None)
    monkeypatch.setattr(old, 'export', lambda cid, s, a, score, *args, **kw:
                        expected.update({cid: (a.copy(), score)}))
    old.run_template({}, m)
    monkeypatch.setattr(runner, 'cached_rgb', images.__getitem__)
    runner.run_template({}, m)
    for cid, (amap, score) in expected.items():
        dest = runner.RUN/'predictions'/cid/'pcb1'/runner.key('normal.JPG')
        with np.load(dest.with_suffix('.npz')) as z:
            assert np.array_equal(z['map'], amap.astype(np.float32))
        assert json.loads(dest.with_suffix('.json').read_text())['score'] == score
