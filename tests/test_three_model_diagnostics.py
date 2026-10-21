"""Synthetic score-path and preparation tests. No learned encoder execution."""
from pathlib import Path
import importlib.util
import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.diagnostics.common import load_official, read_json
from research.diagnostics.adapters import anomalyclip_encoded, ac_lib, remp_encoded, remp_retrieval, remp_scoring
from research.diagnostics.interface import DiagnosticRecord, finalize_remp_cohort, wrap_anomalydino


@pytest.fixture(autouse=True)
def synthetic_cpu():
    torch.set_num_threads(2)
    torch.manual_seed(19)


def test_ac_matches_pinned_official_score_path():
    lib = ac_lib()
    image = torch.randn(1, 8)
    patches = [torch.randn(1, 10, 8), torch.randn(1, 10, 8)]
    text = F.normalize(torch.randn(1, 2, 8), dim=-1)
    r = anomalyclip_encoded('synthetic', image, patches, text, {'input_hw': [18, 18]}, 18, 4)
    g = image / image.norm(dim=-1, keepdim=True)
    expected_score = ((g @ text.permute(0, 2, 1)) / .07).softmax(-1)[0, 0, 1]
    maps = []
    for p in patches:
        sim, _ = lib.compute_similarity(p / p.norm(dim=-1, keepdim=True), text[0])
        sm = lib.get_similarity_map(sim[:, 1:, :], 18)
        maps.append((sm[..., 1] + 1 - sm[..., 0]) / 2)
    pre = torch.stack(maps).sum(0)[0].numpy()
    np.testing.assert_allclose(r.maps['prepost'], pre, atol=1e-7)
    np.testing.assert_allclose(r.maps['post'], gaussian_filter(pre, 4), atol=1e-7)
    assert r.image_scores['official'] == float(expected_score)
    no_smooth = anomalyclip_encoded('synthetic', image, patches, text, {'input_hw': [18, 18]}, 18, 0)
    assert r.image_scores['official'] == no_smooth.image_scores['official']


def retrieval_fixture(k=2):
    query = [torch.randn(1, 10, 8), torch.randn(1, 10, 8)]
    bank = [torch.randn(k * 9, 8), torch.randn(k * 9, 8)]
    cls = [torch.randn(k, 8), torch.randn(k, 8)]
    return query, bank, cls


@pytest.mark.parametrize('k', [1, 2, 4])
def test_remp_retrieval_matches_official_and_tracks_sources(k):
    q, bank, cls = retrieval_fixture(k)
    ids = [f'ref{i}' for i in range(k)]
    ours = remp_retrieval(q, bank, cls, ids, .72, 18)
    official = load_official('p2_remp_ictr', ROOT / 'third_party/ReMP-AD/modules/ICTR.py')
    args = SimpleNamespace(lambd=.72, image_size=18, device='cpu', model='ViT-L-14-336', k_shot=k)
    expected = official.ICTR([p.clone() for p in q], {'x': [p.clone() for p in bank]},
                             {'x': [p.clone() for p in cls]}, ['x'], args)
    np.testing.assert_allclose(ours['prepost_layers'], np.stack(expected)[:, 0], atol=1e-6)
    assert ours['gpr_reference_mass'].shape == (2, k, 3, 3)
    idx = ours['nn_bank_index']
    assert idx.min() >= 0 and idx.max() < k * 9
    for i, (p, mem) in enumerate(zip(q, bank)):
        direct = (F.normalize(mem, dim=-1) @ F.normalize(p[0, 1:], dim=-1).T).argmax(0)
        np.testing.assert_array_equal(idx[i].ravel(), direct.numpy())


def test_remp_full_synthetic_score_path_matches_official():
    q, bank, cls = retrieval_fixture(2)
    weighted = [torch.randn(1, 10, 8), torch.randn(1, 10, 8)]
    g = torch.randn(1, 6)
    text = F.normalize(torch.randn(1, 6, 2), dim=1)
    proj_cls = load_official('p2_remp_projection', ROOT / 'third_party/ReMP-AD/model.py').LinearLayer
    projection = proj_cls(8, 6, 2, 'ViT-L-14-336')  # Synthetic scoring test ONLY.
    r = remp_encoded('synthetic', g, weighted, q, text, projection, bank, cls,
                     ['ref0', 'ref1'], {'input_hw': [18, 18]}, 18, mask_topk=3)
    sc = remp_scoring()
    vpk = sc.VPKscoring(torch.stack(weighted, 1)[:, :, 1:, :], topk=3)
    ps = [F.normalize(p, dim=-1) for p in projection([p.clone() for p in weighted])]
    lpk = sc.LPKscoring(ps, text)
    region = sc.genregion_feature(ps, vpk, lpk, 'cpu')
    vl = sc.VL_seg(ps, text, region, 18, .2)
    ictr = load_official('p2_remp_ictr', ROOT / 'third_party/ReMP-AD/modules/ICTR.py')
    args = SimpleNamespace(lambd=.72, image_size=18, device='cpu', model='ViT-L-14-336', k_shot=2)
    mem = ictr.ICTR([p.clone() for p in q], {'x': [p.clone() for p in bank]},
                     {'x': [p.clone() for p in cls]}, ['x'], args)
    expected = sum(m[0, 1].detach().numpy() for m in vl) + sum(m[0] for m in mem)
    np.testing.assert_allclose(r.maps['post'], expected, atol=1e-6)
    assert r.image_scores['official'] is None  # Requires category cohort.
    assert r.metadata['reference_ids'] == ['ref0', 'ref1']


def test_missing_remp_projection_refused():
    with pytest.raises(ValueError, match='MISSING_OFFICIAL_TRAINED_PROJECTION'):
        remp_encoded('x', None, None, None, None, None, None, None, [], {})


def test_cohort_normalization_batch_dependency_and_constant_refusal():
    g = [.2, .7, .4]
    m = [3, 8, 4]
    out = finalize_remp_cohort(g, m, ['a', 'b', 'c'])
    np.testing.assert_allclose(out, .5 * (np.asarray(g) + (np.asarray(m) - 3) / 5))
    changed = finalize_remp_cohort([.4, .2, .7], [4, 0, 100], ['c', 'd', 'e'])
    assert out[2] != changed[0]
    with pytest.raises(ValueError, match='UNDEFINED'):
        finalize_remp_cohort([.2, .3], [4, 4], ['a', 'b'])


def test_export_roundtrip_and_gt_separation(tmp_path):
    record = wrap_anomalydino('synthetic', {'original_hw': [4, 4]}, np.ones((2, 2)),
                              np.ones((2, 2)), np.ones((4, 4)), 1.,
                              {'reference_index': np.zeros((2, 2), dtype=int)})
    record.export(tmp_path / 'record')
    with np.load(tmp_path / 'record/stages.npz', allow_pickle=False) as arrays:
        assert arrays['map__post'].shape == (4, 4)
    assert json.loads((tmp_path / 'record/record.json').read_text())['model'] == 'anomalydino'
    record.metadata['label'] = 1
    with pytest.raises(ValueError, match='ground truth'):
        record.validate()


def test_official_ac_remp_dataset_ids_agree_without_forward():
    view = ROOT / 'data/visa_three_model'
    ac = load_official('p2_ac_dataset', ROOT / 'third_party/AnomalyCLIP/dataset.py')
    remp = load_official('p2_remp_dataset', ROOT / 'third_party/ReMP-AD/dataset.py')
    a = ac.Dataset(str(view), None, None, 'visa')
    b = remp.VisaDataset(str(view), None, None)
    assert len(a) == len(b) == 96
    assert [x['img_path'] for x in a.data_all] == [x['img_path'] for x in b.data_all]
    assert set(b.get_cls_names()) == {'pcb1', 'macaroni1', 'capsules', 'cashew'}
    # AC obj_list is hardcoded to twelve categories; shared runner must use manifest.
    assert len(a.obj_list) == 12
    assert 'train' not in read_json(view / 'meta.json')


def test_ac_remp_preprocessing_matches_official_on_selected_image():
    from PIL import Image
    from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize, InterpolationMode
    sys.path.insert(0, str(ROOT / 'third_party/AnomalyCLIP'))
    utils = load_official('p2_ac_utils', ROOT / 'third_party/AnomalyCLIP/utils.py')
    remp = load_official('open_clip', ROOT / 'third_party/ReMP-AD/open_clip/__init__.py', True)
    ac_pre, _ = utils.get_transform(SimpleNamespace(image_size=518))
    remp_pre = remp.image_transform(518, False)
    sample = read_json(ROOT / 'data/visa_three_model/meta.json')['test']['pcb1'][0]
    with Image.open(ROOT / 'data/visa_three_model' / sample['img_path']) as im:
        a, b = ac_pre(im), remp_pre(im)
    assert a.shape == b.shape == (3, 518, 518)
    torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_default_entry_refuses_before_torch_import(tmp_path):
    (tmp_path / 'torch.py').write_text("raise RuntimeError('TORCH_IMPORTED')\n")
    import os
    env = dict(os.environ, PYTHONPATH=str(tmp_path))
    result = subprocess.run([sys.executable, str(ROOT / 'scripts/diagnostics/preflight.py')],
                             capture_output=True, text=True, env=env)
    assert result.returncode != 0
    assert 'WAIT_FOR_USER_GPU_COMMAND' in result.stderr
    assert 'TORCH_IMPORTED' not in result.stderr


@pytest.mark.parametrize('model', ['anomalyclip', 'remp_ad'])
def test_encoder_context_stays_closed_and_budgets_are_finite(model):
    from research.diagnostics.extractors import EncoderContext
    context = EncoderContext(model)
    with pytest.raises(RuntimeError, match='WAIT_FOR_NEW_USER_GPU_COMMAND'):
        context.reserve(image=1)
    # Tests context accounting only, without constructing or probing a GPU model.
    context = EncoderContext(model, user_command='SYNTHETIC_TEST_ONLY',
                             gpu_execution_explicitly_enabled=True, max_image_forwards=2,
                             max_text_forwards=1, wallclock_cap_seconds=1)
    context.reserve(image=2, text=1)
    with pytest.raises(RuntimeError, match='FORWARD_BUDGET'):
        context.reserve(image=1)


def test_shared_preflight_does_not_import_torch(tmp_path):
    (tmp_path / 'torch.py').write_text("raise RuntimeError('TORCH_IMPORTED')\n")
    import os
    env = dict(os.environ, PYTHONPATH=str(tmp_path))
    result = subprocess.run([sys.executable, str(ROOT / 'scripts/diagnostics/preflight.py'), '--preflight'],
                             capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stderr
    assert 'WAIT_FOR_USER_GPU_COMMAND' in result.stdout


def test_component_evaluation_keeps_missing_components_and_normal_threshold():
    from research.diagnostics.evaluate import component_signal, normal_only_threshold
    score = np.arange(9).reshape(3, 3)
    occupancy = np.zeros((3, 3))
    occupancy[2, 2] = .01
    result = component_signal(score, occupancy, np.ones((3, 3), dtype=bool))
    assert result['occupied_cells'] == 1
    assert result['background_percentile'] == 1
    assert component_signal(score, occupancy * 0, occupancy == 0)['status'] == 'NO_COMPONENT_CELL_AFTER_GEOMETRY'
    assert normal_only_threshold(np.arange(32)) == 31
    assert normal_only_threshold([1]) == float('inf')


def test_cpu_loaders_freeze_models_without_real_encoder_forward(monkeypatch):
    from research.diagnostics.loaders import load_anomalyclip_cpu, load_remp_cpu
    import importlib
    ac_lib()
    official = importlib.import_module('AnomalyCLIP_lib.AnomalyCLIP')
    def forbidden(*args, **kwargs):
        raise AssertionError('Real encoder executed during preparation')
    monkeypatch.setattr(official.AnomalyCLIP, 'encode_image', forbidden)
    monkeypatch.setattr(official.AnomalyCLIP, 'encode_text_learn', forbidden)
    monkeypatch.setattr(official.VisionTransformer, 'forward', forbidden)
    monkeypatch.setattr(official.Transformer, 'forward', forbidden)
    model, prompt = load_anomalyclip_cpu()
    assert {p.device.type for p in model.parameters()} == {'cpu'}
    assert not any(p.requires_grad for p in model.parameters())
    assert not any(p.requires_grad for p in prompt.parameters())
    with pytest.raises(RuntimeError, match='MISSING_OFFICIAL_TRAINED_PROJECTION'):
        load_remp_cpu()


def test_remp_reference_encoder_gate_precedes_cuda_autocast(monkeypatch):
    from research.diagnostics.extractors import EncoderContext, remp_references
    def forbidden(*args, **kwargs):
        raise AssertionError('CUDA context entered without user command')
    monkeypatch.setattr(torch, 'autocast', forbidden)
    with pytest.raises(RuntimeError, match='WAIT_FOR_NEW_USER_GPU_COMMAND'):
        remp_references(None, [], [], EncoderContext('remp_ad'))
