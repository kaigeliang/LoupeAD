"""CPU integration checks for the two supplementary course baselines."""
import csv
import os
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch
from torch.nn import functional as F

from scripts import eval_part1_convae as ae
from scripts import eval_part2_anomalyclip as ac


@pytest.fixture
def data_root(tmp_path):
    root = tmp_path / 'data'
    category = root / 'sample'
    for folder in ('train/good', 'test/good', 'test/bad', 'ground_truth/bad'):
        (category / folder).mkdir(parents=True)
    for i in range(10):
        Image.new('RGB', (48, 32), (32 + i,) * 3).save(category / 'train/good' / f'{i}.png')
    for i in range(2):
        rgb = np.full((32, 48, 3), 34 + i, dtype=np.uint8)
        Image.fromarray(rgb).save(category / 'test/good' / f'{i}.png')
        mask = np.zeros((32, 48), dtype=np.uint8)
        mask[8:24, 12:36] = 255
        rgb[mask > 0] = 250
        Image.fromarray(rgb).save(category / 'test/bad' / f'{i}.png')
        Image.fromarray(mask).save(category / 'ground_truth/bad' / f'{i}_mask.png')
    return root


def read_result(path):
    with path.open() as stream:
        row, = csv.DictReader(stream)
    assert row['category'] == 'sample'
    for metric in ('image_auroc', 'image_ap', 'q95_recall', 'q95_fpr', 'pixel_auroc', 'pixel_ap', 'aupro_030'):
        assert 0 <= float(row[metric]) <= 100 + 1e-6
    return row


def test_convae_architecture_and_split():
    model = ae.ConvAE().eval()
    assert sum(p.numel() for p in model.parameters()) == 348139
    with torch.inference_mode():
        result = model(torch.rand(1, 3, 448, 448))
    assert result.shape == (1, 3, 448, 448) and 0 <= result.min() <= result.max() <= 1
    pool = list(range(8))
    fit, val = ae.split_normals(pool, 2, 17)
    assert not set(fit).intersection(val) and sorted(fit + val) == pool
    assert (fit, val) == ae.split_normals(pool, 2, 17)
    with pytest.raises(ValueError, match='fit image'):
        ae.split_normals(pool, len(pool), 17)


def test_convae_cli_training(data_root, tmp_path):
    out = tmp_path / 'ae.csv'
    subprocess.run([sys.executable, ae.__file__, '--dataset', 'custom', '--data-root', str(data_root),
                    '--device', 'cpu', '--n-cal', '2', '--n-val', '2', '--batch-size', '2',
                    '--min-epochs', '2', '--max-epochs', '2', '--eval-pixel', '--checkpoint-dir', str(tmp_path),
                    '--output-csv', str(out)], check=True, env={**os.environ, 'OMP_NUM_THREADS': '1'})
    row = read_result(out)
    assert [int(row[k]) for k in ('n_cal', 'n_val', 'n_fit', 'n_test', 'parameters')] == [2, 2, 6, 4, 348139]
    checkpoint = torch.load(tmp_path / 'sample_best.pth', map_location='cpu', weights_only=True)
    assert 1 <= checkpoint['epoch'] == int(row['best_epoch']) <= 2
    assert checkpoint['normal_validation_mse'] == float(row['normal_validation_mse'])
    ae.ConvAE().load_state_dict(checkpoint['model'], strict=True)


@pytest.mark.parametrize('size', [448, 518])
def test_anomalyclip_pipeline(data_root, tmp_path, monkeypatch, size):
    # Replace only upstream objects/weights. Exercise the CLI, prompt encoding,
    # preprocessing, both readouts, calibration, pixel grid and CSV writer.
    calls = []

    class Visual(torch.nn.Module):
        def DAPM_replace(self, DPAM_layer):
            assert DPAM_layer == 20

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.visual = Visual()

        def encode_text_learn(self, *_):
            calls.append('text')
            return torch.eye(2)

        def encode_image(self, image, layers, DPAM_layer):
            assert image.shape == (1, 3, size, size) and layers == [24] and DPAM_layer == 20
            assert image.min() < 0  # CLIP RGB normalization
            peak = image.amax().view(1)
            global_token = torch.stack((-peak, peak), dim=-1)
            gray = F.adaptive_avg_pool2d(image.mean(dim=1), (16, 16)).flatten(1)
            patches = torch.stack((-gray, gray), dim=-1)
            return global_token, [torch.cat((global_token[:, None], patches), dim=1)]

    class Prompt(torch.nn.Module):
        def __init__(self, model, details):
            super().__init__()
            assert details == dict(Prompt_length=12, learnabel_text_embedding_depth=9, learnabel_text_embedding_length=4)

        def forward(self, cls_id):
            assert cls_id is None
            return (), (), ()

    def similarity_map(scores, output_size):
        assert scores.shape == (1, 256, 2) and output_size == size
        coarse = scores.transpose(1, 2).reshape(1, 2, 16, 16)
        return F.interpolate(coarse, size=(size, size), mode='bilinear', align_corners=False).permute(0, 2, 3, 1)

    repo = tmp_path / 'checkout'
    (repo / 'AnomalyCLIP_lib').mkdir(parents=True)
    (repo / 'AnomalyCLIP_lib/build_model.py').touch()
    lib = ModuleType('AnomalyCLIP_lib')
    lib.compute_similarity = lambda patch, text: ((patch @ text.T / 0.07).softmax(dim=-1), None)
    lib.get_similarity_map = similarity_map
    build = ModuleType('AnomalyCLIP_lib.build_model')
    build.build_model = lambda name, state, details: Model()
    prompts = ModuleType('prompt_ensemble')
    prompts.AnomalyCLIP_PromptLearner = Prompt
    for module in (lib, build, prompts):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(sys, 'path', list(sys.path))
    monkeypatch.setattr(torch.jit, 'load', lambda *a, **kw: torch.nn.Identity())
    ckpt = repo / ac.DEFAULT_PROMPT
    ckpt.parent.mkdir(parents=True)
    torch.save({'prompt_learner': {}}, ckpt)
    out = tmp_path / 'ac.csv'
    monkeypatch.setattr(sys, 'argv', [ac.__file__, '--anomalyclip-repo', str(repo), '--clip-weights', 'mock.pt',
                        '--no-verify-hashes', '--data-root', str(data_root), '--dataset', 'custom', '--device', 'cpu',
                        '--image-size', str(size), '--n-cal', '10', '--eval-pixel', '--output-csv', str(out)])
    ac.main()
    row = read_result(out)
    assert calls == ['text'] and row['image_size'] == str(size)
    assert row['n_references'] == '0' and row['n_cal'] == '10'
    assert float(row['image_auroc']) == float(row['image_ap']) == 100
    assert float(row['pixel_auroc']) > 95 and float(row['pixel_ap']) > 90


def test_anomalyclip_rejects_wrong_checkpoint(tmp_path):
    weights = tmp_path / 'wrong.pt'
    weights.write_bytes(b'wrong checkpoint')
    args = SimpleNamespace(anomalyclip_repo=tmp_path, clip_weights=weights, prompt_checkpoint=None, no_verify_hashes=False)
    with pytest.raises(ValueError, match='SHA-256 mismatch'):
        ac.load_scorer(args)
