"""CPU-only source/weight integrity and strict architecture load. NEVER calls forward."""
import importlib.metadata
import json
import os
import platform
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['XFORMERS_DISABLED'] = '1'

from common import ROOT, OUT, CONFIG, git_head, save_json, sha256


def main():
    sources = [
        ('AnomalyDINO', 'https://github.com/dammsi/AnomalyDINO',
         'b9d1c2648e3a5247437d4d953d907a8f3d994457',
         ['src/backbones.py', 'src/utils.py', 'src/detection.py', 'src/post_eval.py', 'LICENSE']),
        ('dinov2', 'https://github.com/facebookresearch/dinov2',
         '7764ea0f912e53c92e82eb78a2a1631e92725fc8',
         ['dinov2/hub/backbones.py', 'dinov2/hub/utils.py', 'dinov2/models/vision_transformer.py', 'LICENSE']),
        ('spot-diff', 'https://github.com/amazon-science/spot-diff',
         '2a692ab575001cbde74d402d897a7286086c6199',
         ['split_csv/1cls.csv', 'utils/prepare_data.py', 'LICENSE-DATASET']),
    ]
    code = []
    for name, url, expected, files in sources:
        path = ROOT / 'third_party' / name
        assert git_head(path) == expected
        # Full source-tree hashes also catch modifications in imported layers not listed above.
        files = sorted(set(files) | {str(p.relative_to(path)) for p in path.rglob('*.py') if '.git' not in p.parts})
        code.append(dict(repo=url, commit=expected, local_path=str(path.relative_to(ROOT)),
                         used_file_sha256={f: sha256(path / f) for f in files}))
    checkpoint = ROOT / 'weights/dinov2_vits14_pretrain.pth'
    expected_weight = 'b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9'
    assert checkpoint.stat().st_size == 88283115 and sha256(checkpoint) == expected_weight
    split = ROOT / 'third_party/spot-diff/split_csv/1cls.csv'
    own_code = sorted((ROOT / 'scripts/p1').glob('*.py'))
    pins = dict(code=code,
                checkpoint=dict(local_path=str(checkpoint.relative_to(ROOT)), sha256=expected_weight,
                                bytes=checkpoint.stat().st_size,
                                source_url='https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth',
                                backbone='dinov2_vits14', auxiliary_ad_training=False, pretraining='LVD-142M',
                                integrity='Official HTTPS asset + local frozen SHA; no publisher SHA independently available'),
                split_csv=dict(local_path=str(split.relative_to(ROOT)), sha256=sha256(split)),
                config=dict(local_path=str(CONFIG.relative_to(ROOT)), sha256=sha256(CONFIG)),
                instrumentation_sha256={str(p.relative_to(ROOT)): sha256(p) for p in own_code})
    save_json(OUT / 'asset_pins.json', pins)
    import torch
    torch.set_num_threads(2)
    sys.path.insert(0, str(ROOT / 'third_party/dinov2'))
    from dinov2.hub.backbones import dinov2_vits14
    model = dinov2_vits14(pretrained=False)
    forward_calls = []

    def forbid_forward(*args):
        forward_calls.append(1)
        raise RuntimeError('Model forward is forbidden during CPU preparation')

    model.register_forward_pre_hook(forbid_forward)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    result = model.load_state_dict(state, strict=True)
    assert not result.missing_keys and not result.unexpected_keys
    assert all(torch.isfinite(t).all().item() for t in state.values())
    assert {p.device.type for p in model.parameters()} == {'cpu'}
    packages = {d.metadata['Name']: d.version for d in importlib.metadata.distributions()}
    receipt = dict(status='CPU_STRUCTURE_AND_ASSETS_VERIFIED_WAIT_FOR_USER_GPU_COMMAND',
                   platform=platform.platform(), machine=platform.machine(), python=sys.version,
                   packages=dict(sorted(packages.items())), weight_sha256=expected_weight,
                   strict_state_dict='all keys matched', parameters=sum(p.numel() for p in model.parameters()),
                   model_devices=['cpu'], all_weight_tensors_finite=True, model_forward_calls=len(forward_calls),
                   gpu_api_calls=0, gpu_jobs_started=0, cuda_inference_verified=False,
                   note='CUDA/PyTorch Linux runtime must be checked on the user-selected host later; no remote GPU probe issued')
    save_json(OUT / 'environment_receipt.json', receipt)
    print(json.dumps({k: v for k, v in receipt.items() if k != 'packages'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
