"""CPU-only registered-parameter inventory; no forward, calibration or scoring.

Construct the same pinned AC/DINO backbones on CPU. Prompt constructor invokes
an embedding lookup, so classify its checkpoint keys by the pinned source's
explicit Parameter/ModuleList/register_buffer declarations instead.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/outputs/course_p3_crossmodel_v1/model_inventory.json'
CHECKPOINTS = {
    'weights/dinov2_vits14_pretrain.pth': 'b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9',
    'weights/ViT-L-14-336px.pt': '3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02',
    'third_party/AnomalyCLIP/checkpoints/9_12_4_multiscale_visa/epoch_15.pth': '415c5dcb52668b8c33fb9c1a351c686d632b919df5b384d63fa9ce7a2338ced4',
}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def tensors_inventory(items):
    items = list(items)
    unique, aliases, names = {}, [], {}
    for name, tensor in items:
        assert tensor.device.type == 'cpu', (name, tensor.device)
        if id(tensor) in unique:
            aliases.append({'alias': name, 'canonical': names[id(tensor)]})
        else:
            unique[id(tensor)] = tensor
            names[id(tensor)] = name
    return {
        'unique_tensors': len(unique),
        'numel': sum(t.numel() for t in unique.values()),
        'bytes': sum(t.numel() * t.element_size() for t in unique.values()),
        'aliases': aliases,
        'dtypes': sorted({str(t.dtype) for t in unique.values()}),
        'tensors': [{'name': names[key], 'shape': list(tensor.shape), 'numel': tensor.numel(),
                     'bytes': tensor.numel() * tensor.element_size(), 'dtype': str(tensor.dtype)}
                    for key, tensor in unique.items()],
    }


def module_inventory(module):
    return {
        'parameters': tensors_inventory(module.named_parameters(remove_duplicate=False)),
        'registered_buffers': tensors_inventory(module.named_buffers(remove_duplicate=False)),
        'trainable_parameters': sum(p.numel() for p in module.parameters() if p.requires_grad),
        'counting': 'Registered parameters deduplicated by object identity; buffers separate; no activations, optimizer states or CUDA context',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError("Launch with CUDA_VISIBLE_DEVICES='' before importing torch")
    for path, expected in CHECKPOINTS.items():
        assert sha(ROOT / path) == expected, path
    source_files = [
        'scripts/course/inventory_p3_crossmodel_models.py', 'research/course/models.py',
        'research/course/source_snapshots.json', 'scripts/p1/run_diagnostic.py',
        'third_party/AnomalyCLIP/prompt_ensemble.py',
        'third_party/AnomalyCLIP/AnomalyCLIP_lib/build_model.py',
        'third_party/AnomalyCLIP/AnomalyCLIP_lib/AnomalyCLIP.py',
        'third_party/dinov2/dinov2/hub/backbones.py',
        'research/outputs/course_p1p2/benchmarks/benchmark_ad_common448.json',
        'research/outputs/course_p1p2/benchmarks/benchmark_ac_common448.json',
    ]
    sources = {name: sha(ROOT / name) for name in source_files}
    snapshots = read(ROOT / 'research/course/source_snapshots.json')
    for name, source in snapshots.items():
        for path, expected in source['files'].items():
            assert sha(ROOT / 'third_party' / name / path) == expected, (name, path)
    if args.output.exists():
        previous = read(args.output)
        assert previous['checkpoint_sha256'] == CHECKPOINTS
        assert previous['source_sha256'] == sources
        print(json.dumps({'status': 'EXISTING_INVENTORY_VERIFIED', 'sha256': sha(args.output)}))
        return

    import torch
    torch.set_num_threads(2)
    assert not torch.cuda.is_initialized()
    forward_calls = []

    def forbid_forward(module, inputs):
        forward_calls.append(type(module).__name__)
        raise RuntimeError('No module forward is allowed in the inventory')

    hook = torch.nn.modules.module.register_module_forward_pre_hook(forbid_forward)
    sys.path.insert(0, str(ROOT / 'third_party/AnomalyCLIP'))
    from AnomalyCLIP_lib.build_model import build_model
    start = time.monotonic()
    archive = torch.jit.load(str(ROOT / 'weights/ViT-L-14-336px.pt'), map_location='cpu')
    state = dict(archive.state_dict())
    del archive
    details = {'Prompt_length': 12, 'learnabel_text_embedding_depth': 9,
               'learnabel_text_embedding_length': 4}
    model = build_model('ViT-L/14@336px', state, details).float().eval().requires_grad_(False)
    del state
    model.visual.DAPM_replace(DPAM_layer=20)
    model.eval().requires_grad_(False)
    ac = module_inventory(model)
    ac['visual_parameters'] = tensors_inventory(model.visual.named_parameters(remove_duplicate=False))
    ac['construction_seconds_cpu'] = time.monotonic() - start
    del model
    gc.collect()

    prompt_state = torch.load(ROOT / 'third_party/AnomalyCLIP/checkpoints/9_12_4_multiscale_visa/epoch_15.pth',
                              map_location='cpu', weights_only=True)['prompt_learner']
    parameter_keys = {'ctx_pos', 'ctx_neg'}
    for i in range(8):
        parameter_keys.update({f'compound_prompts_text.{i}', f'compound_prompt_projections.{i}.weight',
                               f'compound_prompt_projections.{i}.bias'})
    buffer_keys = {'token_prefix_pos', 'token_suffix_pos', 'token_prefix_neg', 'token_suffix_neg',
                   'tokenized_prompts_pos', 'tokenized_prompts_neg'}
    assert set(prompt_state) == parameter_keys | buffer_keys, set(prompt_state) ^ (parameter_keys | buffer_keys)
    assert all(prompt_state[key].is_floating_point() for key in parameter_keys)
    prompt = {
        'parameters': tensors_inventory((key, prompt_state[key].float()) for key in sorted(parameter_keys)),
        'registered_buffers': tensors_inventory((key, prompt_state[key]) for key in sorted(buffer_keys)),
        'counting': 'Exact checkpoint key classification from pinned prompt_ensemble.py; constructor not called because it contains token_embedding forward; parameter storage converted to float32 as in course loader',
        'expected_parameter_keys': sorted(parameter_keys), 'expected_buffer_keys': sorted(buffer_keys),
        'trainable_parameters_during_this_experiment': 0,
    }
    del prompt_state
    gc.collect()

    sys.path.insert(0, str(ROOT / 'third_party/dinov2'))
    from dinov2.hub.backbones import dinov2_vits14
    start = time.monotonic()
    model = dinov2_vits14(pretrained=False)
    state = torch.load(ROOT / 'weights/dinov2_vits14_pretrain.pth', map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    model.float().eval().requires_grad_(False)
    dino = module_inventory(model)
    dino['construction_seconds_cpu'] = time.monotonic() - start
    del model, state
    gc.collect()
    hook.remove()
    assert forward_calls == [] and not torch.cuda.is_initialized()

    benchmark = read(ROOT / 'research/outputs/course_p1p2/benchmarks/benchmark_ad_common448.json')
    bank = [{key: row[key] for key in ('configuration', 'class_name', 'reference_ids', 'bank_items', 'bank_bytes')}
            for row in benchmark['results'] if row['configuration'] == 'ad_common448_k4_s17']
    assert len(bank) == 6
    assert {row['bank_items'] for row in bank} == {4 * 8 * 32 * 32}
    assert {row['bank_bytes'] for row in bank} == {4 * 8 * 32 * 32 * 384 * 4}
    total_parameters = sum(component['parameters']['numel'] for component in (ac, prompt, dino))
    total_bytes = sum(component['parameters']['bytes'] for component in (ac, prompt, dino))
    receipt = {
        'status': 'COMPLETE_CPU_ONLY_NO_FORWARD', 'torch_version': torch.__version__,
        'CUDA_VISIBLE_DEVICES': os.environ['CUDA_VISIBLE_DEVICES'], 'cuda_initialized': False,
        'module_forward_calls': 0, 'new_image_forward': 0, 'gpu_used': False,
        'checkpoint_sha256': CHECKPOINTS, 'source_sha256': sources,
        'models': {'AC_backbone': ac, 'AC_prompt': prompt, 'DINO_backbone': dino},
        'combined': {'parameter_count': total_parameters, 'parameter_bytes': total_bytes,
                     'registered_buffer_bytes': sum(x['registered_buffers']['bytes'] for x in (ac, prompt, dino)),
                     'model_count': 2, 'additional_prompt_module': True,
                     'includes_AC_text_encoder': True, 'includes_AD_reference_bank': False},
        'reference_bank': {
            'source': 'research/outputs/course_p1p2/benchmarks/benchmark_ad_common448.json',
            'observed_seed': 17, 'rows': bank,
            'scope': 'Existing measured isolated K4 bank; 4 references x 8 rotations x 32x32 patches x 384 float32. Other seeds have same configured cardinality; not newly built here.',
        },
        'limitations': 'Parameter/buffer storage is not peak GPU memory. CPU construction times are not GPU model-load latency. No encoder inference, normal audit or two-model end-to-end benchmark was performed. AC visual.attn alias is object-deduplicated; prompt buffers are not counted as parameters.',
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(receipt, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'status': receipt['status'], 'combined': receipt['combined'],
                      'component_parameter_counts': {key: value['parameters']['numel'] for key, value in receipt['models'].items()},
                      'bank_bytes_per_class': bank[0]['bank_bytes'], 'output': str(args.output), 'sha256': sha(args.output)}))


if __name__ == '__main__':
    main()
