"""Official checkpoint SHA/CPU strict architecture checks. No encoder execution."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['XFORMERS_DISABLED'] = '1'
from pathlib import Path
import sys
import gc
import subprocess
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.diagnostics.common import ROOT, OUT, CONFIG, check_source_revisions, load_official, sha256, save_json

CLIP_SHA = '3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02'


def forbid(*args, **kwargs):
    raise RuntimeError('REAL_ENCODER_FORWARD_FORBIDDEN_DURING_CPU_PREPARATION')


def guard_model(model):
    for name in ['encode_image', 'encode_text', 'encode_text_learn', 'forward']:
        if hasattr(model, name):
            setattr(model, name, forbid)
    model.visual.register_forward_pre_hook(forbid)
    model.transformer.register_forward_pre_hook(forbid)


def main():
    config = check_source_revisions()
    path = ROOT / 'weights/ViT-L-14-336px.pt'
    if not path.exists():
        part = path.with_suffix('.pt.part')
        if part.stat().st_size != 934088680 or sha256(part) != CLIP_SHA:
            raise ValueError('Incomplete or hash-mismatched official CLIP download')
        part.rename(path)
    if path.stat().st_size != 934088680 or sha256(path) != CLIP_SHA:
        raise ValueError('CLIP published SHA mismatch')
    import torch
    torch.set_num_threads(2)
    torch.manual_seed(0)
    # Official published TorchScript archive: load state only, never invoke graph.
    archive = torch.jit.load(str(path), map_location='cpu')
    state = dict(archive.state_dict())
    del archive
    finite = all(torch.isfinite(v).all().item() for v in state.values())
    assert finite
    import importlib
    sys.path.insert(0, str(ROOT / 'third_party/AnomalyCLIP'))
    from AnomalyCLIP_lib.build_model import build_model
    details = dict(Prompt_length=12, learnabel_text_embedding_depth=9, learnabel_text_embedding_length=4)
    model = build_model('ViT-L/14@336px', dict(state), details)
    guard_model(model)
    strict = model.load_state_dict({k: v for k, v in state.items()
                                    if k not in ['input_resolution', 'context_length', 'vocab_size']}, strict=True)
    assert not strict.missing_keys and not strict.unexpected_keys
    assert {p.device.type for p in model.parameters()} == {'cpu'}
    ac = dict(backbone_strict_keys='all matched', parameters=sum(p.numel() for p in model.parameters()))
    prompt_path = ROOT / config['models']['anomalyclip']['task_checkpoint']
    repo = ROOT / 'third_party/AnomalyCLIP'
    git_blob = subprocess.check_output(['git', '-C', str(repo), 'rev-parse',
                                        'HEAD:' + str(prompt_path.relative_to(repo))], text=True).strip()
    actual_blob = subprocess.check_output(['git', 'hash-object', str(prompt_path)], text=True).strip()
    if actual_blob != git_blob:
        raise ValueError('Official prompt checkpoint differs from pinned Git blob')
    task = torch.load(prompt_path, map_location='cpu', weights_only=True)
    prompt_state = task['prompt_learner']
    assert all(torch.isfinite(t).all().item() for t in prompt_state.values())
    prompt_module = load_official('p2_ac_prompt', ROOT / 'third_party/AnomalyCLIP/prompt_ensemble.py')
    # Shape-only zero lookup initializes buffers, then strict load restores ALL buffers.
    # No real CLIP token embedding or text encoder forward is invoked.
    stub = SimpleNamespace(transformer=SimpleNamespace(get_cast_dtype=lambda: torch.float32),
                           ln_final=SimpleNamespace(weight=torch.empty(768)),
                           token_embedding=lambda ids: torch.zeros(*ids.shape, 768))
    prompt = prompt_module.AnomalyCLIP_PromptLearner(stub, details)
    result = prompt.load_state_dict(prompt_state, strict=True)
    assert not result.missing_keys and not result.unexpected_keys
    # Confirm the checkpoint's fixed prompt buffers equal this OpenAI backbone's
    # token weights. Tensor indexing is a structure/lineage check, not encoding.
    buffer_checks = {}
    for suffix in ['pos', 'neg']:
        ids = prompt_state[f'tokenized_prompts_{suffix}'].long()
        embedding = state['token_embedding.weight'][ids].float()
        for part, expected in [('prefix', embedding[:, :, :1]), ('suffix', embedding[:, :, 13:])]:
            actual = prompt_state[f'token_{part}_{suffix}'].float()
            buffer_checks[f'{part}_{suffix}'] = bool(torch.allclose(actual, expected, atol=1e-6, rtol=1e-5))
    ac.update(prompt_checkpoint=str(prompt_path.relative_to(ROOT)), prompt_sha256=sha256(prompt_path),
              prompt_git_blob=git_blob,
              prompt_bytes=prompt_path.stat().st_size, prompt_strict_keys='all matched',
              prompt_tensor_count=len(prompt_state), prompt_buffers_match_backbone=buffer_checks,
              checkpoint_lineage='Official train.sh maps _visa directory to MVTec training; independent auxiliary-data audit unavailable',
              image_encoder_forward_calls=0, text_encoder_forward_calls=0)
    del prompt, prompt_state, task, model
    gc.collect()
    remp_pkg = load_official('open_clip', ROOT / 'third_party/ReMP-AD/open_clip/__init__.py', True)
    remp_model = importlib.import_module('open_clip.model')
    model = remp_model.build_model_from_openai_state_dict(dict(state))
    guard_model(model)
    assert {p.device.type for p in model.parameters()} == {'cpu'}
    projection_module = load_official('p2_remp_projection', ROOT / 'third_party/ReMP-AD/model.py')
    projection = projection_module.LinearLayer(1024, 768, 4, 'ViT-L-14-336')
    expected_shapes = {k: list(v.shape) for k, v in projection.state_dict().items()}
    remp = dict(backbone_strict_keys='all matched by official builder strict load',
                parameters=sum(p.numel() for p in model.parameters()),
                task_checkpoint_status='BLOCKED_NOT_FOUND_OFFICIAL_TRAINED_PROJECTION',
                expected_checkpoint_key='trainable_linearlayer',
                expected_projection_shapes=expected_shapes,
                projection_structure_only=True, random_projection_used_for_real_data=False,
                image_encoder_forward_calls=0, text_encoder_forward_calls=0)
    save_json(OUT / 'weights_receipt.json', dict(
        clip=dict(path=str(path.relative_to(ROOT)), bytes=path.stat().st_size, sha256=CLIP_SHA,
                  integrity='SHA256 matches official URL hash in both pinned implementations',
                  url='https://openaipublic.azureedge.net/clip/models/' + CLIP_SHA + '/ViT-L-14-336px.pt',
                  all_tensors_finite=finite, torchscript_graph_executed=False),
        anomalyclip=ac, remp_ad=remp, model_devices=['cpu'], training_updates=0,
        gpu_jobs_started=0, real_encoder_forward_calls=0, cuda_runtime_verified=False))
    print('Both CLIP backbones CPU strict loaded; AnomalyCLIP prompt strict loaded; ReMP projection BLOCKED; encoders=0')


if __name__ == '__main__':
    main()
