"""Local-only CPU model loaders, with no image/text encoding or downloading."""
import importlib
from types import SimpleNamespace
import torch
from .common import ROOT, OUT, check_source_revisions, read_json, load_official, sha256


def clip_state_cpu():
    check_source_revisions()
    path = ROOT / 'weights/ViT-L-14-336px.pt'
    expected = '3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02'
    if sha256(path) != expected:
        raise ValueError('Official CLIP SHA mismatch')
    archive = torch.jit.load(str(path), map_location='cpu')
    return dict(archive.state_dict())  # No TorchScript graph execution.


def load_anomalyclip_cpu():
    config = check_source_revisions()['models']['anomalyclip']
    lib = load_official('AnomalyCLIP_lib', ROOT / 'third_party/AnomalyCLIP/AnomalyCLIP_lib/__init__.py', True)
    build = importlib.import_module('AnomalyCLIP_lib.build_model').build_model
    details = dict(Prompt_length=config['prompt_length'],
                   learnabel_text_embedding_depth=config['text_depth'],
                   learnabel_text_embedding_length=config['text_prompt_length'])
    model = build('ViT-L/14@336px', clip_state_cpu(), details)
    checkpoint = ROOT / config['task_checkpoint']
    receipt = read_json(OUT / 'weights_receipt.json')['anomalyclip']
    if sha256(checkpoint) != receipt['prompt_sha256']:
        raise ValueError('Official prompt checksum mismatch')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)['prompt_learner']
    prompt_module = load_official('p2_ac_prompt', ROOT / 'third_party/AnomalyCLIP/prompt_ensemble.py')
    stub = SimpleNamespace(transformer=SimpleNamespace(get_cast_dtype=lambda: torch.float32),
                           ln_final=SimpleNamespace(weight=torch.empty(768)),
                           token_embedding=lambda ids: torch.zeros(*ids.shape, 768))
    prompt = prompt_module.AnomalyCLIP_PromptLearner(stub, details)
    prompt.load_state_dict(state, strict=True)  # Includes ALL fixed token buffers.
    model.visual.DAPM_replace(DPAM_layer=config['dpam_layer'])
    return model.eval().requires_grad_(False), prompt.eval().requires_grad_(False)


def load_remp_cpu():
    config = check_source_revisions()['models']['remp_ad']
    receipt = read_json(OUT / 'weights_receipt.json')['remp_ad']
    path = ROOT / config['task_checkpoint']
    if not path.exists() or 'task_checkpoint_sha256' not in receipt:
        raise RuntimeError('BLOCKED_MISSING_OFFICIAL_TRAINED_PROJECTION_NO_TRAINING')
    if sha256(path) != receipt['task_checkpoint_sha256']:
        raise ValueError('Official ReMP projection checksum mismatch')
    # Populate the lineage/SHA receipt only after finding and verifying an official
    # task checkpoint; existence of a similarly named arbitrary file is insufficient.
    load_official('open_clip', ROOT / 'third_party/ReMP-AD/open_clip/__init__.py', True)
    build = importlib.import_module('open_clip.model').build_model_from_openai_state_dict
    model = build(clip_state_cpu())
    projection_module = load_official('p2_remp_projection', ROOT / 'third_party/ReMP-AD/model.py')
    projection = projection_module.LinearLayer(1024, 768, len(config['features_list']), 'ViT-L-14-336')
    state = torch.load(path, map_location='cpu', weights_only=True)
    projection.load_state_dict(state['trainable_linearlayer'], strict=True)
    return model.eval().requires_grad_(False), projection.eval().requires_grad_(False)
