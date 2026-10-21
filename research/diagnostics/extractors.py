"""Deferred encoder wiring. Preparation never calls these extraction functions.

An explicit context must be supplied after a NEW user GPU command. Merely having
this API, a message string or a cached checkpoint is not conversation authorization.
No CLI in this preparation package arms the context or launches inference.
"""
from dataclasses import dataclass
import time
import torch
from .common import CONFIG, ROOT, read_json
from .adapters import anomalyclip_encoded, remp_encoded


@dataclass
class EncoderContext:
    model: str
    user_command: str = ''
    gpu_execution_explicitly_enabled: bool = False
    max_image_forwards: int = 0
    max_text_forwards: int = 0
    wallclock_cap_seconds: int = 0
    image_forwards: int = 0
    text_forwards: int = 0
    started: float = 0

    def reserve(self, image=0, text=0):
        if not self.gpu_execution_explicitly_enabled or not self.user_command.strip():
            raise RuntimeError('WAIT_FOR_NEW_USER_GPU_COMMAND')
        if self.model not in {'anomalyclip', 'remp_ad'}:
            raise ValueError('Model context mismatch')
        if self.wallclock_cap_seconds <= 0:
            raise ValueError('A finite GPU time budget must be authorized before execution')
        if not self.started:
            self.started = time.monotonic()
        if time.monotonic() - self.started > self.wallclock_cap_seconds:
            raise RuntimeError('GPU_WALLCLOCK_BUDGET_EXHAUSTED_NO_AUTORETRY')
        if self.image_forwards + image > self.max_image_forwards or self.text_forwards + text > self.max_text_forwards:
            raise RuntimeError('GPU_FORWARD_BUDGET_EXHAUSTED')
        self.image_forwards += image
        self.text_forwards += text


def check_device(model, image=None):
    if next(model.parameters()).device.type != 'cuda' or (image is not None and image.device.type != 'cuda'):
        raise RuntimeError('Explicit CUDA runtime required; CPU/MPS fallback disabled')


def anomalyclip_text(model, prompt_learner, context):
    if context.model != 'anomalyclip':
        raise ValueError('Model context mismatch')
    context.reserve(text=1)
    check_device(model)
    # No GT or sample identity enters text encoding.
    with torch.no_grad():
        prompts, tokenized, compound = prompt_learner(cls_id=None)
        text = model.encode_text_learn(prompts, tokenized, compound).float()
        text = torch.stack(torch.chunk(text, 2, dim=0), dim=1)
        return text / text.norm(dim=-1, keepdim=True)


def anomalyclip_query(model, image, text_features, sample_id, geometry, context):
    if context.model != 'anomalyclip':
        raise ValueError('Model context mismatch')
    context.reserve(image=image.shape[0])
    check_device(model, image)
    config = read_json(CONFIG)['models']['anomalyclip']
    with torch.no_grad():
        global_features, patches = model.encode_image(image, config['features_list'],
                                                      DPAM_layer=config['dpam_layer'])
        return anomalyclip_encoded(sample_id, global_features, patches, text_features,
                                    geometry, config['image_size'], config['sigma'])


def remp_references(model, images, reference_ids, context):
    if context.model != 'remp_ad' or len(images) != len(reference_ids):
        raise ValueError('Reference identity/context mismatch')
    layers = read_json(CONFIG)['models']['remp_ad']['features_list']
    context.reserve()  # Fail closed before entering any CUDA autocast context.
    patch_bank, cls_bank = [], []
    with torch.no_grad(), torch.autocast('cuda'):
        for image in images:
            context.reserve(image=image.shape[0])
            check_device(model, image)
            _, tokens = model.encode_image(image, layers, weighted=False, mask_info=None)
            patch_bank.append([p[0, 1:].clone() for p in tokens])
            cls_bank.append([p[0, :1].clone() for p in tokens])
    return ([torch.cat([p[i] for p in patch_bank]) for i in range(len(layers))],
            [torch.cat([p[i] for p in cls_bank]) for i in range(len(layers))])


def remp_text(model, tokenizer, classes, context):
    from .common import load_official
    if context.model != 'remp_ad':
        raise ValueError('Model context mismatch')
    # Official template ensemble: two encode_text calls per class, 245+175 texts.
    context.reserve(text=2 * len(classes))
    check_device(model)
    official = load_official('p2_remp_prompts', ROOT / 'third_party/ReMP-AD/prompt_ensemble.py')
    with torch.no_grad(), torch.autocast('cuda'):
        return official.encode_text_with_prompt_ensemble(model, classes, tokenizer,
                                                         next(model.parameters()).device)


def remp_query(model, projection, image, text_features, bank, cls_bank,
               reference_ids, sample_id, geometry, context):
    if projection is None:
        raise RuntimeError('BLOCKED_MISSING_OFFICIAL_TRAINED_PROJECTION_NO_TRAINING')
    if context.model != 'remp_ad':
        raise ValueError('Model context mismatch')
    context.reserve(image=2 * image.shape[0])
    check_device(model, image)
    config = read_json(CONFIG)['models']['remp_ad']
    mask = dict(mask_th=config['mask_th'], mask_weight=config['mask_weight'],
                mask_topk=config['mask_topk'], mask_layers=config['mask_layers'], mask_attention=True)
    with torch.no_grad(), torch.autocast('cuda'):
        global_features, weighted = model.encode_image(image, config['features_list'], weighted=True, mask_info=mask)
        _, retrieval = model.encode_image(image, config['features_list'], weighted=False, mask_info=None)
        return remp_encoded(sample_id, global_features, weighted, retrieval, text_features,
                            projection, bank, cls_bank, reference_ids, geometry,
                            config['image_size'], config['lambd'], config['region_alpha'],
                            config['mask_topk'], config['mask_th'])
