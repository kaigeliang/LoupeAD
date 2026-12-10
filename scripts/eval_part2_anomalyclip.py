"""Part 2.2: evaluate the official AnomalyCLIP prompts with zero target references."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from functools import partial
import hashlib
from pathlib import Path
import sys
from typing import Callable

import cv2
from PIL import Image
from scipy.ndimage import gaussian_filter
import torch
from torch.nn import functional as F
from torchvision.transforms import functional as TF

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.benchmark_splits import validate_test_split
from scripts.eval_benchmark import evaluate_scored_split, load_category_split

CLIP_SHA256 = '3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02'
PROMPT_SHA256 = '415c5dcb52668b8c33fb9c1a351c686d632b919df5b384d63fa9ce7a2338ced4'
DEFAULT_PROMPT = 'checkpoints/9_12_4_multiscale_visa/epoch_15.pth'
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def verify_sha256(path, expected):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f'SHA-256 mismatch for {path}: expected {expected}, got {digest.hexdigest()}')


@dataclass
class AnomalyCLIPScorer:
    model: torch.nn.Module
    text: torch.Tensor
    compute_similarity: Callable
    get_similarity_map: Callable

    @torch.inference_mode()
    def score(self, path, need_map, *, size):
        interpolation = Image.Resampling.BILINEAR if size == 448 else Image.Resampling.BICUBIC
        with Image.open(path) as source:
            rgb = source.convert('RGB').resize((size, size), interpolation)
        image = TF.normalize(TF.to_tensor(rgb), CLIP_MEAN, CLIP_STD).unsqueeze(0).to(self.text.device)
        global_feature, patches = self.model.encode_image(image, [24], DPAM_layer=20)
        logits = F.normalize(global_feature, dim=-1) @ self.text.transpose(1, 2)
        score = (logits / 0.07).softmax(dim=-1)[0, 0, 1].item()
        if not need_map:
            return score, None
        layer_maps = []
        for patch in patches:
            similarity, _ = self.compute_similarity(F.normalize(patch, dim=-1), self.text[0])
            spatial = self.get_similarity_map(similarity[:, 1:, :], size)
            layer_maps.append((spatial[..., 1] + 1 - spatial[..., 0]) / 2)
        heat = gaussian_filter(torch.stack(layer_maps).sum(dim=0)[0].float().cpu().numpy(), sigma=4)
        if size != 448:
            heat = cv2.resize(heat, (448, 448), interpolation=cv2.INTER_LINEAR)
        return score, heat


@torch.inference_mode()
def load_scorer(args):
    repo = args.anomalyclip_repo.resolve()
    checkpoint = args.prompt_checkpoint or repo / DEFAULT_PROMPT
    if not args.no_verify_hashes:
        verify_sha256(args.clip_weights, CLIP_SHA256)
        verify_sha256(checkpoint, PROMPT_SHA256)
    if not (repo / 'AnomalyCLIP_lib/build_model.py').is_file():
        raise FileNotFoundError(f'Expected an official AnomalyCLIP checkout at {repo}')
    sys.path.insert(0, str(repo))
    from AnomalyCLIP_lib import compute_similarity, get_similarity_map
    from AnomalyCLIP_lib.build_model import build_model
    from prompt_ensemble import AnomalyCLIP_PromptLearner

    archive = torch.jit.load(str(args.clip_weights), map_location='cpu')
    state = dict(archive.state_dict())
    del archive
    details = dict(Prompt_length=12, learnabel_text_embedding_depth=9, learnabel_text_embedding_length=4)
    model = build_model('ViT-L/14@336px', state, details).float().eval().requires_grad_(False)
    del state
    prompt = AnomalyCLIP_PromptLearner(model, details)
    prompt.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)['prompt_learner'], strict=True)
    prompt.eval().requires_grad_(False).to(args.device)
    model.visual.DAPM_replace(DPAM_layer=20)
    model.eval().requires_grad_(False).to(args.device)
    text = model.encode_text_learn(*prompt(cls_id=None)).float()
    text = F.normalize(torch.stack(text.chunk(2, dim=0), dim=1), dim=-1)
    return AnomalyCLIPScorer(model, text, compute_similarity, get_similarity_map)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--anomalyclip-repo', type=Path, required=True)
    parser.add_argument('--clip-weights', type=Path, required=True)
    parser.add_argument('--prompt-checkpoint', type=Path, help=f'Default within the official checkout: {DEFAULT_PROMPT}')
    parser.add_argument('--no-verify-hashes', action='store_true', help='Permit alternate local checkpoints')
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--dataset', choices=('auto', 'visa', 'mvtec', 'custom'), default='auto')
    parser.add_argument('--categories', nargs='+')
    parser.add_argument('--image-size', type=int, choices=(448, 518), default=448)
    parser.add_argument('--n-cal', type=int, default=20, help='Normals per category for alarm calibration')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--eval-pixel', action='store_true')
    parser.add_argument('--output-csv', type=Path, required=True)
    args = parser.parse_args()
    if args.n_cal < 1:
        parser.error('--n-cal must be positive')
    categories = args.categories or sorted(p.name for p in args.data_root.iterdir() if (p / 'train/good').is_dir())
    if not categories:
        parser.error(f'No category directories under {args.data_root}')
    score = partial(load_scorer(args).score, size=args.image_size)
    rows = []
    for category in categories:
        cal, _, tests, labels, masks = load_category_split(args.data_root, category, args.n_cal, require_pool=False)
        validate_test_split(category, tests, labels, args.dataset)
        metrics = evaluate_scored_split(cal, tests, labels, masks, score, args.eval_pixel)
        rows.append(dict(category=category, variant='anomalyclip', image_size=args.image_size, n_references=0,
                         n_cal=len(cal), n_test=len(tests), **metrics))
        print(f'{category}: Image AUROC {metrics["image_auroc"]:.2f}', flush=True)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
