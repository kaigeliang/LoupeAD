"""Part 1.2: fit a convolutional autoencoder to normal RGB images per category."""
from __future__ import annotations

import argparse
import csv
from functools import partial
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from loupead import top_mean
from scripts.benchmark_splits import validate_test_split
from scripts.eval_benchmark import evaluate_scored_split, load_category_split


class ConvAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(16, 32, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(128, 8, 1),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(8, 128, 1), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(16, 3, 4, 2, 1), nn.Sigmoid(),
        )

    def forward(self, image):
        return self.decoder(self.encoder(image))


def load_rgb(path):
    with Image.open(path) as image:
        rgb = image.convert('RGB').resize((448, 448), Image.Resampling.BILINEAR)
    return torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float().div_(255)


class NormalImages(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        return load_rgb(self.paths[index])


def split_normals(pool, n_val, seed):
    if not 0 < n_val < len(pool):
        raise ValueError(f'Need {n_val} validation normals and at least one fit image after calibration, got {len(pool)}')
    val_indices = set(np.random.default_rng(seed).choice(len(pool), n_val, replace=False))
    fit = [path for index, path in enumerate(pool) if index not in val_indices]
    val = [path for index, path in enumerate(pool) if index in val_indices]
    return fit, val


def train_model(fit, val, args):
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    model = ConvAE().to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loader_args = dict(batch_size=args.batch_size, num_workers=args.num_workers)
    train = DataLoader(NormalImages(fit), shuffle=True, generator=torch.Generator().manual_seed(args.seed), **loader_args)
    validation = DataLoader(NormalImages(val), **loader_args)
    best_mse, best_epoch, best_state = float('inf'), 0, None
    for epoch in range(1, args.max_epochs + 1):
        model.train()
        for images in train:
            images = images.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(images), images)
            loss.backward()
            optimizer.step()
        model.eval()
        val_sum = 0.0
        with torch.inference_mode():
            for images in validation:
                images = images.to(args.device)
                val_sum += F.mse_loss(model(images), images).item() * len(images)
        mse = val_sum / len(val)
        if not np.isfinite(mse):
            raise ValueError(f'Non-finite validation MSE at epoch {epoch}')
        if mse < best_mse:
            best_mse, best_epoch = mse, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch >= args.min_epochs and epoch - best_epoch >= args.patience:
            break
    model.load_state_dict(best_state)
    return model.eval(), best_epoch, best_mse


@torch.inference_mode()
def score_image(model, device, path, need_map):
    image = load_rgb(path).unsqueeze(0).to(device)
    residual = (model(image) - image).square().mean(dim=1)[0].cpu().numpy()
    heat = gaussian_filter(residual, sigma=4)
    return top_mean(heat, max(1, heat.size // 100)), heat if need_map else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--dataset', choices=('auto', 'visa', 'mvtec', 'custom'), default='auto')
    parser.add_argument('--categories', nargs='+')
    parser.add_argument('--n-cal', type=int, default=20)
    parser.add_argument('--n-val', type=int, default=64)
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--min-epochs', type=int, default=30)
    parser.add_argument('--max-epochs', type=int, default=150)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight-decay', type=float, default=1e-5)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--eval-pixel', action='store_true')
    parser.add_argument('--checkpoint-dir', type=Path)
    parser.add_argument('--output-csv', type=Path, required=True)
    args = parser.parse_args()
    if min(args.n_cal, args.n_val, args.batch_size, args.patience) < 1 or not 1 <= args.min_epochs <= args.max_epochs:
        parser.error('Use positive split, batch, and patience counts and 1 <= min-epochs <= max-epochs')
    categories = args.categories or sorted(p.name for p in args.data_root.iterdir() if (p / 'train/good').is_dir())
    if not categories:
        parser.error(f'No category directories under {args.data_root}')
    rows = []
    for category in categories:
        cal, pool, tests, labels, masks = load_category_split(args.data_root, category, args.n_cal)
        validate_test_split(category, tests, labels, args.dataset)
        fit, val = split_normals(pool, args.n_val, args.seed)
        if len(set(cal + fit + val)) != len(cal) + len(fit) + len(val):
            raise ValueError(f'{category}: overlapping normal image paths')
        model, epoch, mse = train_model(fit, val, args)
        if args.checkpoint_dir:
            args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            torch.save(dict(model=model.state_dict(), epoch=epoch, normal_validation_mse=mse),
                       args.checkpoint_dir / f'{category}_best.pth')
        metrics = evaluate_scored_split(cal, tests, labels, masks, partial(score_image, model, args.device), args.eval_pixel)
        rows.append(dict(category=category, variant='convae', n_fit=len(fit), n_val=len(val), n_cal=len(cal),
                         n_test=len(tests), seed=args.seed, best_epoch=epoch, normal_validation_mse=mse,
                         parameters=sum(p.numel() for p in model.parameters()), **metrics))
        print(f'{category}: best epoch {epoch}, Image AUROC {metrics["image_auroc"]:.2f}', flush=True)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
