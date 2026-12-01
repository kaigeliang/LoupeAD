"""Frozen DINOv3-B/16 backbone loader and single-pass early/late token extraction."""
from __future__ import annotations

from pathlib import Path
from typing import Protocol, Sequence

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)


class EncoderProtocol(Protocol):
    """Protocol for any frozen ViT backbone returning early & late patch tokens."""

    device: torch.device

    def encode_early_late(
        self,
        images: Sequence[Image.Image],
        batch_size: int = 16,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return unit-normalized (third-to-last, final) patch tokens of shape (N, P, D)."""
        ...


def pil_to_normalized_tensor(img: Image.Image) -> torch.Tensor:
    """Convert a PIL image to an ImageNet-normalized (1, 3, H, W) float32 tensor."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return (tensor - IMAGENET_MEAN) / IMAGENET_STD


class DINOv3Backbone:
    """Frozen DINOv3-B/16 encoder extracting third-to-last and final-layer patch tokens.

    Supports three loading backends:
      1. Local torch.hub repo + checkpoint (`repo_dir` and `weights_path`)
      2. `timm` (`timm_name="vit_base_patch16_dinov3.lvd1689m"`)
      3. `torch.hub` remote (`facebookresearch/dinov3`, `dinov3_vitb16`)
    """

    def __init__(
        self,
        device: str | torch.device | None = None,
        repo_dir: str | Path | None = None,
        weights_path: str | Path | None = None,
        timm_name: str | None = None,
        hub_repo: str = "facebookresearch/dinov3",
        arch: str = "dinov3_vitb16",
        precision: str = "mixed",
    ):
        if precision not in ("fp32", "mixed"):
            raise ValueError("precision must be fp32 or mixed")
        self.precision = precision
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self._backend = "hub"
        if timm_name is not None:
            import timm

            self.model = timm.create_model(
                timm_name,
                pretrained=(weights_path is None),
                num_classes=0,
                dynamic_img_size=True,
            )
            if weights_path is not None:
                state = torch.load(str(weights_path), map_location="cpu", weights_only=True)
                self.model.load_state_dict(state, strict=True)
            self._backend = "timm"
        elif repo_dir is not None:
            self.model = torch.hub.load(
                str(repo_dir),
                arch,
                source="local",
                pretrained=(weights_path is None),
            )
            if weights_path is not None:
                state = torch.load(str(weights_path), map_location="cpu", weights_only=True)
                self.model.load_state_dict(state, strict=True)
        else:
            kwargs = {"pretrained": weights_path is None}
            if weights_path is not None:
                kwargs["weights"] = str(weights_path)
            self.model = torch.hub.load(hub_repo, arch, **kwargs)

        self.model.eval().requires_grad_(False).to(self.device)
        if self.precision == "fp32":
            self.model.float()
        self.n_blocks = len(self.model.blocks)
        self.early_idx = self.n_blocks - 3
        self.late_idx = self.n_blocks - 1

    @torch.inference_mode()
    def encode_early_late(
        self,
        images: Sequence[Image.Image],
        batch_size: int = 16,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode images in a single forward pass and return unit-normalized early & late tokens."""
        if not images:
            raise ValueError("Expected at least one image to encode")
        early_chunks: list[torch.Tensor] = []
        late_chunks: list[torch.Tensor] = []
        use_amp = self.precision == "mixed" and self.device.type == "cuda"
        layers = [self.early_idx, self.late_idx]

        for start in range(0, len(images), batch_size):
            batch = torch.cat(
                [pil_to_normalized_tensor(im) for im in images[start : start + batch_size]],
                dim=0,
            ).to(self.device, non_blocking=True)
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_amp):
                if self._backend == "timm":
                    feats = self.model.forward_intermediates(
                        batch,
                        indices=layers,
                        return_prefix_tokens=False,
                        norm=True,
                        output_fmt="NLC",
                        intermediates_only=True,
                    )
                else:
                    feats = self.model.get_intermediate_layers(
                        batch, n=layers, reshape=False, norm=True
                    )
                early = F.normalize(feats[0].float(), dim=-1)
                late = F.normalize(feats[1].float(), dim=-1)
            early_chunks.append(early.cpu())
            late_chunks.append(late.cpu())

        return torch.cat(early_chunks, dim=0), torch.cat(late_chunks, dim=0)
