"""Modality-specific ResNet-18 encoders for palmprint and palm-vein inputs.

Each encoder maps a 224x224 three-channel grayscale biometric image to a
256-dimensional global embedding ``f_a`` and a ``256 x 7 x 7`` spatial feature
map ``X_a`` (Paper Section 3.1 and Section 4.1.2).
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn
from torchvision.models import resnet18

from utils.checkpoint_io import remove_state_prefix, safe_torch_load, tensor_state_dict


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _resolve_path(path: str | os.PathLike[str] | None) -> str | None:
    if path is None:
        return None
    resolved = os.fspath(path)
    if not resolved:
        return None
    resolved = resolved if os.path.isabs(resolved) else os.path.join(PROJECT_ROOT, resolved)
    if not os.path.isfile(resolved):
        raise FileNotFoundError(f"Pretrained weight file not found: {resolved}")
    return resolved


def _load_pretrained(
    module: nn.Module,
    path: str | os.PathLike[str] | None,
    skip_prefixes: tuple[str, ...],
) -> None:
    resolved = _resolve_path(path)
    if resolved is None:
        return

    target = module.state_dict()
    state = {}
    for key, value in tensor_state_dict(safe_torch_load(resolved, "cpu")).items():
        key = remove_state_prefix(key)
        if any(key.startswith(prefix) for prefix in skip_prefixes):
            continue
        if key in target and target[key].shape == value.shape:
            state[key] = value
    module.load_state_dict(state, strict=False)


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention block."""

    def __init__(self, channels: int = 512, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(channels // reduction, 16)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.net(x)


class ResNet18Encoder(nn.Module):
    """ResNet-18 backbone producing global and spatial biometric features.

    Args:
        input_channel: Number of input image channels (default: 3).
        embedding_size: Global and spatial channel dimension ``D`` (default: 256).
        pretrained_path: Optional path to backbone initialization weights.
        use_se: Whether to apply channel attention on ResNet stage 4.
    """

    def __init__(
        self,
        input_channel: int = 3,
        embedding_size: int = 256,
        pretrained_path: str | os.PathLike[str] | None = None,
        use_se: bool = False,
    ) -> None:
        super().__init__()
        if embedding_size <= 0:
            raise ValueError("embedding_size must be positive")
        self.embedding_size = int(embedding_size)
        self.local_dim = int(embedding_size)
        self.backbone = resnet18(weights=None)
        if input_channel != 3:
            self.backbone.conv1 = nn.Conv2d(
                input_channel, 64, kernel_size=7, stride=2, padding=3, bias=False
            )
        _load_pretrained(self.backbone, pretrained_path, skip_prefixes=("fc.",))
        self.backbone.fc = nn.Identity()
        self.se = SEBlock(512) if use_se else nn.Identity()
        self.project = nn.Sequential(
            nn.Conv2d(512, embedding_size, kernel_size=1, bias=False),
            nn.BatchNorm2d(embedding_size),
            nn.ReLU(inplace=False),
        )
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.bn = nn.BatchNorm1d(embedding_size)

    def _backbone_features(self, x: torch.Tensor) -> torch.Tensor:
        model = self.backbone
        x = model.conv1(x)
        x = model.bn1(x)
        x = model.relu(x)
        x = model.maxpool(x)
        x = model.layer1(x)
        x = model.layer2(x)
        x = model.layer3(x)
        return self.se(model.layer4(x))

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract ``[B, D, 7, 7]`` spatial feature maps ``X_a``."""
        return self.project(self._backbone_features(x))

    def embedding_from_features(self, feat_map: torch.Tensor) -> torch.Tensor:
        """Pool spatial feature maps into ``[B, D]`` global features ``f_a``."""
        return self.bn(self.global_pool(feat_map).flatten(1))

    def forward_with_spatial(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return both ``(global_embedding, spatial_map)`` in a single pass."""
        feat_map = self.forward_features(x)
        return self.embedding_from_features(feat_map), feat_map

    def forward(self, x: torch.Tensor, return_spatial: bool = False) -> torch.Tensor:
        feat_map = self.forward_features(x)
        if return_spatial:
            return feat_map
        return self.embedding_from_features(feat_map)


def build_encoder(
    modality: str,
    input_channel: int = 3,
    embedding_size: int = 256,
    pretrained_path: str | os.PathLike[str] | None = None,
    **kwargs,
) -> ResNet18Encoder:
    """Build a modality-specific ResNet-18 encoder for ``palm`` or ``vein``."""
    name = modality.strip().lower()
    if name in {"palm", "vein"}:
        use_se = kwargs.pop("use_se", name == "vein")
        return ResNet18Encoder(
            input_channel=input_channel,
            embedding_size=embedding_size,
            pretrained_path=pretrained_path,
            use_se=use_se,
            **kwargs,
        )
    raise ValueError(f"Unsupported modality: {modality}")
