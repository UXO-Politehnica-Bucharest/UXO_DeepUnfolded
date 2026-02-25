"""Backbone networks for baseline methods."""

from __future__ import annotations

import torch
import torch.nn as nn


class SmallConvEncoder(nn.Module):
    """Lightweight CNN encoder used as a fallback when torchvision is unavailable."""

    def __init__(self, embedding_dim: int = 128) -> None:
        """Initialize the instance."""
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Linear(256, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run a forward pass."""
        x = self.features(x)
        x = x.flatten(1)
        return self.head(x)


def _build_torchvision_resnet(name: str, embedding_dim: int, pretrained: bool) -> nn.Module | None:
    """_build_torchvision_resnet operation."""
    try:
        from torchvision import models
    except Exception:
        return None

    if name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
    elif name == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
    else:
        return None

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, embedding_dim)
    return model


def build_encoder(
    backbone: str,
    embedding_dim: int,
    pretrained: bool = False,
) -> nn.Module:
    """Build encoder from supported backbones.

    Supported names:
    - `small_cnn`
    - `resnet18`
    - `resnet50`
    """

    backbone = backbone.lower().strip()

    if backbone == "small_cnn":
        return SmallConvEncoder(embedding_dim=embedding_dim)

    model = _build_torchvision_resnet(backbone, embedding_dim=embedding_dim, pretrained=pretrained)
    if model is not None:
        return model

    return SmallConvEncoder(embedding_dim=embedding_dim)
