# custom_models.py
from __future__ import annotations
from typing import Dict, Optional
import torch
import torch.nn as nn


def _prepare_metadata_vector(metadata: Dict[str, str] | None, device=None, dtype=torch.float32) -> torch.Tensor:
    """Return [1,D] tensor on the same device/dtype as features."""
    if not metadata:
        return torch.zeros(1, 0, device=device, dtype=dtype)
    vec = []
    for _, v in metadata.items():
        try:
            vec.append(float(v))
        except Exception:
            vec.append((hash(v) % 1000) / 1000.0)
    t = torch.tensor(vec, dtype=dtype)
    return t.unsqueeze(0).to(device)


class FiLMBlock(nn.Module):
    def __init__(self, feat_dim: int, meta_dim: int):
        super().__init__()
        self.gamma = nn.Linear(max(1, meta_dim), feat_dim)
        self.beta  = nn.Linear(max(1, meta_dim), feat_dim)
    def forward(self, feats: torch.Tensor, meta_vec: torch.Tensor) -> torch.Tensor:
        return feats * (1 + self.gamma(meta_vec)) + self.beta(meta_vec)


class EffB7HyperNetWrapper(nn.Module):
    def __init__(self, base_model: nn.Module, meta_dim: int, num_classes: int):
        super().__init__()
        self.base = base_model
        try:
            in_f = self.base.classifier[1].in_features
        except Exception:
            in_f = getattr(self.base, "num_features", 2560)
        self.film = FiLMBlock(in_f, meta_dim)
        self.classifier = nn.Linear(in_f, num_classes)

    def forward(self, x: torch.Tensor, metadata: Optional[Dict[str, str]] = None) -> torch.Tensor:
        feats = self.base.forward_features(x)
        pooled = self.base.avgpool(feats)
        pooled = torch.flatten(pooled, 1)
        meta_vec = _prepare_metadata_vector(metadata, device=pooled.device, dtype=pooled.dtype)
        if meta_vec.shape[0] != pooled.shape[0]:
            meta_vec = meta_vec.expand(pooled.shape[0], -1)
        adapted = self.film(pooled, meta_vec)
        return self.classifier(adapted)


class ResNet50HyperNetWrapper(nn.Module):
    def __init__(self, base_model: nn.Module, meta_dim: int, num_classes: int):
        super().__init__()
        self.base = base_model
        in_f = self.base.fc.in_features
        self.base.fc = nn.Identity()
        self.film = FiLMBlock(in_f, meta_dim)
        self.classifier = nn.Linear(in_f, num_classes)

    def forward(self, x: torch.Tensor, metadata: Optional[Dict[str, str]] = None) -> torch.Tensor:
        feats = self.base(x)  # penultimate features thanks to fc=Identity
        meta_vec = _prepare_metadata_vector(metadata, device=feats.device, dtype=feats.dtype)
        if meta_vec.shape[0] != feats.shape[0]:
            meta_vec = meta_vec.expand(feats.shape[0], -1)
        adapted = self.film(feats, meta_vec)
        return self.classifier(adapted)


class MobileNetV3HyperNetWrapper(nn.Module):
    def __init__(self, base_model: nn.Module, meta_dim: int, num_classes: int):
        super().__init__()
        self.base = base_model
        in_f = self.base.classifier[3].in_features
        self.feature_head = nn.Sequential(*list(self.base.classifier.children())[:-1])
        self.base.classifier = nn.Identity()
        self.film = FiLMBlock(in_f, meta_dim)
        self.classifier = nn.Linear(in_f, num_classes)

    def forward(self, x: torch.Tensor, metadata: Optional[Dict[str, str]] = None) -> torch.Tensor:
        feats = self.base.features(x)
        feats = self.base.avgpool(feats)
        feats = torch.flatten(feats, 1)
        feats = self.feature_head(feats)
        meta_vec = _prepare_metadata_vector(metadata, device=feats.device, dtype=feats.dtype)
        if meta_vec.shape[0] != feats.shape[0]:
            meta_vec = meta_vec.expand(feats.shape[0], -1)
        adapted = self.film(feats, meta_vec)
        return self.classifier(adapted)
