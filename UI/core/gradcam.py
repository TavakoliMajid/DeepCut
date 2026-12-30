# core/gradcam.py
from __future__ import annotations
from typing import Optional, Dict
import cv2
import numpy as np
import torch
import torch.nn as nn


def pick_target_layer(model: nn.Module, arch: str, use_hn: bool) -> nn.Module:
    """
    Pick a good last conv/feature block for Grad-CAM.
    If a HyperNetwork wrapper is used, look inside .base.
    """
    m = model.base if (use_hn and hasattr(model, "base")) else model

    if arch == "resnet50":
        layer4 = getattr(m, "layer4", None)
        if layer4 is None:
            raise RuntimeError("Grad-CAM: ResNet50 layer4 not found")
        block = layer4[-1]
        return getattr(block, "conv3", layer4)  # fallback to full layer if conv3 missing
    elif arch == "efficientnet_b7":
        feats = getattr(m, "features", None)
        if feats is None:
            raise RuntimeError("Grad-CAM: EfficientNet features not found")
        return feats[-1]
    elif arch.startswith("mobilenet_v3"):
        feats = getattr(m, "features", None)
        if feats is None:
            raise RuntimeError("Grad-CAM: MobileNetV3 features not found")
        return feats[-1]
    else:
        raise RuntimeError(f"Grad-CAM: unsupported arch '{arch}'")


class GradCAM:
    """Minimal Grad-CAM for classification models."""
    def __init__(self, model: nn.Module, target_layer: nn.Module, use_hn: bool = False):
        self.model = model
        self.target_layer = target_layer
        self.use_hn = use_hn
        self.activations = None
        self.gradients = None
        self._h1 = target_layer.register_forward_hook(self._f_hook)
        self._h2 = target_layer.register_full_backward_hook(self._b_hook)

    def _f_hook(self, module, inp, out):
        self.activations = out.detach()

    def _b_hook(self, module, gin, gout):
        # gout is a tuple; grad wrt output is at index 0
        self.gradients = gout[0].detach()

    def remove(self):
        try:
            self._h1.remove()
            self._h2.remove()
        except Exception:
            pass

    @torch.no_grad()
    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        x = x - x.min()
        x = x / (x.max() + 1e-8)
        return x

    def generate(self, x: torch.Tensor, class_idx: int | None,
                 metadata: Optional[Dict] = None) -> torch.Tensor:
        """
        x: [1,C,H,W] preprocessed on the correct device.
        Returns CAM tensor [H,W] in [0,1] (CPU).
        """
        # forward
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x, metadata) if self.use_hn else self.model(x)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())
        score = logits[0, class_idx]

        # backward for class score
        self.model.zero_grad(set_to_none=True)
        score.backward(retain_graph=True)

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients")

        grads = self.gradients[0]            # [K, h, w]
        acts  = self.activations[0]          # [K, h, w]
        weights = grads.mean(dim=(1, 2))     # [K]
        cam = (weights[:, None, None] * acts).sum(dim=0)  # [h, w]
        cam = torch.relu(cam)
        cam = self._norm(cam)
        cam = torch.nn.functional.interpolate(
            cam.unsqueeze(0).unsqueeze(0), size=(x.shape[2], x.shape[3]),
            mode="bilinear", align_corners=False
        ).squeeze().cpu()
        return cam


def overlay_cam_on_bgr(bgr: np.ndarray, cam: np.ndarray, alpha: float = 0.38) -> np.ndarray:
    """
    Blend a [H,W] CAM (0..1) onto a BGR image.
    Ensures sizes match by resizing CAM to the image size to avoid OpenCV shape errors.
    """
    if bgr is None or cam is None:
        return bgr

    # Ensure base image is contiguous uint8 BGR
    base = np.ascontiguousarray(bgr, dtype=np.uint8)
    h, w = base.shape[:2]

    # Ensure CAM is 2D float32 in [0,1]
    cam = np.asarray(cam, dtype=np.float32)
    if cam.ndim == 3:
        cam = cam.squeeze()
    cam = np.clip(cam, 0.0, 1.0)

    # Resize CAM to match the base image size if needed
    if cam.shape != (h, w):
        cam = cv2.resize(cam, (w, h), interpolation=cv2.INTER_LINEAR)

    cam_u8 = (cam * 255).astype(np.uint8)
    heat = cv2.applyColorMap(cam_u8, cv2.COLORMAP_JET)  # BGR
    return cv2.addWeighted(heat, alpha, base, 1 - alpha, 0)
