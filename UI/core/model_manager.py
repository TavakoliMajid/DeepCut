# core/model_manager.py
from __future__ import annotations
from pathlib import Path
import importlib
from typing import Any

import torch
import torch.nn as nn
import torchvision.transforms as T
import torchvision.models as models
import yaml
from PIL import Image
import cv2

from .gradcam import GradCAM, pick_target_layer


# ---------- Utilities ----------
def build_preprocess(cfg: dict) -> T.Compose:
    pp = cfg.get("preprocess", {})
    resize_shorter = pp.get("resize_shorter", 256)
    center_crop   = pp.get("center_crop", 224)
    mean = pp.get("mean", [0.485, 0.456, 0.406])
    std  = pp.get("std",  [0.229, 0.224, 0.225])
    return T.Compose([
        T.Resize(resize_shorter),
        T.CenterCrop(center_crop),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std)
    ])


def load_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------- Core: model build ----------
def build_pytorch_model(cfg: dict) -> nn.Module:
    loader = cfg.get("loader", "state_dict")
    arch = cfg.get("arch")
    weights_path = cfg.get("weights_path")
    num_classes = int(cfg.get("num_classes", 2))

    if loader == "torchscript":
        return torch.jit.load(weights_path, map_location="cpu")

    if arch == "efficientnet_b7":
        m = models.efficientnet_b7(weights=None)
        in_f = m.classifier[1].in_features
        m.classifier[1] = nn.Linear(in_f, num_classes)
    elif arch == "resnet50":
        m = models.resnet50(weights=None)
        in_f = m.fc.in_features
        m.fc = nn.Linear(in_f, num_classes)
    elif arch == "mobilenet_v3_large":
        m = models.mobilenet_v3_large(weights=None)
        in_f = m.classifier[3].in_features
        m.classifier[3] = nn.Linear(in_f, num_classes)
    elif arch == "mobilenet_v3_small":
        m = models.mobilenet_v3_small(weights=None)
        in_f = m.classifier[3].in_features
        m.classifier[3] = nn.Linear(in_f, num_classes)
    else:
        raise ValueError(f"Unsupported arch: {arch}")

    # If weights_path is list → ensemble handled later
    if not isinstance(weights_path, list):
        sd = torch.load(weights_path, map_location="cpu")
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        m.load_state_dict(sd, strict=False)
    return m


# ---------- Adapter (predict + Grad-CAM) ----------
class ModelAdapter:
    def __init__(self, model: nn.Module, device: torch.device,
                 preprocess: T.Compose, class_names: list[str],
                 use_hn: bool, invert: bool = False, arch: str = ""):
        self.model = model.eval().to(device)
        self.device = device
        self.preprocess = preprocess
        self.class_names = class_names
        self.use_hn = use_hn
        self.invert = invert
        self.arch = arch

    @torch.inference_mode()
    def predict(self, bgr_img, metadata: dict | None = None):
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        x = self.preprocess(pil).unsqueeze(0).to(self.device)
        logits = self.model(x, metadata) if self.use_hn else self.model(x)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu()
        if self.invert and probs.numel() == 2:
            probs = probs.flip(0)
        score, cls = torch.max(probs, dim=0)
        return self.class_names[int(cls)], float(score), probs.numpy()

    def gradcam(self, bgr_img, class_idx: int | None, metadata: dict | None):
        """Compute Grad-CAM heatmap [H,W] in 0..1 (numpy)."""
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        x = self.preprocess(pil).unsqueeze(0).to(self.device)

        tl = pick_target_layer(self.model, self.arch, self.use_hn)

        was_training = self.model.training
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        for p in tl.parameters(recurse=True):
            p.requires_grad_(True)

        gc = GradCAM(self.model, tl, self.use_hn)
        cam = None
        try:
            cam_t = gc.generate(x, class_idx=class_idx,
                                metadata=metadata if self.use_hn else None)
            cam = cam_t.numpy().astype("float32")
        finally:
            gc.remove()
            if was_training:
                self.model.train()
        return cam


def build_adapter(cfg: dict) -> ModelAdapter:
    device = pick_device()
    preprocess = build_preprocess(cfg)
    class_names = cfg.get("class_names", ["Good_Cut", "Bad_Cut"])
    use_hn = bool(cfg.get("use_hypernetwork", False))
    invert = bool(cfg.get("invert_outputs", False))
    arch = cfg.get("arch", "")

    if use_hn:
        meta_conf = cfg.get("metadata", {})
        custom_cls = meta_conf.get("custom_model_class")
        if not custom_cls:
            raise RuntimeError("HN model requires metadata.custom_model_class in YAML")
        mod = importlib.import_module("custom_models")
        wrapper_cls = getattr(mod, custom_cls)

        weights = cfg.get("weights_path")
        paths = weights if isinstance(weights, list) else [weights]

        members: list[nn.Module] = []
        for wp in paths:
            base = build_pytorch_model({**cfg, "use_hypernetwork": False})
            member = wrapper_cls(
                base_model=base,
                meta_dim=len(meta_conf.get("schema", [])),
                num_classes=len(class_names)
            )
            sd = torch.load(wp, map_location="cpu")
            if isinstance(sd, dict) and "state_dict" in sd:
                sd = sd["state_dict"]
            try:
                member.load_state_dict(sd, strict=False)
            except Exception:
                pass
            members.append(member.eval())

        if len(members) == 1:
            model = members[0]
        else:
            class Ensemble(nn.Module):
                def __init__(self, models_):
                    super().__init__()
                    self.models = nn.ModuleList(models_)
                @torch.inference_mode()
                def forward(self, x, metadata=None):
                    logits = [m(x, metadata) for m in self.models]
                    return torch.stack(logits, dim=0).mean(dim=0)
            model = Ensemble(members)
    else:
        model = build_pytorch_model(cfg)

    return ModelAdapter(model=model, device=device, preprocess=preprocess,
                        class_names=class_names, use_hn=use_hn, invert=invert, arch=arch)


# ---------- Registry (RESTORED) ----------
class ModelRegistry:
    """
    Scans configs/models/*.yaml for available models and exposes them to the UI.
    """
    def __init__(self, root: str | Path = "configs/models"):
        self.root = Path(root)
        self.models: dict[str, dict[str, Any]] = {}
        self.refresh()

    def refresh(self):
        self.models.clear()
        if not self.root.exists():
            return
        for yml in list(self.root.glob("*.yaml")) + list(self.root.glob("*.yml")):
            cfg = load_yaml(yml)
            name = cfg.get("name", yml.stem)
            self.models[name] = {"path": str(yml), "cfg": cfg}

    def get_names(self) -> list[str]:
        return sorted(self.models.keys())

    def get_cfg(self, name: str) -> dict:
        return self.models[name]["cfg"]
