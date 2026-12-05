"""Frozen self-supervised ViT -> grid of L2-normalised patch embeddings."""
from __future__ import annotations

import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F

# short name -> (timm model id, patch size, Hugging Face id for the transformers fallback or None)
MODELS = {
    "dinov3-s": ("vit_small_patch16_dinov3.lvd1689m", 16, "facebook/dinov3-vits16-pretrain-lvd1689m"),
    "dinov3-s+": ("vit_small_plus_patch16_dinov3.lvd1689m", 16, "facebook/dinov3-vits16plus-pretrain-lvd1689m"),
    "dinov3-b": ("vit_base_patch16_dinov3.lvd1689m", 16, "facebook/dinov3-vitb16-pretrain-lvd1689m"),
    "dinov2-s": ("vit_small_patch14_reg4_dinov2.lvd142m", 14, None),
    "dinov2-b": ("vit_base_patch14_reg4_dinov2.lvd142m", 14, None),
}
DEFAULT_MODEL = "dinov3-s"

_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


def _load(name: str):
    timm_id, patch, hf_id = MODELS[name]
    errors = []
    try:
        import timm

        model = timm.create_model(timm_id, pretrained=True, dynamic_img_size=True)
        return model, "timm", int(model.num_prefix_tokens), patch
    except Exception as e:  # noqa: BLE001 - try the next source
        errors.append(f"timm ({timm_id}): {e}")
    if hf_id:
        try:
            from transformers import AutoModel

            model = AutoModel.from_pretrained(hf_id)
            n_prefix = 1 + int(getattr(model.config, "num_register_tokens", 0))
            return model, "hf", n_prefix, patch
        except Exception as e:  # noqa: BLE001
            errors.append(f"transformers ({hf_id}): {e}")
    raise RuntimeError(
        f"Could not load backbone '{name}'.\n  " + "\n  ".join(errors)
        + "\nTip: the facebook/dinov3-* repositories on Hugging Face are gated. Accept the licence there and run"
        " `hf auth login`, or use an ungated model with --model dinov2-s."
    )


class Backbone:
    """Wraps a frozen DINO ViT. `backbone(frame_bgr)` returns a (Hp, Wp, C) tensor of unit-length vectors."""

    def __init__(self, name: str = DEFAULT_MODEL, long_side: int = 768, device: str | None = None,
                 half: bool = True):
        if name not in MODELS:
            raise ValueError(f"unknown model '{name}', choose from {list(MODELS)}")
        self.name = name
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.dtype = torch.float16 if (half and self.device.type == "cuda") else torch.float32
        self.model, self.kind, self.n_prefix, self.patch = _load(name)
        self.model.eval().to(self.device, self.dtype)
        self.long_side = long_side
        self._mean = torch.tensor(_MEAN, device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor(_STD, device=self.device).view(1, 3, 1, 1)

    # ------------------------------------------------------------------ geometry
    def input_size(self, h: int, w: int) -> tuple[int, int]:
        """Network input (height, width): long side ~= `long_side`, both multiples of the patch size."""
        s = self.long_side / max(h, w)
        p = self.patch
        return max(p, round(h * s / p) * p), max(p, round(w * s / p) * p)

    def grid(self, h: int, w: int) -> tuple[int, int]:
        ih, iw = self.input_size(h, w)
        return ih // self.patch, iw // self.patch

    # ------------------------------------------------------------------ features
    def _prep(self, frames_bgr: list[np.ndarray]) -> torch.Tensor:
        ih, iw = self.input_size(*frames_bgr[0].shape[:2])
        batch = np.stack([cv2.cvtColor(cv2.resize(f, (iw, ih), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                          for f in frames_bgr])
        x = torch.from_numpy(batch).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        return ((x - self._mean) / self._std).to(self.dtype)

    @torch.inference_mode()
    def batch(self, frames_bgr: list[np.ndarray]) -> torch.Tensor:
        """(B, Hp, Wp, C) features for frames of the same size."""
        x = self._prep(frames_bgr)
        tokens = self.model.forward_features(x) if self.kind == "timm" else self.model(pixel_values=x).last_hidden_state
        hp, wp = x.shape[2] // self.patch, x.shape[3] // self.patch
        patches = tokens[:, self.n_prefix:].float()
        assert patches.shape[1] == hp * wp, (patches.shape, hp, wp)
        return F.normalize(patches, dim=-1).view(len(frames_bgr), hp, wp, -1)

    def __call__(self, frame_bgr: np.ndarray) -> torch.Tensor:
        return self.batch([frame_bgr])[0]


def auto_long_side(frame_hw: tuple[int, int], boxes_px: list, patch: int, base: int = 768,
                   min_patches: float = 4.0, max_side: int = 1280, min_side: int = 448) -> int:
    """Adaptive input resolution: make the smallest selected object at least `min_patches` patches wide/high.

    Small objects are the main weakness of a 16-px-patch tracker; a larger input fixes it but costs speed,
    so the size is raised only as much as the smallest object needs, and kept within [min_side, max_side].
    """
    h, w = frame_hw
    side = base
    for x0, y0, x1, y1 in boxes_px:
        obj = max(1.0, min(x1 - x0, y1 - y0))
        need = min_patches * patch * max(h, w) / obj  # long side that maps the object to min_patches patches
        side = max(side, need)
    side = int(min(max_side, max(min_side, side)))
    return int(math.ceil(side / patch) * patch)
