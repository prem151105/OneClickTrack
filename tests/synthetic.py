"""Synthetic patch-feature videos with exact ground truth, for fast tests without a model download.

Background cells get fixed random unit vectors (plus a little per-frame noise); the target is a block of
its own random vectors that moves over the grid. A distractor is a noisy copy of the target pattern whose
similarity to it is ~`distractor_sim` (DINO gives ~0.75-0.86 for another object of the same class).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


class SynthScene:
    def __init__(self, grid=(30, 40), dim=64, obj=(4, 5), seed=0, noise=0.012, distractor_sim=0.82):
        g = torch.Generator().manual_seed(seed)
        self.grid, self.dim, self.obj, self.noise = grid, dim, obj, noise
        self.g = g
        # like real features, cells of one object share a common direction (pairwise cos ~0.6),
        # and background cells are mutually similar too (~0.5) but unrelated to the object
        bg_common = F.normalize(torch.randn(dim, generator=g), dim=0)
        obj_common = F.normalize(torch.randn(dim, generator=g), dim=0)
        self.bg = F.normalize(bg_common + F.normalize(torch.randn(*grid, dim, generator=g), dim=-1), dim=-1)
        self.pattern = F.normalize(obj_common + 0.8 * F.normalize(torch.randn(*obj, dim, generator=g), dim=-1), dim=-1)
        a = float(np.sqrt(1 / distractor_sim ** 2 - 1))
        self.twin = F.normalize(self.pattern + a * F.normalize(torch.randn(*obj, dim, generator=g), dim=-1), dim=-1)

    def frame(self, target=None, distractor=None) -> torch.Tensor:
        """target / distractor = (row, col) of the block's top-left cell, or None when hidden."""
        f = self.bg.clone()
        for pos, pat in ((distractor, self.twin), (target, self.pattern)):
            if pos is not None:
                r, c = pos
                f[r:r + self.obj[0], c:c + self.obj[1]] = pat
        f = f + self.noise * torch.randn(f.shape, generator=self.g)
        return F.normalize(f, dim=-1)

    def box_px(self, pos, patch_px=16):
        r, c = pos
        return (c * patch_px, r * patch_px, (c + self.obj[1]) * patch_px, (r + self.obj[0]) * patch_px)

    def center_px(self, pos, patch_px=16):
        x0, y0, x1, y1 = self.box_px(pos, patch_px)
        return (x0 + x1) / 2, (y0 + y1) / 2
