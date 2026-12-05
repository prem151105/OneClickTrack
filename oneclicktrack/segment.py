"""Patch-grid helpers and the click -> object-region segmentation.

Everything here works on the (Hp, Wp, C) grid of unit-length patch vectors from `Backbone`.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def kmeans(x: torch.Tensor, k: int, iters: int = 8) -> torch.Tensor:
    """Spherical k-means on unit-length rows of x (N, C). Returns (k', C) unit-length centroids, k' <= k."""
    k = max(1, min(k, x.shape[0]))
    idx = torch.linspace(0, x.shape[0] - 1, k, device=x.device).long()
    c = x[idx].clone()
    for _ in range(iters):
        assign = (x @ c.T).argmax(1)
        for j in range(k):
            members = assign == j
            if members.any():
                c[j] = F.normalize(x[members].mean(0), dim=0)
    return c


def component(mask: np.ndarray, seed: tuple[int, int]) -> np.ndarray:
    """The 8-connected component of `mask` that contains `seed` (the seed itself is always included)."""
    m = mask.copy()
    m[seed] = True
    _, labels = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
    return labels == labels[seed]


def box_mask(shape: tuple[int, int], r0, c0, r1, c1) -> np.ndarray:
    """Boolean mask of the inclusive patch box [r0..r1] x [c0..c1], clipped to the grid."""
    m = np.zeros(shape, bool)
    m[max(0, int(r0)):max(0, int(r1) + 1), max(0, int(c0)):max(0, int(c1) + 1)] = True
    return m


def bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    rows, cols = np.nonzero(mask)
    return int(rows.min()), int(cols.min()), int(rows.max()), int(cols.max())


def ring(mask: np.ndarray, width: int) -> np.ndarray:
    """Band of `width` patches around `mask`."""
    k = 2 * width + 1
    return cv2.dilate(mask.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool) & ~mask


def ring_prototypes(feats: torch.Tensor, inner: np.ndarray, width: int, k: int) -> torch.Tensor:
    """k-means prototypes of the background ring around `inner` (the whole outside if the ring is empty)."""
    r = ring(inner, width)
    if not r.any():
        r = ~inner
    if not r.any():
        r = inner
    return kmeans(feats[torch.from_numpy(r).to(feats.device)], k)


def object_prototypes(cells: torch.Tensor, k: int) -> torch.Tensor:
    """Global mean + k-means parts of an object's patch vectors (N, C)."""
    return torch.cat([F.normalize(cells.mean(0), dim=0)[None], kmeans(cells, k)])


def foreground(feats: torch.Tensor, obj_protos: torch.Tensor, inner: np.ndarray, allowed: np.ndarray,
               width: int, n_parts: int, margin: float) -> np.ndarray:
    """Patches (within `allowed`) that look more like the object prototypes than like the ring around `inner`."""
    shape = feats.shape[:2]
    flat = feats.reshape(-1, feats.shape[-1])
    bg = ring_prototypes(feats, inner, width, n_parts)
    s_obj = (flat @ obj_protos.T).max(1).values.view(shape).cpu().numpy()
    s_bg = (flat @ bg.T).max(1).values.view(shape).cpu().numpy()
    return (s_obj > s_bg + margin) & allowed


def click_distinctness(feats: torch.Tensor, seed: tuple[int, int]) -> float:
    """1 - mean similarity of the clicked patch to its 8 neighbours. Low (< ~0.15) means the click is on
    something about one patch wide (e.g. a distant person): it cannot be told apart from its surroundings."""
    h, w = feats.shape[:2]
    r, c = seed
    nb = feats[max(0, r - 1):min(h, r + 2), max(0, c - 1):min(w, c + 2)].reshape(-1, feats.shape[-1])
    sims = nb @ feats[seed]
    n = sims.numel() - 1
    return float(1 - (sims.sum() - 1) / max(n, 1))


def segment_click(feats: torch.Tensor, seed: tuple[int, int], cfg) -> np.ndarray:
    """Object region from a single clicked patch.

    1. core   - nearby patches clearly more similar to the clicked patch than the local background level
    2. refine - grow/shrink by "more like the object's parts than like its background ring", 1 patch per round
    3. cut    - a morphological opening removes thin bridges to look-alike neighbours (e.g. a row of cars)
    """
    shape = feats.shape[:2]
    s = (feats @ feats[seed]).cpu().numpy()
    rad = max(3, int(cfg.core_window * max(shape)))
    window = box_mask(shape, seed[0] - rad, seed[1] - rad, seed[0] + rad, seed[1] + rad)
    bg_level = float(np.percentile(s[window], 75))
    region = component((s >= bg_level + cfg.core_rel * (1 - bg_level)) & window, seed)

    for _ in range(cfg.seg_iters):
        r0, c0, r1, c1 = bbox(region)
        grown = box_mask(shape, r0 - 1, c0 - 1, r1 + 1, c1 + 1)
        protos = object_prototypes(feats[torch.from_numpy(region).to(feats.device)], cfg.n_parts)
        new = component(foreground(feats, protos, grown, grown, cfg.ring_width, cfg.n_parts, cfg.seg_margin), seed)
        if np.array_equal(new, region):
            break
        region = new

    opened = cv2.morphologyEx(region.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    if opened.any():
        rows, cols = np.nonzero(opened)
        nearest = int(np.argmin((rows - seed[0]) ** 2 + (cols - seed[1]) ** 2))
        region = component(opened, (rows[nearest], cols[nearest]))
    return region


def segment_box(feats: torch.Tensor, pbox: tuple[int, int, int, int], cfg) -> np.ndarray:
    """Object region inside a user box: the box fixes the extent, only object vs. background is decided."""
    shape = feats.shape[:2]
    inner = box_mask(shape, *pbox)
    protos = kmeans(feats[torch.from_numpy(inner).to(feats.device)], cfg.n_parts + 1)
    fg = foreground(feats, protos, inner, inner, cfg.ring_width, cfg.n_parts, cfg.seg_margin)
    seed = ((pbox[0] + pbox[2]) // 2, (pbox[1] + pbox[3]) // 2)
    if fg[seed]:
        return component(fg, seed)
    return fg if fg.any() else inner
