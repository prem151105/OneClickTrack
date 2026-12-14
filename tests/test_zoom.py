"""ZoomTracker on synthetic images with a random-projection backbone (no model download)."""
import types

import cv2
import numpy as np
import torch

from oneclicktrack.eval.metrics import iou
from oneclicktrack.zoom import ZoomConfig, ZoomTracker


class FakeViT:
    """Patch embedding with fixed random filters: enough texture information to test the tracking logic."""

    def __init__(self):
        g = torch.Generator().manual_seed(0)
        self.f = torch.randn(96, 3, 16, 16, generator=g)

    def forward_intermediates(self, x, indices, norm, output_fmt, intermediates_only):
        y = torch.nn.functional.conv2d(torch.nn.functional.avg_pool2d(x, 3, 1, 1), self.f, stride=16)
        return [y for _ in indices]


def backbone():
    return types.SimpleNamespace(device=torch.device("cpu"), dtype=torch.float32, patch=16, model=FakeViT())


def scene(n=25, size=48, hide=()):
    rng = np.random.default_rng(0)
    bg = cv2.resize(rng.integers(60, 120, (30, 40, 3), np.uint8), (640, 480), interpolation=cv2.INTER_CUBIC)
    obj = cv2.resize(rng.integers(0, 255, (4, 4, 3), np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
    frames, gt = [], []
    for i in range(n):
        x, y = 100 + 6 * i, 200 + 2 * i
        f = bg.copy()
        if i not in hide:
            f[y:y + size, x:x + size] = obj
        frames.append(f)
        gt.append((x, y, size, size))
    return frames, np.array(gt, float)


def test_follows_moving_object():
    frames, gt = scene()
    t = ZoomTracker(backbone(), ZoomConfig())
    t.init(frames[0], gt[0])
    pred = [gt[0]] + [t.update(f)[0] for f in frames[1:]]
    assert iou(np.array(pred), gt).mean() > 0.6


def test_hidden_object_lowers_confidence():
    frames, gt = scene(hide=(12, 13, 14))
    t = ZoomTracker(backbone(), ZoomConfig())
    t.init(frames[0], gt[0])
    conf = [1.0] + [t.update(f)[1] for f in frames[1:]]
    assert max(conf[12:15]) < 0.6 * np.mean(conf[5:12])


def test_box_size_is_bounded():
    frames, gt = scene()
    t = ZoomTracker(backbone(), ZoomConfig(max_change=1.5))
    t.init(frames[0], gt[0])
    for f in frames[1:]:
        (_, _, w, h), _, _ = t.update(f)
        assert 48 / 1.5 - 1e-6 <= w <= 48 * 1.5 + 1e-6 and 48 / 1.5 - 1e-6 <= h <= 48 * 1.5 + 1e-6
