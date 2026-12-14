"""Optional box refinement with a promptable image segmenter (SAM 2.1). Not a tracker: no video memory is used.

The tracker's box prompts the segmenter on a zoomed crop; the mask's bounding box is the refined box. Annotated
boxes do not always equal the mask extent (a face, a part of an object), so the mapping mask box -> target box is
calibrated on the first frame, and the refiner switches itself off when the first-frame mask disagrees with the box.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch


def _iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    i = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    return i / max(a[2] * a[3] + b[2] * b[3] - i, 1e-9)


class SamRefiner:
    def __init__(self, device, model="facebook/sam2.1-hiera-tiny"):
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self.p = SAM2ImagePredictor.from_pretrained(model, device=str(device))
        self.device = torch.device(device)

    def _mask_box(self, frame, box, context=2.5, res=768):
        x, y, w, h = box
        side = max(16.0, context * max(w, h))
        ox, oy, s = x + w / 2 - side / 2, y + h / 2 - side / 2, res / side
        crop = cv2.warpAffine(frame, np.array([[s, 0, -s * ox], [0, s, -s * oy]], float), (res, res))
        prompt = np.array([(x - ox) * s, (y - oy) * s, (x + w - ox) * s, (y + h - oy) * s], np.float32)
        with torch.inference_mode(), torch.autocast(self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"):
            self.p.set_image(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            m, _, _ = self.p.predict(box=prompt, multimask_output=False)
        ys, xs = np.where(m[0] > 0)
        if len(xs) < 20:
            return None
        x0, x1 = np.percentile(xs, [0.2, 99.8])  # ignore stray pixels
        y0, y1 = np.percentile(ys, [0.2, 99.8])
        return x0 / s + ox, y0 / s + oy, (x1 - x0 + 1) / s, (y1 - y0 + 1) / s

    def init(self, frame, box, min_iou=0.5):
        m = self._mask_box(frame, box)
        self.ok = m is not None and _iou(m, box) >= min_iou
        if self.ok:
            self.rel = ((box[0] - m[0]) / m[2], (box[1] - m[1]) / m[3], box[2] / m[2], box[3] / m[3])

    def __call__(self, frame, box, min_iou=0.4):
        """Refined (x, y, w, h), or None when the segmenter is switched off or disagrees with the tracker."""
        if not self.ok:
            return None
        m = self._mask_box(frame, box)
        if m is None:
            return None
        r = self.rel
        b = (m[0] + r[0] * m[2], m[1] + r[1] * m[3], r[2] * m[2], r[3] * m[3])
        return b if _iou(b, box) >= min_iou else None
