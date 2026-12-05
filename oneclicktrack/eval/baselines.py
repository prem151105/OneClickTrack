"""Classical OpenCV trackers used as baselines (needs opencv-contrib-python for CSRT/KCF)."""
from __future__ import annotations

import cv2
import numpy as np


def _factory(name: str):
    legacy = getattr(cv2, "legacy", None)
    makers = {
        "csrt": lambda: cv2.TrackerCSRT_create() if hasattr(cv2, "TrackerCSRT_create") else legacy.TrackerCSRT_create(),
        "kcf": lambda: cv2.TrackerKCF_create() if hasattr(cv2, "TrackerKCF_create") else legacy.TrackerKCF_create(),
        "mil": lambda: cv2.TrackerMIL_create(),
    }
    if name not in makers:
        raise ValueError(f"unknown OpenCV tracker {name}")
    return makers[name]


class OpenCVTracker:
    def __init__(self, name: str):
        self.name = name
        self._make = _factory(name)
        self.box = None

    def init(self, frame: np.ndarray, xywh):
        self.t = self._make()
        self.box = tuple(float(v) for v in xywh)
        self.t.init(frame, tuple(int(round(v)) for v in xywh))

    def update(self, frame: np.ndarray):
        ok, box = self.t.update(frame)
        if ok:
            self.box = tuple(float(v) for v in box)
        return self.box  # keep the last box when the tracker reports failure


def available() -> list[str]:
    out = []
    for n in ("csrt", "kcf", "mil"):
        try:
            _factory(n)()
            out.append(n)
        except Exception:  # noqa: BLE001
            pass
    return out
