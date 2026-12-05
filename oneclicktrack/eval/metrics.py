"""Standard single-object tracking metrics (OTB / LaSOT protocol). Boxes are (x, y, w, h)."""
from __future__ import annotations

import numpy as np

IOU_THRESHOLDS = np.linspace(0, 1, 21)
PIXEL_THRESHOLDS = np.arange(0, 51)
NORM_THRESHOLDS = np.linspace(0, 0.5, 51)


def valid_mask(gt: np.ndarray) -> np.ndarray:
    gt = np.asarray(gt, float)
    return np.isfinite(gt).all(1) & (gt[:, 2] > 0) & (gt[:, 3] > 0)


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = np.asarray(a, float), np.asarray(b, float)
    x0 = np.maximum(a[:, 0], b[:, 0])
    y0 = np.maximum(a[:, 1], b[:, 1])
    x1 = np.minimum(a[:, 0] + a[:, 2], b[:, 0] + b[:, 2])
    y1 = np.minimum(a[:, 1] + a[:, 3], b[:, 1] + b[:, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    union = a[:, 2] * a[:, 3] + b[:, 2] * b[:, 3] - inter
    out = np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)
    return np.nan_to_num(out)


def center_error(a: np.ndarray, b: np.ndarray, normalize_by: np.ndarray | None = None) -> np.ndarray:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ca = a[:, :2] + a[:, 2:] / 2
    cb = b[:, :2] + b[:, 2:] / 2
    d = ca - cb
    if normalize_by is not None:
        d = d / np.maximum(np.asarray(normalize_by, float)[:, 2:], 1e-6)
    return np.nan_to_num(np.hypot(d[:, 0], d[:, 1]), nan=1e6, posinf=1e6)


def sequence_scores(pred: np.ndarray, gt: np.ndarray) -> dict:
    """Per-sequence curves. Frame 0 (the initialisation) is excluded, as in the OTB toolkit's OPE."""
    pred, gt = np.asarray(pred, float)[1:], np.asarray(gt, float)[1:]
    n = min(len(pred), len(gt))
    pred, gt = pred[:n], gt[:n]
    m = valid_mask(gt)
    pred, gt = pred[m], gt[m]
    ious = iou(pred, gt)
    err = center_error(pred, gt)
    nerr = center_error(pred, gt, normalize_by=gt)
    return {
        "success": np.array([(ious > t).mean() for t in IOU_THRESHOLDS]),
        "precision": np.array([(err <= t).mean() for t in PIXEL_THRESHOLDS]),
        "norm_precision": np.array([(nerr <= t).mean() for t in NORM_THRESHOLDS]),
        "mean_iou": float(ious.mean()) if len(ious) else 0.0,
        "frames": int(len(ious)),
    }


def summarize(per_seq: list[dict]) -> dict:
    """Average the curves over sequences (each sequence weighs the same, as in OTB)."""
    succ = np.mean([s["success"] for s in per_seq], 0)
    prec = np.mean([s["precision"] for s in per_seq], 0)
    nprec = np.mean([s["norm_precision"] for s in per_seq], 0)
    return {
        "AUC": float(succ.mean()),          # area under the success curve
        "Success@0.5": float(succ[10]),
        "Precision@20px": float(prec[20]),
        "NormPrecision@0.2": float(nprec[20]),
        "mIoU": float(np.mean([s["mean_iou"] for s in per_seq])),
        "success_curve": succ.tolist(),
        "precision_curve": prec.tolist(),
        "sequences": len(per_seq),
    }
