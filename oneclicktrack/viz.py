"""Split-screen rendering: tracking view (left) | DINO similarity view (right)."""
from __future__ import annotations

import colorsys

import cv2
import numpy as np

HEADER = 34
FONT = cv2.FONT_HERSHEY_SIMPLEX
_BASE = [(60, 60, 255), (255, 150, 30), (60, 220, 60), (0, 210, 255), (230, 70, 230),
         (255, 255, 70), (150, 90, 255), (120, 255, 200), (0, 140, 255), (255, 120, 160)]  # BGR


def color_for(oid: int) -> tuple[int, int, int]:
    if oid <= len(_BASE):
        return _BASE[oid - 1]
    r, g, b = colorsys.hsv_to_rgb((oid * 0.618034) % 1.0, 0.85, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


def label(img, text, org, color, scale=0.5, thick=1):
    (tw, th), bl = cv2.getTextSize(text, FONT, scale, thick)
    x, y = int(org[0]), max(th + 4, int(org[1]))
    cv2.rectangle(img, (x, y - th - 4), (x + tw + 6, y + bl - 1), (20, 20, 20), -1)
    cv2.rectangle(img, (x, y - th - 4), (x + 3, y + bl - 1), color, -1)
    cv2.putText(img, text, (x + 5, y - 2), FONT, scale, (255, 255, 255), thick, cv2.LINE_AA)


def _up(grid: np.ndarray, hw) -> np.ndarray:
    return cv2.resize(grid.astype(np.float32), (hw[1], hw[0]), interpolation=cv2.INTER_NEAREST)


def _box(img, box, color, thick=2):
    x0, y0, x1, y1 = map(int, box)
    cv2.rectangle(img, (x0, y0), (x1, y1), (0, 0, 0), thick + 2)
    cv2.rectangle(img, (x0, y0), (x1, y1), color, thick)


def _dashed_circle(img, c, r, color):
    for a in range(0, 360, 30):
        cv2.ellipse(img, (int(c[0]), int(c[1])), (r, r), 0, a, a + 15, color, 2, cv2.LINE_AA)


def _dot(img, c, color, r=6):
    c = (int(c[0]), int(c[1]))
    cv2.circle(img, c, r + 2, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(img, c, r, color, -1, cv2.LINE_AA)
    cv2.circle(img, c, 2, (255, 255, 255), -1, cv2.LINE_AA)


def _trajectory(img, traj, color, max_len=0):
    pts = traj[-max_len:] if max_len else traj
    n, jump = len(pts), 0.15 * max(img.shape[:2])
    for i in range(1, n):
        a, b = pts[i - 1], pts[i]
        if a[1] is None or b[1] is None or np.hypot(b[1] - a[1], b[2] - a[2]) > jump:
            continue
        age = i / n
        faded = tuple(int(c * (0.35 + 0.65 * age)) for c in color)
        cv2.line(img, (int(a[1]), int(a[2])), (int(b[1]), int(b[2])), faded, max(1, int(1 + 3 * age)), cv2.LINE_AA)


def render_tracking(frame, objects, results, traj_len=0) -> np.ndarray:
    out = frame.copy()
    for o in objects:
        _trajectory(out, o.trajectory, color_for(o.oid), traj_len)
    for o, r in zip(objects, results):
        col = color_for(o.oid)
        if r.lost:
            if r.predicted is not None:  # where the motion model expects the hidden object
                _dashed_circle(out, r.predicted, 14, (160, 160, 160))
                label(out, f"#{o.oid} hidden ({r.match:.2f})", (r.predicted[0] + 16, r.predicted[1]), (128, 128, 128), 0.45)
            continue
        _box(out, r.box, col)
        _dot(out, r.center, col)
        label(out, f"#{o.oid}  {r.match:.2f}", (r.box[0], r.box[1] - 4), col, 0.45)
    return out


def _range(r, mode):
    if mode == "match":
        return r.response, float(max(0.0, np.median(r.response))), 1.0
    return r.sim, r.lo, max(r.hi, r.lo + 0.05)


def render_similarity(frame, objects, results, view=0, grid_lines=False, mode="patch") -> np.ndarray:
    """view 0 = all identities (each patch coloured by its best identity); k = identity k only."""
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR).astype(np.float32) * 0.35
    out = gray

    def norm(r):
        m, lo, hi = _range(r, mode)
        return np.clip((m - lo) / (hi - lo), 0, 1)

    if results:
        if view == 0:
            heats = np.stack([np.zeros_like(r.sim) if r.lost else norm(r) ** 1.5 for r in results])
            idx, hmax = heats.argmax(0), heats.max(0)
            pal = np.array([color_for(o.oid) for o in objects], np.float32)
            col = np.stack([_up(pal[idx][..., c], (h, w)) for c in range(3)], -1)
            a = _up(hmax, (h, w))[..., None]
            out = gray * (1 - a) + col * a
        else:
            n = norm(results[view - 1])
            cm = cv2.applyColorMap((n * 255).astype(np.uint8), cv2.COLORMAP_INFERNO).astype(np.float32)
            cm = np.stack([_up(cm[..., c], (h, w)) for c in range(3)], -1)
            a = 0.25 + 0.6 * _up(n, (h, w))[..., None]
            out = gray * (1 - a) + cm * a
    out = np.clip(out, 0, 255).astype(np.uint8)

    if grid_lines and results:
        hp, wp = results[0].sim.shape
        for i in range(1, hp):
            cv2.line(out, (0, int(i * h / hp)), (w, int(i * h / hp)), (70, 70, 70), 1)
        for j in range(1, wp):
            cv2.line(out, (int(j * w / wp), 0), (int(j * w / wp), h), (70, 70, 70), 1)

    for k, (o, r) in enumerate(zip(objects, results), 1):
        if (view and k != view) or r.lost:
            continue
        col = color_for(o.oid)
        m = _up(r.cluster.astype(np.uint8), (h, w)).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, (255, 255, 255), 3)
        cv2.drawContours(out, cnts, -1, col, 1)
        _box(out, r.box, col, 1)
        label(out, f"#{o.oid} {r.match:.2f} | {int(r.cluster.sum())} patches", (r.box[0], r.box[3] + 18), col, 0.42)
    return out


def render_zoom(frame, items, traj_len=0) -> np.ndarray:
    """Tracking view of the zoom engine. items: dicts with oid, box (x0, y0, x1, y1), center, lost, conf, trajectory."""
    out = frame.copy()
    for it in items:
        _trajectory(out, it["trajectory"], color_for(it["oid"]), traj_len)
    for it in items:
        col = color_for(it["oid"])
        if it["lost"]:
            _dashed_circle(out, it["center"], 14, (160, 160, 160))
            label(out, f"#{it['oid']} lost ({it['conf']:.2f})", (it["center"][0] + 16, it["center"][1]), (128, 128, 128), 0.45)
            continue
        _box(out, it["box"], col)
        _dot(out, it["center"], col, 4)
        label(out, f"#{it['oid']}  {it['conf']:.2f}", (it["box"][0], it["box"][1] - 4), col, 0.45)
    return out


def render_response(frame, items) -> np.ndarray:
    """Classifier response of each object inside its searched square, over a darkened frame."""
    h, w = frame.shape[:2]
    out = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR).astype(np.float32) * 0.35
    for it in items:
        cx, cy, side = it["view"]
        if it["response"] is not None:
            r = np.clip(it["response"], 0, 1)
            s = side / r.shape[0]
            m = np.array([[s, 0, cx - side / 2], [0, s, cy - side / 2]], float)
            a = cv2.warpAffine(r.astype(np.float32), m, (w, h))[..., None]
            out = out * (1 - a) + np.array(color_for(it["oid"]), np.float32) * a
    out = np.clip(out, 0, 255).astype(np.uint8)
    for it in items:
        cx, cy, side = it["view"]
        cv2.rectangle(out, (int(cx - side / 2), int(cy - side / 2)), (int(cx + side / 2), int(cy + side / 2)), (90, 90, 90), 1)
        if not it["lost"]:
            _box(out, it["box"], color_for(it["oid"]), 1)
    return out


def compose(left, right, left_title, right_title) -> np.ndarray:
    h, w = left.shape[:2]
    canvas = np.full((h + HEADER, 2 * w + 4, 3), 25, np.uint8)
    canvas[HEADER:, :w] = left
    canvas[HEADER:, w + 4:] = right
    canvas[:, w:w + 4] = 60
    for x, t in ((10, left_title), (w + 14, right_title)):
        cv2.putText(canvas, t, (x, 23), FONT, 0.6, (235, 235, 235), 1, cv2.LINE_AA)
    return canvas


def single(frame_view, title) -> np.ndarray:
    h, w = frame_view.shape[:2]
    canvas = np.full((h + HEADER, w, 3), 25, np.uint8)
    canvas[HEADER:] = frame_view
    cv2.putText(canvas, title, (10, 23), FONT, 0.6, (235, 235, 235), 1, cv2.LINE_AA)
    return canvas
