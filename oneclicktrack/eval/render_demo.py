"""Side-by-side comparison videos/GIFs on benchmark sequences: base tracker vs. OneClickTrack.

    python -m oneclicktrack.eval.render_demo --root OTB100 --seqs Girl2 Liquor --out assets
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from ..backbone import DEFAULT_MODEL, Backbone, auto_long_side
from ..config import TrackerConfig
from ..pipeline import finalize_video
from ..tracker import Tracker
from .datasets import load_otb

GT_COLOR = (255, 255, 255)
COLORS = {"base": (60, 60, 255), "full": (60, 220, 60)}
NAMES = {"base": "Base region matcher", "full": "OneClickTrack"}


def _track(feats, hw, grid, gt0, preset, device):
    tr = Tracker(TrackerConfig.preset(preset))
    tr.set_geometry(grid, hw)
    x, y, w, h = gt0
    tr.add_object(feats[0].to(device).float(), x + w / 2, y + h / 2, 0, (x, y, x + w, y + h))
    tr.prepare_start(0)
    out = []
    for i in range(len(feats)):
        r = tr.step(feats[i].to(device).float(), i)[0]
        out.append((r.box, r.lost, r.match))
    return out


def _panel(frame, gt, res, key, idx):
    img = frame.copy()
    x, y, w, h = gt
    if w > 0 and h > 0:
        cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), GT_COLOR, 1, cv2.LINE_AA)
    box, lost, match = res
    col = COLORS[key]
    if lost or box is None:
        cv2.putText(img, "LOST", (10, img.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (128, 128, 128), 2, cv2.LINE_AA)
    else:
        x0, y0, x1, y1 = map(int, box)
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 0, 0), 4)
        cv2.rectangle(img, (x0, y0), (x1, y1), col, 2)
    bar = np.full((28, img.shape[1], 3), 25, np.uint8)
    cv2.putText(bar, f"{NAMES[key]}  #{idx}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def render(seq, bb: Backbone, out_dir: Path, max_frames=400, gif_width=720, gif_step=2):
    frames = [cv2.imread(f) for f in seq.frames[:max_frames]]
    H, W = frames[0].shape[:2]
    x, y, w, h = seq.gt[0]
    bb.long_side = auto_long_side((H, W), [(x, y, x + w, y + h)], bb.patch, base=640, max_side=1024)
    grid = bb.grid(H, W)
    feats = torch.cat([bb.batch(frames[i:i + 16]).half().cpu() for i in range(0, len(frames), 16)])
    res = {k: _track(feats, (H, W), grid, seq.gt[0], k, bb.device) for k in ("base", "full")}
    canv = [np.hstack([_panel(f, seq.gt[i], res["base"][i], "base", i), np.full((H + 28, 4, 3), 60, np.uint8),
                       _panel(f, seq.gt[i], res["full"][i], "full", i)]) for i, f in enumerate(frames)]
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4 = out_dir / f"compare_{seq.name}.mp4"
    wr = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), 25, (canv[0].shape[1], canv[0].shape[0]))
    for c in canv:
        wr.write(c)
    wr.release()
    finalize_video(mp4)
    _gif(canv[::gif_step], out_dir / f"compare_{seq.name}.gif", gif_width)
    return mp4


def _gif(frames, path: Path, width: int):
    from PIL import Image

    s = width / frames[0].shape[1]
    imgs = [Image.fromarray(cv2.cvtColor(cv2.resize(f, None, fx=s, fy=s, interpolation=cv2.INTER_AREA),
                                         cv2.COLOR_BGR2RGB)) for f in frames]
    pal = [im.convert("P", palette=Image.ADAPTIVE, colors=128) for im in imgs]
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=80, loop=0, optimize=True)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--seqs", nargs="+", required=True)
    p.add_argument("--out", default="assets")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--max-frames", type=int, default=400)
    a = p.parse_args(argv)
    bb = Backbone(a.model, 640)
    for s in load_otb(a.root, a.seqs, verbose=False):
        print("[demo]", render(s, bb, Path(a.out), a.max_frames))


if __name__ == "__main__":
    main()
