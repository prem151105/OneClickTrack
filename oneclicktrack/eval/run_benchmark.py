"""Run OneClickTrack variants and OpenCV baselines on a benchmark (OTB layout).

    python -m oneclicktrack.eval.run_benchmark --root /path/to/OTB100 --out results/otb \
        --methods full base no-kalman no-distractor no-border no-memory cluster-box csrt kcf

DINO features of every frame are computed once per sequence and shared by all OneClickTrack variants,
so the ablation costs little more than a single run. Results: <out>/<method>/<seq>.txt (x,y,w,h per
frame) and <out>/<method>/<seq>.json (timing).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from ..backbone import DEFAULT_MODEL, MODELS, Backbone, auto_long_side
from ..config import PRESETS, TrackerConfig
from ..tracker import Tracker
from .baselines import OpenCVTracker
from .datasets import load_otb

CV_METHODS = ("csrt", "kcf", "mil")


def xyxy_to_xywh(b):
    return [b[0], b[1], b[2] - b[0], b[3] - b[1]]


def run_oneclick(feats, frame_hw, grid, gt0, cfg: TrackerConfig, device) -> tuple[np.ndarray, float]:
    tr = Tracker(cfg)
    tr.set_geometry(grid, frame_hw)
    x, y, w, h = gt0
    f0 = feats[0].to(device).float()
    o = tr.add_object(f0, x + w / 2, y + h / 2, 0, (x, y, x + w, y + h))
    tr.prepare_start(0)
    out = np.zeros((len(feats), 4))
    last = np.array([x, y, w, h], float)
    t = time.time()
    for i in range(len(feats)):
        r = tr.step(feats[i].to(device).float(), i)[0]
        if not r.lost:
            last = np.array(xyxy_to_xywh(r.box), float)
        elif r.predicted is not None:  # hidden: report the motion prediction with the last size
            last = np.array([r.predicted[0] - last[2] / 2, r.predicted[1] - last[3] / 2, last[2], last[3]])
        out[i] = last
    if device.type == "cuda":
        torch.cuda.synchronize()
    return out, time.time() - t


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--out", default="results/otb")
    p.add_argument("--methods", nargs="+", default=["full", "base", "csrt", "kcf"])
    p.add_argument("--model", default=DEFAULT_MODEL, choices=list(MODELS))
    p.add_argument("--base-size", type=int, default=640, help="input long side before the adaptive increase")
    p.add_argument("--max-size", type=int, default=1024)
    p.add_argument("--fixed-size", action="store_true", help="disable adaptive resolution (ablation)")
    p.add_argument("--seqs", nargs="*", default=None)
    p.add_argument("--max-seqs", type=int, default=0)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--skip-existing", action="store_true")
    args = p.parse_args(argv)

    for m in args.methods:
        if m not in PRESETS and m not in CV_METHODS:
            raise SystemExit(f"unknown method {m}")
    seqs = load_otb(args.root, args.seqs)
    if args.max_seqs:
        seqs = seqs[:args.max_seqs]
    print(f"[bench] {len(seqs)} sequences, methods: {args.methods}")
    out = Path(args.out)
    ours = [m for m in args.methods if m in PRESETS]
    cvs = [m for m in args.methods if m in CV_METHODS]
    bb = Backbone(args.model, args.base_size) if ours else None
    device = bb.device if bb else torch.device("cpu")
    meta = {"model": args.model, "base_size": args.base_size, "max_size": args.max_size,
            "adaptive": not args.fixed_size, "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2))

    t_all = time.time()
    for si, seq in enumerate(seqs):
        todo_ours = [m for m in ours if not (args.skip_existing and (out / m / f"{seq.name}.txt").exists())]
        todo_cv = [m for m in cvs if not (args.skip_existing and (out / m / f"{seq.name}.txt").exists())]
        if not todo_ours and not todo_cv:
            continue
        frames = [cv2.imread(f) for f in seq.frames]
        H, W = frames[0].shape[:2]
        x, y, w, h = seq.gt[0]
        line = f"[bench] {si + 1}/{len(seqs)} {seq.name} ({len(frames)} frames, {W}x{H}, target {w:.0f}x{h:.0f})"

        if todo_ours:
            bb.long_side = args.base_size if args.fixed_size else auto_long_side(
                (H, W), [(x, y, x + w, y + h)], bb.patch, base=args.base_size, max_side=args.max_size)
            grid = bb.grid(H, W)
            t = time.time()
            feats = []
            for i in range(0, len(frames), args.batch):
                feats.append(bb.batch(frames[i:i + args.batch]).half().cpu())
            if device.type == "cuda":
                torch.cuda.synchronize()
            feats = torch.cat(feats)
            t_feat = time.time() - t
            line += f" | input {bb.long_side}px grid {grid[1]}x{grid[0]} feat {len(frames) / t_feat:.0f} fps"
            for m in todo_ours:
                boxes, t_track = run_oneclick(feats, (H, W), grid, seq.gt[0], TrackerConfig.preset(m), device)
                _save(out, m, seq.name, boxes, len(frames), t_feat + t_track,
                      {"feature_s": t_feat, "track_s": t_track, "input_long_side": bb.long_side})
                line += f" | {m} {len(frames) / (t_feat + t_track):.1f} fps"
            del feats

        for m in todo_cv:
            trk = OpenCVTracker(m)
            boxes = np.zeros((len(frames), 4))
            boxes[0] = seq.gt[0]
            t = time.time()
            trk.init(frames[0], seq.gt[0])
            for i in range(1, len(frames)):
                boxes[i] = trk.update(frames[i])
            dt = time.time() - t
            _save(out, m, seq.name, boxes, len(frames), dt, {})
            line += f" | {m} {len(frames) / dt:.0f} fps"
        print(line, flush=True)
    print(f"[bench] done in {(time.time() - t_all) / 60:.1f} min -> {out}")


def _save(out: Path, method: str, name: str, boxes: np.ndarray, n: int, seconds: float, extra: dict):
    d = out / method
    d.mkdir(parents=True, exist_ok=True)
    np.savetxt(d / f"{name}.txt", boxes, fmt="%.2f", delimiter=",")
    (d / f"{name}.json").write_text(json.dumps({"frames": n, "seconds": seconds, "fps": n / max(seconds, 1e-9),
                                                **extra}))


if __name__ == "__main__":
    main()
