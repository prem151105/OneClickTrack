"""OneClickTrack command line.

    oneclicktrack video.mp4                                  # interactive: click objects, ENTER to track
    oneclicktrack video.mp4 --points "406,366;652,350" --no-display
    oneclicktrack video.mp4 --boxes "810,238,959,389" --start 17 --no-display

Selection window
    trackbar           choose the start frame
    left click         add an object (its extent is segmented automatically)
    left drag          add an object from a box (most precise)
    right click / z    undo last object        c   clear all
    v                  similarity view: all / object 1 / object 2 ...
    r                  right panel: patch similarity <-> region-match confidence
    g                  patch grid
    ENTER / SPACE      start tracking          q / ESC  quit

While tracking: p / SPACE pause, v view, r map, g grid, q / ESC stop (what was processed is saved).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from .backbone import DEFAULT_MODEL, MODELS
from .config import PRESETS, TrackerConfig
from .pipeline import Selection, Video, add_selection, build, plot_trajectories, run, run_zoom
from .viz import HEADER, color_for, compose, label, render_similarity, render_tracking

WIN = "OneClickTrack"


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="oneclicktrack", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video")
    p.add_argument("--model", default=DEFAULT_MODEL, choices=list(MODELS), help="frozen backbone")
    p.add_argument("--size", default="auto",
                   help="network input long side (multiple of the patch size) or 'auto' (default): raised "
                        "automatically when the selected objects are small")
    p.add_argument("--engine", default="zoom", choices=["zoom", "region"],
                   help="zoom = current tracker (default); region = first version, kept for comparison")
    p.add_argument("--preset", default="full", choices=PRESETS, help="variant of the region engine")
    p.add_argument("--out", default=None, help="output path without extension (default outputs/<video>_oneclick)")
    p.add_argument("--start", type=int, default=0, help="start frame")
    p.add_argument("--end", type=int, default=-1, help="last frame (-1 = end of the video)")
    p.add_argument("--points", default=None, help='headless: "x,y;x,y" clicks on the start frame')
    p.add_argument("--boxes", default=None, help='headless: "x0,y0,x1,y1;..." boxes on the start frame')
    p.add_argument("--no-display", action="store_true", help="no window while tracking")
    p.add_argument("--panel", default="patch", choices=["patch", "match", "none"], help="right panel of the output")
    p.add_argument("--display-width", type=int, default=1800)
    p.add_argument("--traj-len", type=int, default=0, help="trajectory length to draw (0 = full)")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--lost-thresh", type=float, default=None)
    p.add_argument("--redetect-thresh", type=float, default=None)
    return p.parse_args(argv)


def _parse_list(text, n):
    out = []
    for item in filter(None, (text or "").split(";")):
        vals = tuple(float(v) for v in item.split(","))
        if len(vals) != n:
            raise SystemExit(f"expected {n} numbers in '{item}'")
        out.append(vals)
    return tuple(out)


class Interactive:
    """OpenCV selection window."""

    def __init__(self, video: Video, bb, tracker, start: int, display_width: int):
        self.video, self.bb, self.tracker = video, bb, tracker
        self.idx = int(np.clip(start, 0, max(0, video.n - 1)))
        self.scale = min(1.0, display_width / (2 * video.w + 4), 1000 / (video.h + HEADER))
        self.events, self.drag = [], None
        self.view, self.grid, self.mode = 0, False, "patch"

    def _xy(self, x, y):
        x, y = x / self.scale, y / self.scale - HEADER
        if x > self.video.w:
            x -= self.video.w + 4
        return float(np.clip(x, 0, self.video.w - 1)), float(np.clip(y, 0, self.video.h - 1))

    def on_mouse(self, event, x, y, *_):
        x, y = self._xy(x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag = [x, y, x, y]
        elif event == cv2.EVENT_MOUSEMOVE and self.drag is not None:
            self.drag[2:] = [x, y]
        elif event == cv2.EVENT_LBUTTONUP and self.drag is not None:
            x0, y0 = self.drag[:2]
            self.drag = None
            if max(abs(x - x0), abs(y - y0)) * self.scale < 8:
                self.events.append(("click", (x0, y0)))
            else:
                self.events.append(("box", (min(x0, x), min(y0, y), max(x0, x), max(y0, y))))
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.events.append(("undo", None))

    def show(self, canvas):
        if self.scale < 1:
            canvas = cv2.resize(canvas, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        cv2.imshow(WIN, canvas)

    def keys(self, key):
        if key == ord("v"):
            self.view = (self.view + 1) % (len(self.tracker.objects) + 1)
        elif key == ord("g"):
            self.grid = not self.grid
        elif key == ord("r"):
            self.mode = "match" if self.mode == "patch" else "patch"

    def select(self) -> int | None:
        v, tr = self.video, self.tracker
        frame = v.read_at(self.idx)
        feats = self.bb(frame)
        cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WIN, self.on_mouse)
        cv2.createTrackbar("frame", WIN, self.idx, max(1, v.n - 1), lambda _: None)
        while True:
            pos = cv2.getTrackbarPos("frame", WIN)
            if pos >= 0 and pos != self.idx:
                f = v.read_at(pos)
                if f is not None:
                    self.idx, frame, feats = pos, f, self.bb(f)
            while self.events:
                ev, data = self.events.pop(0)
                if ev == "undo":
                    tr.remove_last()
                elif ev == "click":
                    o = tr.add_object(feats, *data, self.idx)
                    if o.distinct < 0.15:
                        print(f"[warning] object #{o.oid} is about one patch wide: drag a box around it instead")
                    print(f"[select] object #{o.oid} (click) at {data[0]:.0f},{data[1]:.0f}: "
                          f"{int(o.init_region.sum())} patches, {len(o.distractors)} look-alikes noted")
                else:
                    o = tr.add_object(feats, (data[0] + data[2]) / 2, (data[1] + data[3]) / 2, self.idx, data)
                    print(f"[select] object #{o.oid} (box): {int(o.init_region.sum())} patches")
            self.view = min(self.view, len(tr.objects))
            results = tr.step(feats, self.idx, commit=False)
            left = render_tracking(frame, tr.objects, results)
            right = render_similarity(frame, tr.objects, results, self.view, self.grid, self.mode)
            canvas = compose(left, right, f"OneClickTrack | frame {self.idx} (selection)",
                             f"{self.bb.name} {'patch similarity' if self.mode == 'patch' else 'region match'}")
            for o in tr.objects:
                if o.init_frame == self.idx:
                    m = cv2.resize(o.init_region.astype(np.uint8), (v.w, v.h), interpolation=cv2.INTER_NEAREST)
                    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(canvas[HEADER:, :v.w], cnts, -1, color_for(o.oid), 2)
            if self.drag is not None:
                x0, y0, x1, y1 = map(int, self.drag)
                cv2.rectangle(canvas, (x0, y0 + HEADER), (x1, y1 + HEADER), (255, 255, 255), 2)
            label(canvas, f"{len(tr.objects)} object(s) | L-click/drag add  R-click/z undo  c clear  v view  "
                          f"r map  g grid  ENTER start  q quit", (10, canvas.shape[0] - 12), (200, 200, 200), 0.55)
            self.show(canvas)
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), 27):
                return None
            if key == ord("z"):
                tr.remove_last()
            elif key == ord("c"):
                tr.clear()
            elif key in (13, 10, 32):
                if tr.objects:
                    return self.idx
                print("[select] click at least one object first")
            self.keys(key)


def main(argv=None):
    args = parse_args(argv)
    overrides = {k: v for k, v in (("lost_thresh", args.lost_thresh), ("redetect_thresh", args.redetect_thresh))
                 if v is not None}
    cfg = TrackerConfig.preset(args.preset, **overrides)
    video = Video(args.video)
    sel = Selection(args.start, _parse_list(args.points, 2), _parse_list(args.boxes, 4))
    headless = bool(sel.points or sel.boxes)
    size = args.size if args.size == "auto" else int(args.size)
    bb, tracker = build(args.model, size, cfg, video, sel if headless else None,
                        "cpu" if args.cpu else None, not args.fp32)
    print(f"[oneclicktrack] {video.w}x{video.h} @ {video.fps:.1f} fps, {video.n} frames | {bb.name} on "
          f"{bb.device} | engine '{args.engine}'")

    if headless:
        add_selection(bb, tracker, video, sel, size)
        for w in getattr(tracker, "warnings", []):
            print(f"[warning] {w}")
        start = sel.frame
    else:
        ui = Interactive(video, bb, tracker, args.start, args.display_width)
        start = ui.select()
        if start is None:
            return
    print(f"[oneclicktrack] input long side {bb.long_side} -> grid {tracker.grid[1]}x{tracker.grid[0]} patches, "
          f"{len(tracker.objects)} object(s)")

    out = Path(args.out or f"outputs/{Path(args.video).stem}_oneclick")
    state = {"paused": False}

    def on_frame(canvas, idx):
        if args.no_display:
            return True
        scale = min(1.0, args.display_width / canvas.shape[1], 1000 / canvas.shape[0])
        cv2.imshow(WIN, cv2.resize(canvas, None, fx=scale, fy=scale) if scale < 1 else canvas)
        key = cv2.waitKey(1) & 0xFF
        while True:
            if key in (ord("q"), 27):
                return False
            if key in (ord("p"), 32):
                state["paused"] = not state["paused"]
            if not state["paused"]:
                return True
            key = cv2.waitKey(30) & 0xFF

    def progress(frac, idx, fps):
        if args.no_display and idx % 50 == 0:
            print(f"[track] frame {idx}  {frac * 100:5.1f}%  {fps:.1f} fps")

    if args.engine == "zoom":
        boxes = [tuple(o.box_px) for o in tracker.objects if o.init_frame == start]
        if len(boxes) < len(tracker.objects):
            print("[warning] objects selected on a frame other than the start frame are ignored by the zoom engine")
        if not boxes:
            raise SystemExit("no object was selected on the start frame")
        summary = run_zoom(video, bb, boxes, start, args.end, out, args.panel, args.traj_len, progress, on_frame)
    else:
        summary = run(video, bb, tracker, start, args.end, out, args.panel, args.traj_len, progress, on_frame)
    first = video.read_at(start)
    if first is not None:
        plot_trajectories(summary["rows"], first, out.with_name(out.name + "_trajectories.png"))
    print(f"[oneclicktrack] {summary['frames']} frames in {summary['seconds']}s ({summary['fps']} fps)")
    for o in summary["objects"]:
        print(f"   object #{o['id']}: tracked {o['tracked']}/{o['frames']} frames")
    print(f"   -> {summary['output_video']}\n   -> {summary['output_csv']}")
    if not args.no_display:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
