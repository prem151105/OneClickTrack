"""Video in -> tracked video, CSV and JSON out. Shared by the CLI and the web app."""
from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from .backbone import Backbone, auto_long_side
from .config import TrackerConfig
from .tracker import Tracker
from .viz import compose, render_response, render_similarity, render_tracking, render_zoom, single

MIN_DISTINCT = 0.15   # click distinctness below this = object about one patch wide
MAX_AUTO_SIDE = 1280
CSV_HEADER = ["frame", "object", "lost", "match", "cx", "cy", "x0", "y0", "x1", "y1"]


class Video:
    def __init__(self, path):
        self.path = str(path)
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open video {path}")
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def read_at(self, idx: int):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, f = self.cap.read()
        return f if ok else None

    def release(self):
        self.cap.release()


def open_writer(path: Path, fps: float, size_wh: tuple[int, int]):
    """MPEG-4 writer (always available in OpenCV); `finalize_video` converts it to H.264 afterwards."""
    path.parent.mkdir(parents=True, exist_ok=True)
    p = path.with_suffix(".mp4")
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), fps, size_wh)
    if not w.isOpened():
        raise RuntimeError(f"OpenCV could not open a video writer for {p}")
    return w, p


def finalize_video(path: Path) -> Path:
    """Re-encode to H.264 (yuv420p) so browsers and the web app can play it. Needs imageio-ffmpeg or a
    system ffmpeg; without either the MPEG-4 file is kept (plays in VLC and most desktop players)."""
    import shutil
    import subprocess

    exe = shutil.which("ffmpeg")
    if exe is None:
        try:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:  # noqa: BLE001
            return path
    tmp = path.with_name(path.stem + ".h264.mp4")
    cmd = [exe, "-y", "-loglevel", "error", "-i", str(path), "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-preset", "veryfast", "-crf", "23", "-movflags", "+faststart", str(tmp)]
    if subprocess.run(cmd).returncode == 0 and tmp.exists():
        tmp.replace(path)
    return path


@dataclass
class Selection:
    """Objects to track: clicks (x, y) and/or boxes (x0, y0, x1, y1) in frame pixels, on `frame`."""
    frame: int = 0
    points: tuple = ()
    boxes: tuple = ()


def build(model: str, size, cfg: TrackerConfig, video: Video, selection: Selection | None = None,
          device=None, half=True, backbone: Backbone | None = None):
    """Backbone + tracker with geometry set. size='auto' adapts the input to the smallest selected box."""
    long_side = 768 if size == "auto" else int(size)
    bb = backbone or Backbone(model, long_side, device, half)
    if size == "auto" and selection is not None and selection.boxes:
        bb.long_side = auto_long_side((video.h, video.w), list(selection.boxes), bb.patch)
    elif size != "auto":
        bb.long_side = int(size)
    tracker = Tracker(cfg)
    tracker.set_geometry(bb.grid(video.h, video.w), (video.h, video.w))
    return bb, tracker


def add_selection(bb: Backbone, tracker: Tracker, video: Video, sel: Selection, size="auto"):
    frame = video.read_at(sel.frame)
    if frame is None:
        raise SystemExit(f"cannot read frame {sel.frame}")
    feats = bb(frame)
    for x, y in sel.points:
        tracker.add_object(feats, x, y, sel.frame)
    for b in sel.boxes:
        tracker.add_object(feats, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, sel.frame, b)

    if size == "auto" and sel.points:
        clicks = [o for o in tracker.objects if not o.from_box]
        first_pass = {o.oid: o.distinct for o in tracker.objects}
        boxes = [tuple(o.box_px) for o in tracker.objects if o.from_box]
        small = any(o.distinct < MIN_DISTINCT for o in clicks)
        side = MAX_AUTO_SIDE if small else auto_long_side((video.h, video.w), [tuple(o.box_px) for o in clicks]
                                                          + boxes, bb.patch)
        if side > bb.long_side:
            # re-segment the clicks at a higher input resolution (small objects get more patches)
            bb.long_side = side
            tracker.set_geometry(bb.grid(video.h, video.w), (video.h, video.w))
            tracker.clear()
            feats = bb(frame)
            for x, y in sel.points:
                tracker.add_object(feats, x, y, sel.frame)
            for b in sel.boxes:
                tracker.add_object(feats, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, sel.frame, b)
        for o in tracker.objects:  # judge at the first (base) resolution, where one patch is largest
            o.distinct = first_pass.get(o.oid, o.distinct)
    tracker.warnings = [f"object #{o.oid} looks too small for a single click (it blends into its surroundings); "
                        f"select it with a box instead" for o in tracker.objects if o.distinct < MIN_DISTINCT]
    return feats


def run_zoom(video: Video, bb: Backbone, boxes: list, start: int, end: int = -1, out_path: Path | None = None,
             panel: str = "patch", traj_len: int = 0, progress=None, on_frame=None, stop=None, cfg=None) -> dict:
    """Track `boxes` (x0, y0, x1, y1 on frame `start`) with one ZoomTracker per object. Same outputs as `run`."""
    from .zoom import ZoomConfig, ZoomTracker

    if not boxes:
        raise ValueError("no object selected")
    cfg = cfg or ZoomConfig()
    trackers = [ZoomTracker(bb, cfg) for _ in boxes]
    trajs = [[] for _ in boxes]

    def step(frame, idx):
        items, rows = [], []
        for i, (t, b) in enumerate(zip(trackers, boxes)):
            if idx == start:
                t.init(frame, (b[0], b[1], b[2] - b[0], b[3] - b[1]))
                (x, y, w, h), conf, lost = t.box(), 1.0, False
            else:
                (x, y, w, h), conf, lost = t.update(frame)
            c = (x + w / 2, y + h / 2)
            trajs[i].append((idx, None, None) if lost else (idx, *c))
            resp = t.last_crop_response
            items.append({"oid": i + 1, "box": (x, y, x + w, y + h), "center": c, "lost": lost, "conf": conf,
                          "trajectory": trajs[i], "view": t.view,
                          "response": None if resp is None or panel == "none" else (resp / t.ref).cpu().numpy()})
            rows.append([idx, i + 1, int(lost), round(conf, 4),
                         *(("",) * 6 if lost else tuple(round(float(v), 1) for v in (*c, x, y, x + w, y + h)))])
        return items, rows

    def draw(frame, items, title):
        left = render_zoom(frame, items, traj_len)
        if panel == "none":
            return single(left, title)
        return compose(left, render_response(frame, items), title, f"{bb.name} classifier response")

    s = _loop(video, start, end, out_path, step, draw, progress, on_frame, stop)
    s["summary"].update(engine="zoom", model=bb.name, crop=cfg.crop)
    return _finish(s, out_path, [{"id": i + 1} for i in range(len(boxes))], asdict(cfg))


def run(video: Video, bb: Backbone, tracker: Tracker, start: int, end: int = -1, out_path: Path | None = None,
        panel: str = "patch", traj_len: int = 0, progress=None, on_frame=None, stop=None) -> dict:
    """Track with the region-matching engine (the first version of the project, kept for comparison)."""
    tracker.prepare_start(start)

    def step(frame, idx):
        results = tracker.step(bb(frame), idx)
        rows = [[idx, o.oid, int(r.lost), round(r.match, 4),
                 *(("", "") if r.lost else (round(r.center[0], 1), round(r.center[1], 1))),
                 *(("",) * 4 if r.lost else tuple(round(float(b), 1) for b in r.box))]
                for o, r in zip(tracker.objects, results)]
        return results, rows

    def draw(frame, results, title):
        left = render_tracking(frame, tracker.objects, results, traj_len)
        if panel == "none":
            return single(left, title)
        name = "patch similarity" if panel == "patch" else "region-match confidence"
        return compose(left, render_similarity(frame, tracker.objects, results, 0, False, panel), title, f"{bb.name} {name}")

    s = _loop(video, start, end, out_path, step, draw, progress, on_frame, stop)
    s["summary"].update(engine="region", model=bb.name, input_long_side=bb.long_side, grid=list(tracker.grid))
    return _finish(s, out_path, [{"id": o.oid, "keyframes": len(o.bank) - 1, "distractors": len(o.distractors)}
                                 for o in tracker.objects], tracker.cfg.to_dict())


def _loop(video, start, end, out_path, step, draw, progress, on_frame, stop) -> dict:
    """Read frames, call step(frame, idx) -> (state, csv rows) and draw(frame, state, title), write the video."""
    end = video.n - 1 if end < 0 else min(end, video.n - 1)
    writer, video_path, rows = None, None, []
    video.cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    t0, n, idx = time.time(), 0, start
    while idx <= end:
        ok, frame = video.cap.read()
        if not ok:
            break
        state, new = step(frame, idx)
        rows += new
        n += 1
        fps = n / max(time.time() - t0, 1e-6)
        if out_path is not None or on_frame is not None:
            canvas = draw(frame, state, f"OneClickTrack | frame {idx} | {fps:.1f} fps")
            if out_path is not None:
                if writer is None:
                    writer, video_path = open_writer(Path(out_path), video.fps, (canvas.shape[1], canvas.shape[0]))
                writer.write(canvas)
            if on_frame is not None and on_frame(canvas, idx) is False:
                break
        if progress is not None:
            progress((idx - start + 1) / max(1, end - start + 1), idx, fps)
        if stop is not None and stop():
            break
        idx += 1
    if writer is not None:
        writer.release()
        finalize_video(video_path)
    elapsed = time.time() - t0
    return {"rows": rows, "video_path": video_path,
            "summary": {"video": str(video.path), "frames": n, "start": start, "seconds": round(elapsed, 2),
                        "fps": round(n / max(elapsed, 1e-6), 2)}}


def _finish(s, out_path, objects, config) -> dict:
    summary, rows = s["summary"], s["rows"]
    summary["objects"] = []
    for o in objects:
        mine = [r for r in rows if r[1] == o["id"]]
        lost = sum(r[2] for r in mine)
        summary["objects"].append({**o, "frames": len(mine), "tracked": len(mine) - lost, "lost": lost})
    if out_path is not None:
        base = Path(out_path)
        with open(base.with_suffix(".csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(CSV_HEADER)
            w.writerows(rows)
        summary["output_video"] = str(s["video_path"])
        summary["output_csv"] = str(base.with_suffix(".csv"))
        summary["config"] = config
        base.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    summary["rows"] = rows
    return summary


def plot_trajectories(rows, frame_bgr, path: Path):
    """Trajectories of all objects drawn over a frame -> PNG."""
    from .viz import color_for
    img = (frame_bgr * 0.6).astype(np.uint8)
    by_obj = {}
    for r in rows:
        if not r[2]:
            by_obj.setdefault(r[1], []).append((r[4], r[5]))
    for oid, pts in by_obj.items():
        pts = np.array(pts, np.int32)
        if len(pts) > 1:
            cv2.polylines(img, [pts], False, color_for(oid), 2, cv2.LINE_AA)
        if len(pts):
            cv2.circle(img, tuple(pts[0]), 6, color_for(oid), -1)
            cv2.putText(img, f"#{oid}", (int(pts[-1][0]) + 6, int(pts[-1][1])), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        color_for(oid), 2, cv2.LINE_AA)
    cv2.imwrite(str(path), img)
    return path
