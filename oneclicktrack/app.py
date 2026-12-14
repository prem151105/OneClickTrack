"""OneClickTrack web app (Gradio).

    python app.py            # then open http://127.0.0.1:7860

Upload a video, pick the start frame, click every object you want to follow, press Track.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

from .backbone import DEFAULT_MODEL, MODELS, Backbone
from .config import TrackerConfig
from .pipeline import Selection, Video, add_selection, build, plot_trajectories, run, run_zoom
from .viz import color_for, render_similarity

_BACKBONES: dict = {}
_FEATS: dict = {}


def _backbone(name: str) -> Backbone:
    if name not in _BACKBONES:
        _BACKBONES[name] = Backbone(name, 768)
    return _BACKBONES[name]


def _rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _split(items):
    """Selection entries: [x, y] = click, [x0, y0, x1, y1] = box, [x, y, 0] = first corner of a box in progress."""
    pts = tuple(tuple(i) for i in items if len(i) == 2)
    boxes = tuple((min(i[0], i[2]), min(i[1], i[3]), max(i[0], i[2]), max(i[1], i[3])) for i in items if len(i) == 4)
    return pts, boxes


def _draw(frame_bgr, items):
    img = frame_bgr.copy()
    k = 0
    for it in items:
        if len(it) == 3:  # pending corner
            x, y = int(it[0]), int(it[1])
            cv2.drawMarker(img, (x, y), (255, 255, 255), cv2.MARKER_CROSS, 22, 2)
            continue
        k += 1
        c = color_for(k)
        if len(it) == 2:
            x, y = int(it[0]), int(it[1])
            cv2.circle(img, (x, y), 9, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(img, (x, y), 7, c, -1, cv2.LINE_AA)
        else:
            x0, y0, x1, y1 = map(int, (min(it[0], it[2]), min(it[1], it[3]), max(it[0], it[2]), max(it[1], it[3])))
            cv2.rectangle(img, (x0, y0), (x1, y1), c, 2)
            x, y = x1, y0
        cv2.putText(img, f"#{k}", (x + 10, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, f"#{k}", (x + 10, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, c, 2, cv2.LINE_AA)
    return img


def preview(video_path, frame_idx, items, model, size):
    """Frame with the selection, and DINO's view of each object (segmented region + similarity)."""
    if not video_path:
        return None, None
    v = Video(video_path)
    frame = v.read_at(int(frame_idx))
    v.release()
    if frame is None:
        return None, None
    left = _draw(frame, items)
    pts, boxes = _split(items)
    if not pts and not boxes:
        return _rgb(left), None
    vid = Video(video_path)
    bb = _backbone(model)
    sz = size if size == "auto" else int(size)
    sel = Selection(int(frame_idx), pts, boxes)
    _, tracker = build(model, sz, TrackerConfig(), vid, sel, backbone=bb)
    feats = add_selection(bb, tracker, vid, sel, sz)
    vid.release()
    for w in getattr(tracker, "warnings", []):
        gr.Warning(w + " (switch Selection mode to Box).")
    results = tracker.step(feats, int(frame_idx), commit=False)
    right = render_similarity(frame, tracker.objects, results)
    for o in tracker.objects:
        m = cv2.resize(o.init_region.astype(np.uint8), (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(left, cnts, -1, color_for(o.oid), 3)
    return _rgb(left), _rgb(right)


def build_ui():
    with gr.Blocks(title="OneClickTrack", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# OneClickTrack\nClick any object in a video and follow it through every frame: no training, "
                    "no detector, no class list. **1** upload a video **2** choose the start frame "
                    "**3** click the objects (use *Box* mode for small objects: click two opposite corners) "
                    "**4** press *Track*.")
        points = gr.State([])
        with gr.Row():
            with gr.Column(scale=1):
                video_in = gr.Video(label="Video", sources=["upload"])
                frame_slider = gr.Slider(0, 1, value=0, step=1, label="Start frame")
                mode = gr.Radio(["Click", "Box"], value="Click", label="Selection mode",
                                info="Click = one click per object. Box = two clicks (opposite corners), "
                                     "best for small objects such as distant people")
                with gr.Accordion("Settings", open=False):
                    model = gr.Dropdown(list(MODELS), value=DEFAULT_MODEL, label="Backbone")
                    size = gr.Dropdown(["auto", "512", "640", "768", "1024"], value="auto",
                                       label="Input size (long side, px)")
                    preset = gr.Dropdown([("Zoom tracker (current)", "zoom"), ("Region matcher (first version)", "region")],
                                         value="zoom", label="Tracker")
                    panel = gr.Radio(["patch", "match", "none"], value="patch", label="Right panel in the output")
                    max_frames = gr.Slider(10, 3000, value=300, step=10, label="Max frames to process")
                with gr.Row():
                    undo = gr.Button("Undo click")
                    clear = gr.Button("Clear")
                track_btn = gr.Button("Track", variant="primary")
            with gr.Column(scale=2):
                with gr.Row():
                    frame_img = gr.Image(label="Click the objects to track", interactive=False, type="numpy")
                    sim_img = gr.Image(label="What the model sees (similarity to each clicked object)",
                                       interactive=False, type="numpy")
                video_out = gr.Video(label="Result")
                with gr.Row():
                    traj_img = gr.Image(label="Trajectories", interactive=False, type="filepath")
                    files = gr.File(label="Downloads (video, CSV, JSON)", file_count="multiple")
                summary = gr.JSON(label="Summary")

        def on_upload(path):
            if not path:
                return gr.update(maximum=1, value=0), None, None, []
            v = Video(path)
            n = max(1, v.n - 1)
            v.release()
            img, _ = preview(path, 0, [], DEFAULT_MODEL, "auto")
            return gr.update(maximum=n, value=0), img, None, []

        def on_frame(path, idx, pts, m, s):
            img, sim = preview(path, idx, [], m, s)
            return img, None, []

        def on_click(path, idx, pts, m, s, md, evt: gr.SelectData):
            x, y = (float(v) for v in evt.index)
            pts = [list(p) for p in pts]
            if md == "Box":
                if pts and len(pts[-1]) == 3:  # second corner closes the box
                    cx, cy, _ = pts.pop()
                    if abs(x - cx) > 3 and abs(y - cy) > 3:
                        pts.append([cx, cy, x, y])
                else:
                    pts.append([x, y, 0])
            else:
                pts = [p for p in pts if len(p) != 3] + [[x, y]]
            img, sim = preview(path, idx, pts, m, s)
            return img, sim, pts

        def on_undo(path, idx, pts, m, s):
            pts = list(pts)[:-1]
            img, sim = preview(path, idx, pts, m, s)
            return img, sim, pts

        def on_track(path, idx, pts, m, s, pr, pan, mx, progress=gr.Progress()):
            if not path or not pts:
                raise gr.Error("Upload a video and click at least one object first.")
            p2, bx = _split(pts)
            if not p2 and not bx:
                raise gr.Error("Select at least one object first.")
            vid = Video(path)
            sel = Selection(int(idx), p2, bx)
            bb = _backbone(m)
            sz = s if s == "auto" else int(s)
            _, tracker = build(m, sz, TrackerConfig(), vid, sel, backbone=bb)
            add_selection(bb, tracker, vid, sel, sz)
            out_dir = Path(tempfile.mkdtemp(prefix="oneclicktrack_"))
            out = out_dir / f"{Path(path).stem}_oneclick"
            end = min(vid.n - 1, int(idx) + int(mx) - 1)

            def on_progress(f, i, fps):
                progress(f, desc=f"frame {i} | {fps:.1f} fps")

            if pr == "zoom":
                res = run_zoom(vid, bb, [tuple(o.box_px) for o in tracker.objects], int(idx), end, out, pan, progress=on_progress)
            else:
                res = run(vid, bb, tracker, int(idx), end, out, pan, progress=on_progress)
            first = vid.read_at(int(idx))
            vid.release()
            traj = plot_trajectories(res["rows"], first, out.with_name(out.name + "_trajectories.png"))
            res.pop("rows")
            res.pop("config", None)
            return res["output_video"], str(traj), [res["output_video"], res["output_csv"],
                                                     str(out.with_suffix(".json"))], res

        common = [video_in, frame_slider, points, model, size]
        video_in.change(on_upload, video_in, [frame_slider, frame_img, sim_img, points])
        frame_slider.release(on_frame, common, [frame_img, sim_img, points])
        frame_img.select(on_click, common + [mode], [frame_img, sim_img, points])
        undo.click(on_undo, common, [frame_img, sim_img, points])
        clear.click(on_frame, common, [frame_img, sim_img, points])
        track_btn.click(on_track, common + [preset, panel, max_frames], [video_out, traj_img, files, summary])
    return demo


def main():
    import argparse

    p = argparse.ArgumentParser(description="OneClickTrack web app")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true", help="public Gradio link (e.g. on Colab/Kaggle)")
    a = p.parse_args()
    build_ui().queue().launch(server_name=a.host, server_port=a.port, share=a.share)


if __name__ == "__main__":
    main()
