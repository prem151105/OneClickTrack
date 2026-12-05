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
from .config import PRESETS, TrackerConfig
from .pipeline import Selection, Video, add_selection, build, plot_trajectories, run
from .viz import color_for, render_similarity

_BACKBONES: dict = {}
_FEATS: dict = {}


def _backbone(name: str) -> Backbone:
    if name not in _BACKBONES:
        _BACKBONES[name] = Backbone(name, 768)
    return _BACKBONES[name]


def _rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _draw_points(frame_bgr, points):
    img = frame_bgr.copy()
    for i, (x, y) in enumerate(points, 1):
        c = color_for(i)
        cv2.circle(img, (int(x), int(y)), 9, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(img, (int(x), int(y)), 7, c, -1, cv2.LINE_AA)
        cv2.putText(img, f"#{i}", (int(x) + 10, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, f"#{i}", (int(x) + 10, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, c, 2, cv2.LINE_AA)
    return img


def preview(video_path, frame_idx, points, model, size):
    """Frame with the clicks, and DINO's view of each clicked object (segmented region + similarity)."""
    if not video_path:
        return None, None
    v = Video(video_path)
    frame = v.read_at(int(frame_idx))
    v.release()
    if frame is None:
        return None, None
    left = _draw_points(frame, points)
    if not points:
        return _rgb(left), None
    vid = Video(video_path)
    bb = _backbone(model)
    sel = Selection(int(frame_idx), tuple(points), ())
    _, tracker = build(model, size if size == "auto" else int(size), TrackerConfig(), vid, None, backbone=bb)
    feats = add_selection(bb, tracker, vid, sel, size if size == "auto" else int(size))
    vid.release()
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
                    "**3** click the objects **4** press *Track*.")
        points = gr.State([])
        with gr.Row():
            with gr.Column(scale=1):
                video_in = gr.Video(label="Video", sources=["upload"])
                frame_slider = gr.Slider(0, 1, value=0, step=1, label="Start frame")
                with gr.Accordion("Settings", open=False):
                    model = gr.Dropdown(list(MODELS), value=DEFAULT_MODEL, label="Backbone")
                    size = gr.Dropdown(["auto", "512", "640", "768", "1024"], value="auto",
                                       label="Input size (long side, px)")
                    preset = gr.Dropdown(list(PRESETS), value="full", label="Tracker variant")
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

        def on_click(path, idx, pts, m, s, evt: gr.SelectData):
            pts = list(pts) + [tuple(float(v) for v in evt.index)]
            img, sim = preview(path, idx, pts, m, s)
            return img, sim, pts

        def on_undo(path, idx, pts, m, s):
            pts = list(pts)[:-1]
            img, sim = preview(path, idx, pts, m, s)
            return img, sim, pts

        def on_track(path, idx, pts, m, s, pr, pan, mx, progress=gr.Progress()):
            if not path or not pts:
                raise gr.Error("Upload a video and click at least one object first.")
            vid = Video(path)
            sel = Selection(int(idx), tuple(pts), ())
            bb = _backbone(m)
            sz = s if s == "auto" else int(s)
            _, tracker = build(m, sz, TrackerConfig.preset(pr), vid, None, backbone=bb)
            add_selection(bb, tracker, vid, sel, sz)
            out_dir = Path(tempfile.mkdtemp(prefix="oneclicktrack_"))
            out = out_dir / f"{Path(path).stem}_oneclick"
            end = min(vid.n - 1, int(idx) + int(mx) - 1)
            res = run(vid, bb, tracker, int(idx), end, out, pan,
                      progress=lambda f, i, fps: progress(f, desc=f"frame {i} | {fps:.1f} fps"))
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
        frame_img.select(on_click, common, [frame_img, sim_img, points])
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
