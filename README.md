<h1 align="center">OneClickTrack</h1>

<p align="center">
  <b>Click once on any object in a video and follow it through every frame.</b><br>
  No offline training. No detector. No class list. Just a frozen self-supervised Vision Transformer (DINOv3).
</p>

<p align="center">
  <a href="https://github.com/prem151105/OneClickTrack/actions"><img src="https://github.com/prem151105/OneClickTrack/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="python">
  <img src="https://img.shields.io/badge/PyTorch-2.x-ee4c2c" alt="pytorch">
  <img src="https://img.shields.io/badge/backbone-DINOv3-6f42c1" alt="dinov3">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="license">
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#web-app">Web app</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#results">Results</a> ·
  <a href="#reproduce-the-benchmark">Reproduce</a>
</p>

<p align="center"><img src="assets/demo.gif" width="100%" alt="Three pedestrians tracked from three boxes"></p>
<p align="center"><sub>Left: boxes and trajectories. Right: the response of each object's classifier inside its searched square.
Clip: <code>vtest.avi</code> from the OpenCV samples.</sub></p>

---

## Highlights

- **Track anything you can select** with a click or a box. There is no list of classes.
- **No offline training.** The DINOv3 ViT-S backbone is frozen. For each object the tracker solves small ridge
  regressions in closed form while the video plays.
- **Clearly better than classical trackers on two benchmarks**: +11.2 AUC over OpenCV CSRT on held-out OTB-100 sequences
  and +7.5 AUC on UAV123. It is less accurate than SAM 2.1, which is trained on large-scale video segmentation data.
- **Honest protocol**: settings were chosen on 54 OTB sequences, frozen, then evaluated on the other 47 and on UAV123.
- **Three ways to use it**: desktop window, web app (Gradio), and a command line that writes MP4 + CSV + JSON.

## Results

One-pass evaluation from the first-frame box, full-length sequences. AUC = area under the success curve,
P@20 = centre within 20 pixels.

**OTB-100, 47 held-out sequences** (not used for any design choice)

| Tracker | AUC | P@20 | FPS |
|---|---|---|---|
| SAM 2.1 (hiera-base-plus) | **71.8** | **93.8** | 3 |
| **OneClickTrack** | **59.1** | **87.5** | 34 |
| OpenCV CSRT | 47.9 | 70.3 | 20 (CPU) |
| OpenCV MIL | 32.7 | 46.0 | 15 (CPU) |
| OpenCV KCF | 24.2 | 29.5 | 103 (CPU) |

**UAV123, all 123 sequences** (same frozen settings, never used for tuning)

| Tracker | AUC | P@20 |
|---|---|---|
| SAM 2.1 (hiera-base-plus) | **64.9** | **82.5** |
| **OneClickTrack** | **48.8** | **74.4** |
| OpenCV CSRT | 41.3 | 62.4 |
| OpenCV MIL | 31.7 | 49.8 |
| OpenCV KCF | 21.3 | 29.9 |

Speeds are indicative, not a controlled comparison. GPU runs used Kaggle T4s: OneClickTrack ran two processes per GPU and
its time excludes image decoding; SAM 2.1 ran one process per GPU without compilation and its time includes decoding.
On a laptop CPU, OneClickTrack runs at roughly 1.5-3 fps for one object.

**Ablation** (AUC; the held-out column was not used to choose anything)

| Variant | OTB tuning (54) | OTB held-out (47) |
|---|---|---|
| **Final** | **63.6** | **59.1** |
| 1x1 classifier filter instead of 5x5 | 59.2 | 55.3 |
| last ViT layer only instead of layers 4, 8, 12 | 58.5 | 55.9 |
| no first-frame augmentation | 62.5 | 57.0 |
| fixed box size | 63.2 | 57.5 |
| no first-frame anchor | 63.0 | 57.8 |
| no online update | 60.6 | 58.8 |
| no cosine window | 62.0 | 59.0 |
| no whole-frame search | 63.6 | 59.0 |
| DINOv3 ViT-B backbone | 64.3 | 58.5 |

What did not help:

- Whole-frame search and a larger backbone make no clear difference. On UAV123 the multi-layer features add only 0.4 AUC.
- The first version of this project (`--engine region`: region matching with a distractor memory and a Kalman prior) reached
  34.6 AUC on the 54 tuning sequences, below its own plain baseline (38.2) and CSRT (57.3). Its box shrank over time and
  it jumped to look-alikes. It is kept only for comparison.
- Closed-form box regression and correcting the box with a SAM mask inside the loop both lowered the score.
- Averaging the boxes of SAM 2.1 and OneClickTrack looked better on the tuning sequences (70.9 vs 69.4) but not on the
  held-out ones (71.1 vs 71.8).

All numbers are in [`results/scores.json`](results/scores.json).

## Quick start

```bash
git clone https://github.com/prem151105/OneClickTrack.git
cd OneClickTrack
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate

# 1) PyTorch for your machine: CUDA (GPU) ...
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
#    ... or CPU only
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 2) the rest
pip install -r requirements.txt

# 3) track
python track.py path/to/video.mp4
```

The default backbone, **DINOv3 ViT-S/16** (21 M parameters), downloads automatically through `timm` on the first run
(about 85 MB). `--model dinov2-s` uses DINOv2 instead.

### Interactive window (desktop)

| input | action |
|---|---|
| trackbar | choose the start frame |
| left click | add an object; its extent is segmented automatically |
| left drag | add an object from a box (most precise) |
| right click / `z` | undo the last object · `c` clears all |
| `v` / `r` / `g` | similarity view per object · patch similarity vs. match confidence · patch grid |
| `Enter` / `Space` | start tracking · then `p` pause, `q` stop (the output so far is saved) |

### Headless (scripts, servers)

```bash
python track.py video.mp4 --boxes "810,238,959,389" --start 17 --no-display    # boxes (x0,y0,x1,y1), most precise
python track.py video.mp4 --points "406,366;652,350" --no-display            # clicks (x,y)
```

A click is turned into a box by segmenting the object around it. For small objects (about one patch wide, e.g. distant
people) that is unreliable and the program warns you: use a box.

Outputs in `outputs/`: the split-screen video (H.264), a CSV with one row per frame and object (lost flag, confidence,
centre, box), a JSON summary and a picture of the trajectories.

| option | effect |
|---|---|
| `--model dinov3-s \| dinov3-s+ \| dinov3-b \| dinov2-s \| dinov2-b` | backbone |
| `--panel patch \| none` | with or without the right half of the output video |
| `--engine zoom \| region` | current tracker, or the first version for comparison |
| `--end 200`, `--traj-len 50`, `--cpu` | last frame, trajectory length, force CPU |

## Web app

```bash
python app.py        # open http://127.0.0.1:7860   (--share for a public link)
```

Upload a video, choose the start frame, select the objects (*Click*, or *Box* with two opposite corners), press **Track**.
The result video, trajectories, CSV and JSON appear below.

## How it works

```
first frame   box -> zoomed crops -> frozen DINOv3 (3 layers) -> PCA to 64-d -> ridge regression -> 5x5 classifier
every frame   crop around the last position -> features -> classifier response -> new centre
                  -> align features with the first-frame template -> new width / height
                  -> confident? add the frame to the regression : keep the model
```

1. **Zoom.** The search region is a square of 4x the object size, always resized to 384 px. A small object therefore gets
   as many patches as a large one, and the cost per frame is constant.
2. **Features.** Patch vectors from ViT blocks 4, 8 and 12 are concatenated and reduced to 64 dimensions with a PCA fitted on
   the first frame.
3. **Online classifier.** A 5x5 filter is fitted by ridge regression to a Gaussian centred on the object. Everything else
   in the crop is a negative, so look-alikes near the object are suppressed. The normal equations are accumulated over
   time; the first frame (with shifted and scaled copies) keeps a fixed 40% weight as an anchor against drift.
4. **Box size.** Width and height are found by comparing features, sampled on a 10x10 grid inside candidate boxes, with the
   first-frame template. Changes are damped so the box cannot collapse.
5. **Confidence.** The response relative to the first frame decides whether the model is updated, kept, or the object is
   declared lost. The search area then grows, and the whole frame is scanned every 10 lost frames.

## Reproduce

```bash
pip install opencv-contrib-python
# OTB100/<Sequence>/img/0001.jpg + groundtruth_rect.txt
python -m oneclicktrack.eval.sweep --root OTB100 --split all --configs kaggle/final_configs.json --out results/final
python -m oneclicktrack.eval.run_benchmark --root OTB100 --out results/baselines --methods csrt kcf mil
# UAV123 (folder with anno/, data_seq/ and configSeqs.m)
python -m oneclicktrack.eval.sweep --dataset uav123 --root UAV123 --configs kaggle/final_configs.json --out results/uav
```

[`kaggle/run_otb.py`](kaggle/run_otb.py) runs the OTB part on a free Kaggle GPU and
[`kaggle/run_sam2.py`](kaggle/run_sam2.py) is the SAM 2.1 comparison. The tuning split is listed in
[`oneclicktrack/eval/sweep.py`](oneclicktrack/eval/sweep.py).

## Project structure

```
oneclicktrack/
  zoom.py         the tracker: zoomed crop, online ridge classifier, box alignment
  backbone.py     frozen DINOv3 / DINOv2 features
  segment.py      click -> object region
  pipeline.py     video in -> MP4 / CSV / JSON out (shared by CLI and web app)
  cli.py, app.py  desktop window + command line, Gradio web app
  viz.py          rendering
  tracker.py, motion.py, config.py   first version (region engine) and selection preview
  refine.py       experimental SAM box refinement (did not help)
  eval/           OTB and UAV123 loaders, metrics, OpenCV baselines, parallel evaluation
tests/            unit tests without model download (run in CI)
kaggle/           GPU jobs and the final configurations
results/          scores of all reported runs
```

```bash
pytest -q
```

## Limitations

- **Several similar objects can be mixed up.** Each object is tracked independently. When look-alikes cross, two boxes can
  end on the same object (this happens in the clip above shortly after the part shown, when the three people meet).
- The box is axis-aligned and changes slowly, so strong deformation and fast aspect changes are followed poorly.
- Accuracy is well below SAM 2.1 when its speed and size are acceptable.
- A click on a very small object may select the background; use a box.

## References

- O. Siméoni et al., *DINOv3*, 2025 · M. Oquab et al., *DINOv2*, 2023
- N. Ravi et al., *SAM 2: Segment Anything in Images and Videos*, 2024
- J. Henriques et al., *High-Speed Tracking with Kernelized Correlation Filters* (KCF), TPAMI 2015
- A. Lukežič et al., *Discriminative Correlation Filter with Channel and Spatial Reliability* (CSRT), CVPR 2017
- L. Bertinetto et al., *Fully-Convolutional Siamese Networks for Object Tracking* (SiamFC), ECCVW 2016
- Y. Wu, J. Lim, M.-H. Yang, *Object Tracking Benchmark* (OTB-100), TPAMI 2015
- M. Mueller, N. Smith, B. Ghanem, *A Benchmark and Simulator for UAV Tracking* (UAV123), ECCV 2016

## Acknowledgements

Built on [DINOv3](https://github.com/facebookresearch/dinov3) (weights released by Meta under the DINOv3 License),
[timm](https://github.com/huggingface/pytorch-image-models), [OpenCV](https://opencv.org) and
[Gradio](https://gradio.app). The object-level descriptors and the background-ring idea follow
[REMIND](https://github.com/cvar-vision-dl/remind-reid-tracker).

## License

MIT, see [LICENSE](LICENSE).
