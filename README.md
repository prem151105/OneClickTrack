<h1 align="center">OneClickTrack</h1>

<p align="center">
  <b>Click once on any object in a video and follow it through every frame.</b><br>
  No training. No detector. No class list. Just a frozen self-supervised Vision Transformer (DINOv3).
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
  <a href="#results-otb-100">Results</a> ·
  <a href="#reproduce-the-benchmark">Reproduce</a>
</p>

<!-- DEMO -->

---

## Highlights

- **Track anything you can click**: cars, people, a phone, a mug. There is no fixed list of classes, because objects are
  recognised by their DINO patch features, not by a trained detector.
- **Training-free**: the backbone is frozen, and everything else is similarity math, k-means and a Kalman filter.
- **Three improvements over plain region matching**, each measured in an ablation on OTB-100:
  1. **Distractor-aware memory**: look-alike objects (another car, another player) are remembered and penalised, so
     the tracker does not switch identity while the target is hidden.
  2. **Kalman motion model with occlusion-aware re-detection**: a constant-velocity filter predicts where a hidden
     object should reappear, and its uncertainty widens the search the longer the object stays hidden.
  3. **Adaptive input resolution + border-aware scoring**: small objects automatically get a higher input resolution,
     and objects partly outside the frame are scored only on their visible part.
- **Explainable**: a split-screen output shows *why* the model believes it is the same object (a similarity heatmap).
- **Three ways to use it**: an interactive desktop window, a browser web app (Gradio), and a headless CLI that writes
  MP4 + CSV + JSON.
- **Evaluated on a standard benchmark** (OTB-100) against classical trackers, with a full ablation study.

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
(about 85 MB). It runs in real time on a laptop GPU and at about 3 fps on a CPU at 512 px input. If the DINOv3 download is
not possible, use the ungated DINOv2 model: `--model dinov2-s`.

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
python track.py video.mp4 --points "406,366;652,350" --no-display            # clicks (x,y)
python track.py video.mp4 --boxes "810,238,959,389" --start 17 --no-display    # boxes (x0,y0,x1,y1)
```

Outputs in `outputs/`: `<video>_oneclick.mp4` (split screen, H.264), `<video>_oneclick.csv` (one row per frame and
object: lost flag, match score, centre, box, number of object patches), `<video>_oneclick.json` (summary + settings)
and `<video>_oneclick_trajectories.png`.

| option | effect |
|---|---|
| `--model dinov3-s \| dinov3-s+ \| dinov3-b \| dinov2-s \| dinov2-b` | backbone |
| `--size auto \| 512 \| 768 \| ...` | input long side; `auto` (default) raises it when the selected objects are small |
| `--preset full \| base \| no-kalman \| ...` | tracker variant (see the ablation) |
| `--panel patch \| match \| none` | right half of the output video |
| `--lost-thresh 0.78` / `--redetect-thresh 0.85` | when an object counts as lost / re-found |

## Web app

```bash
python app.py        # open http://127.0.0.1:7860   (add --share for a public link, e.g. on Colab/Kaggle)
```

The steps: upload a video, choose the start frame, then **click the objects**. For small objects, such as distant
people, switch to **Box** mode and click two opposite corners; a box also raises the input resolution automatically. Each click immediately shows the segmented
region and what the model "sees". Press **Track** to get the result video, the trajectories and the CSV/JSON downloads.

## How it works

```
click ─► object region ─► template (+ parts) ─┐
                                              ├─► region match at 3 scales ─► distractor penalty ─► motion prior ─► decide
frame ─► frozen DINOv3 ─► 16×16 patch vectors ┘                                                                     │
                     ┌──────────────────────────────────────────────────────────────────────────────────────────────┘
                     ├─ tracked ─► box + centre ─► Kalman update ─► keyframe memory (anchored) ─► distractor memory
                     └─ lost ────► Kalman coasting ─► wide re-detection (7 scales) until a confident, unambiguous match
```

1. **Patch features.** Each frame is resized (adaptive long side), passed through the frozen DINOv3 ViT, and turned into a
   grid of unit-length 384-d vectors, one per 16×16 patch. The cosine similarity of two patches is their dot product.
2. **Click → region.** Starting from the clicked patch, the tracker keeps the patches that are clearly similar to it. It
   then refines the region over 4 rounds: a patch belongs to the object if it is more similar to the object's k-means parts
   than to a *background ring* around it. A morphological opening cuts thin bridges to look-alike neighbours.
3. **Template.** The patch vectors inside the object box form a spatial template. Object cells weigh 1, background cells
   weigh 0.25.
4. **Region match.** The template is correlated with the whole grid (one `conv2d`) at 3 scales. The score at a position
   is the weighted mean cosine between the template and the patches under it, so 1.0 means "this region is the object".
   *Border-aware*: the score is normalised by the part of the template that lies inside the frame.
5. **Distractor penalty** *(new)*. Look-alikes are remembered in two ways: at the click (other strong peaks in the first
   frame), and while tracking (strong second peaks while the target match is high). A position that looks more like a
   remembered distractor than like the target gets a penalty, in the spirit of DaSiamRPN.
6. **Motion prior** *(new)*. A constant-velocity Kalman filter predicts the next position, and a weak Gaussian around the
   prediction breaks ties. While the object is hidden, the filter keeps predicting and its growing uncertainty widens the
   prior.
7. **Decide (hysteresis).** The object stays *tracked* while the confidence is ≥ 0.78. Once *lost*, it is searched for in
   the whole frame at 7 scales and re-acquired only at ≥ 0.85 with a clear gap to the second-best position.
8. **Anchored memory.** A new keyframe template is stored only on a strong, unambiguous match that the **original**
   template still agrees with (≥ 0.7). This lets the tracker follow pose, scale and lighting changes without drifting onto
   the background.
9. **Box and centre.** A box-initialised object uses the matched template box, refined to sub-patch precision. A clicked
   object uses the extent of its object patches and their similarity-weighted centroid.

Typical object-level similarities with DINO ViT-S/16: the same object 0.90–1.00, another object of the same class
0.75–0.86, background about 0.47. The thresholds above sit in the gaps between these ranges.

## Results (OTB-100)

<!-- RESULTS -->

## Reproduce the benchmark

```bash
pip install opencv-contrib-python matplotlib       # CSRT/KCF baselines + plots
# OTB-100 in the standard layout: OTB100/<Sequence>/img/0001.jpg + groundtruth_rect.txt
python -m oneclicktrack.eval.run_benchmark --root OTB100 --out results/otb \
    --methods full base no-kalman no-distractor no-border no-memory no-prior cluster-box csrt kcf
python -m oneclicktrack.eval.run_benchmark --root OTB100 --out results/otb_fixed --methods full --fixed-size
mv results/otb_fixed/full results/otb_fixed/fixed-size
python -m oneclicktrack.eval.report --root OTB100 --results results/otb results/otb_fixed --out results/report
python -m oneclicktrack.eval.render_demo --root OTB100 --seqs Girl2 Liquor --out assets
```

The DINO features of each sequence are computed once and shared by all tracker variants, so the whole ablation costs
little more than one run. [`kaggle/run_otb.py`](kaggle/run_otb.py) runs all of the above on a free Kaggle GPU (attach
the `otb2015` dataset, enable GPU and internet).

## Project structure

```
oneclicktrack/
  backbone.py     frozen DINOv3/DINOv2 -> patch-feature grid, adaptive input resolution
  segment.py      click -> object region (object vs. background ring), k-means, grid helpers
  tracker.py      region matching, distractor memory, Kalman prior, lost/found, anchored keyframes
  motion.py       constant-velocity Kalman filter (and the EMA baseline)
  config.py       all settings + presets used in the ablation
  viz.py          split-screen rendering (tracking | similarity heatmap)
  pipeline.py     video in -> MP4/CSV/JSON out (shared by the CLI and the web app)
  cli.py          interactive window + headless CLI
  app.py          Gradio web app
  eval/           OTB loader, metrics (AUC, precision), OpenCV baselines, benchmark runner, report, demos
tests/            unit tests on synthetic features (no model download, run in CI)
kaggle/           one-click GPU benchmark job
```

```bash
pytest -q      # 14 tests, a few seconds on CPU
```

## Limitations and future work

- A 16-pixel patch limits precision on very small objects. Adaptive resolution helps, but it costs speed.
- Very large appearance changes (e.g. a side view turning into a rear view) can exceed what the anchored memory may
  adapt to, so the object is then reported as lost instead of drifting.
- Future work: pixel-accurate masks (e.g. prompting SAM 2 with the tracked box), long-term benchmarks (LaSOT), and
  TensorRT/ONNX export for faster inference.

## References

- O. Siméoni et al., *DINOv3*, 2025 · M. Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision*, 2023
- T. Darcet et al., *Vision Transformers Need Registers*, ICLR 2024
- Z. Zhu et al., *Distractor-aware Siamese Networks for Visual Object Tracking* (DaSiamRPN), ECCV 2018
- A. Bewley et al., *Simple Online and Realtime Tracking* (SORT, Kalman motion model), ICIP 2016
- Y. Wu, J. Lim, M.-H. Yang, *Object Tracking Benchmark* (OTB-100), TPAMI 2015
- L. Bertinetto et al., *Fully-Convolutional Siamese Networks for Object Tracking* (SiamFC), ECCVW 2016

## Acknowledgements

Built on [DINOv3](https://github.com/facebookresearch/dinov3) (weights released by Meta under the DINOv3 License),
[timm](https://github.com/huggingface/pytorch-image-models), [OpenCV](https://opencv.org) and
[Gradio](https://gradio.app). The object-level descriptors and the background-ring idea follow
[REMIND](https://github.com/cvar-vision-dl/remind-reid-tracker).

## License

MIT, see [LICENSE](LICENSE).
