"""Kaggle GPU job: full OTB-100 benchmark + ablation + plots + demo videos for OneClickTrack.

Attach the datasets `otb2015` (OTB100 sequences) and the OneClickTrack code, enable GPU and internet.
Everything ends up in /kaggle/working/results.
"""
import glob
import json
import os
import shutil
import subprocess
import sys


def sh(cmd, check=True):
    print("$", cmd, flush=True)
    return subprocess.run(cmd, shell=True, check=check)


sh("pip uninstall -y -q opencv-python opencv-python-headless opencv-contrib-python", check=False)
sh("pip install -q 'timm>=1.0.20' opencv-contrib-python-headless imageio-ffmpeg")

# code: from the attached dataset (or a clone of the GitHub repo)
work = "/kaggle/working"
os.chdir(work)
src = [p for p in glob.glob("/kaggle/input/**/tracker.py", recursive=True)
       if os.path.exists(os.path.join(os.path.dirname(p), "backbone.py"))]
zips = glob.glob("/kaggle/input/**/oneclicktrack.zip", recursive=True)
if src:
    shutil.copytree(os.path.dirname(src[0]), f"{work}/oneclicktrack", dirs_exist_ok=True)
elif zips:
    shutil.unpack_archive(zips[0], f"{work}/oneclicktrack")
else:
    sh("git clone -q https://github.com/prem151105/OneClickTrack.git repo && cp -r repo/oneclicktrack .")
sys.path.insert(0, work)

root = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/Basketball/groundtruth_rect.txt", recursive=True)[0]))
print("OTB root:", root, flush=True)
sh("nvidia-smi --query-gpu=name,memory.total --format=csv", check=False)

# optional: results of an interrupted run attached as input (.../<method>/<seq>.txt + .json) are reused
prior = glob.glob("/kaggle/input/**/full/Basketball.txt", recursive=True)
if prior:
    shutil.copytree(os.path.dirname(os.path.dirname(prior[0])), "results/otb", dirs_exist_ok=True)
print("reused results:", len(glob.glob("results/otb/*/*.txt")), flush=True)

PY = sys.executable
OURS = "full base no-kalman no-distractor no-border no-memory no-prior cluster-box"

# 0) quick end-to-end pass on 2 sequences: fail fast if anything is broken
if not prior:
    sh(f"{PY} -m oneclicktrack.eval.run_benchmark --root {root} --out results/quick --methods full base csrt "
       f"--seqs Girl2 Jogging-1")
    sh(f"{PY} -m oneclicktrack.eval.report --root {root} --results results/quick --out results/quick_report")

# 1) all variants (features shared) + OpenCV baselines on all 100 sequences
sh(f"{PY} -m oneclicktrack.eval.run_benchmark --root {root} --out results/otb --methods {OURS} csrt kcf --skip-existing")
# 2) adaptive-resolution ablation: the full tracker at a fixed input size
sh(f"{PY} -m oneclicktrack.eval.run_benchmark --root {root} --out results/otb_fixed --methods full --fixed-size")
if os.path.isdir("results/otb_fixed/full"):
    shutil.rmtree("results/otb_fixed/fixed-size", ignore_errors=True)
    os.rename("results/otb_fixed/full", "results/otb_fixed/fixed-size")
# 3) report: table + success/precision plots
sh(f"{PY} -m oneclicktrack.eval.report --root {root} --results results/otb results/otb_fixed --out results/report")

# 4) demos: the sequences where the additions help most, base vs. full side by side
try:
    summ = json.load(open("results/report/summary.json"))
    per = summ["per_sequence"]
    gain = sorted(per["full"], key=lambda s: per["full"][s]["AUC"] - per["base"][s]["AUC"], reverse=True)
    pick = [s for s in gain if per["full"][s]["AUC"] > 0.5][:4]
    json.dump({s: {"full": per["full"][s], "base": per["base"][s]} for s in pick}, open("results/demo_picks.json", "w"), indent=1)
    sh(f"{PY} -m oneclicktrack.eval.render_demo --root {root} --seqs {' '.join(pick)} --out results/demos --max-frames 400")
except Exception as e:  # noqa: BLE001
    print("demo rendering failed:", e)

# 5) multi-object click demo (two joggers, clicked at their centres) with the similarity panel
try:
    import cv2
    import numpy as np
    from oneclicktrack.eval.datasets import load_otb

    s1, s2 = load_otb(root, ["Jogging-1", "Jogging-2"], verbose=False)
    first = cv2.imread(s1.frames[0])
    wr = cv2.VideoWriter("jogging.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 25, (first.shape[1], first.shape[0]))
    for f in s1.frames:
        wr.write(cv2.imread(f))
    wr.release()
    pts = ";".join(f"{b[0] + b[2] / 2:.0f},{b[1] + b[3] / 2:.0f}" for b in (s1.gt[0], s2.gt[0]))
    sh(f"{PY} -m oneclicktrack jogging.mp4 --points '{pts}' --no-display --out results/demos/click_jogging")
except Exception as e:  # noqa: BLE001
    print("click demo failed:", e)

sh("du -sh results; ls -R results | head -60", check=False)
