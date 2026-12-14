"""Kaggle GPU job: the final OTB evaluation (tuning split, held-out split, ablations) and the OpenCV baselines.

Attach the dataset `otb2015`, enable GPU and internet. Results: /kaggle/working/results.
"""
import glob
import os
import subprocess
import sys


def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


os.chdir("/kaggle/working")
sh("git clone -q https://github.com/prem151105/OneClickTrack.git /tmp/oct")
sh("pip uninstall -y -q opencv-python opencv-python-headless opencv-contrib-python; "
   "pip install -q 'timm>=1.0.20' opencv-contrib-python-headless")
os.environ["PYTHONPATH"] = "/tmp/oct"
root = next(p for p in glob.glob("/kaggle/input/**/OTB100", recursive=True) if os.path.isdir(p))
sh(f"{sys.executable} -m oneclicktrack.eval.sweep --root {root} --split all "
   f"--configs /tmp/oct/kaggle/final_configs.json --out results/final")
sh(f"{sys.executable} -m oneclicktrack.eval.run_benchmark --root {root} --out results/baselines --methods csrt kcf mil")
