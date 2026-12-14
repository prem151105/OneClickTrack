"""Benchmark loaders. A sequence = ordered frame paths + ground-truth boxes (x, y, w, h)."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")
# OTB sequences whose annotation covers only the *first* N frames of the image folder
# (all other mismatches cover the *last* N frames, e.g. David 300-770, BlurCar1 247-988, Tiger1 6-354)
_OTB_TAKE_FIRST = {"diving", "football1", "freeman3", "freeman4"}


@dataclass
class Sequence:
    name: str
    frames: list
    gt: np.ndarray

    def __len__(self):
        return len(self.frames)


def read_boxes(path: Path) -> np.ndarray:
    rows = []
    for line in Path(path).read_text().strip().splitlines():
        vals = [v for v in re.split(r"[,\s]+", line.strip()) if v]
        if len(vals) >= 4:
            rows.append([float(v) for v in vals[:4]])
    return np.array(rows, float)


def load_otb(root: str | Path, names: list[str] | None = None, verbose: bool = True) -> list[Sequence]:
    """OTB-2013/2015 layout: <root>/<Seq>/img/0001.jpg and groundtruth_rect[.k].txt (searched recursively)."""
    root = Path(root)
    seqs = []
    # <root>/<Seq>/groundtruth_rect*.txt first: a recursive search walks every image folder and is slow
    gt_paths = sorted(root.glob("*/groundtruth_rect*.txt")) or sorted(root.rglob("groundtruth_rect*.txt"))
    for gt_path in gt_paths:
        seq_dir = gt_path.parent
        img_dir = seq_dir / "img"
        if not img_dir.is_dir():
            continue
        tag = gt_path.name[len("groundtruth_rect"):-len(".txt")].strip(".")
        name = seq_dir.name + (f"-{tag}" if tag else "")
        if names and name not in names and seq_dir.name not in names:
            continue
        frames = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT)
        gt = read_boxes(gt_path)
        if not len(gt) or not frames:  # e.g. Human4/groundtruth_rect.1.txt is an empty placeholder
            if verbose:
                print(f"[otb] {name}: skipped (no annotations or no frames)")
            continue
        if len(frames) != len(gt):
            if seq_dir.name.lower() in _OTB_TAKE_FIRST:
                frames = frames[:len(gt)]
            elif len(frames) > len(gt):
                frames = frames[len(frames) - len(gt):]
            else:
                gt = gt[:len(frames)]
            if verbose:
                print(f"[otb] {name}: aligned frames/annotations to {len(frames)}")
        seqs.append(Sequence(name, [str(p) for p in frames], gt))
    return seqs


def load_uav123(root: str | Path, verbose: bool = True) -> list[Sequence]:
    """UAV123: anno/UAV123/<name>.txt, data_seq/UAV123/<folder>/000001.jpg and configSeqs.m (frame ranges).

    Several sequences are sub-ranges of one image folder (bird1_1, bird1_2 ...); configSeqs.m gives the range.
    """
    def shallow(pattern, depth=5):
        for d in range(depth):
            hit = sorted(Path(root).glob("*/" * d + pattern))
            if hit:
                return hit
        return []

    annos = [p for p in shallow("anno/UAV123/*.txt")]
    img_root = shallow("data_seq/UAV123")[0]
    ranges = {}
    for cfg in shallow("configSeqs.m"):
        pat = r"'name'\s*,\s*'([^']+)'\s*,\s*'path'\s*,\s*'([^']+)'\s*,\s*'startFrame'\s*,\s*(\d+)\s*,\s*'endFrame'\s*,\s*(\d+)"
        for n, path, a, b in re.findall(pat, cfg.read_text(errors="ignore")):
            ranges.setdefault(n, []).append((re.split(r"[\\/]+", path.strip("\\/"))[-1], int(a), int(b)))
    listing, seqs = {}, []
    for p in annos:
        gt = read_boxes(p)
        for folder, a, b in ranges.get(p.stem, []) + [(p.stem, 1, len(gt))]:
            if b - a + 1 != len(gt) or not (img_root / folder).is_dir():
                continue
            if folder not in listing:
                listing[folder] = sorted(f for f in (img_root / folder).iterdir() if f.suffix.lower() in IMG_EXT)
            if len(listing[folder]) >= b:
                seqs.append(Sequence(p.stem, [str(f) for f in listing[folder][a - 1:b]], gt))
                break
        else:
            if verbose:
                print(f"[uav123] {p.stem}: skipped (frames and annotations do not match)")
    return seqs
