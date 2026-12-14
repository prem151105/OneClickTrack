"""Run many ZoomTracker configurations on a list of sequences, in parallel over the available GPUs.

    python -m oneclicktrack.eval.sweep --root OTB100 --split dev --max-frames 400 --configs configs.json --out results/sweep

configs.json: {"name": {"crop": 384, ...overrides of ZoomConfig}, ...}

Protocol: every design choice and hyper-parameter is selected on DEV (the alphabetically first 54 OTB-100
sequences). The remaining sequences (TEST) are evaluated once, with the final configuration.
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np

DEV = """Basketball Biker Bird1 Bird2 BlurBody BlurCar1 BlurCar2 BlurCar3 BlurCar4 BlurFace BlurOwl Board Bolt Bolt2
Box Boy Car1 Car2 Car24 Car4 CarDark CarScale ClifBar Coke Couple Coupon Crossing Crowds Dancer Dancer2 David David2
David3 Deer Diving Dog Dog1 Doll DragonBaby Dudek FaceOcc1 FaceOcc2 Fish FleetFace Football Football1 Freeman1 Freeman3
Freeman4 Girl Girl2 Gym Human2 Human3""".split()


def _worker(rank, queue, args, configs):
    import cv2
    import torch

    from ..backbone import Backbone
    from ..zoom import ZoomConfig, ZoomTracker

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    dev = f"cuda:{rank % torch.cuda.device_count()}" if torch.cuda.is_available() else "cpu"
    bbs, sam = {}, None
    while True:
        item = queue.get()
        if item is None:
            return
        name, files, gt = item
        # long HD sequences do not fit in memory once per worker: decode on demand for them
        frames = [cv2.imread(f) for f in files] if len(files) < 500 else None
        line = [f"{name} ({len(files)})"]
        for cname, over in configs.items():
            f = Path(args.out) / cname / f"{name}.txt"
            if f.exists():
                continue
            over = dict(over)
            model = over.pop("model", "dinov3-s")
            try:
                if model not in bbs:
                    bbs[model] = Backbone(model, 384, dev)
                over = {k: tuple(v) if isinstance(v, list) else v for k, v in over.items()}
                if over.get("refine") and sam is None:
                    from ..refine import SamRefiner
                    sam = SamRefiner(dev)
                trk, out, dt = ZoomTracker(bbs[model], ZoomConfig(**over), sam), [gt[0]], 0.0
                for i, path in enumerate(files):
                    fr = frames[i] if frames else cv2.imread(path)
                    t = time.time()
                    if i == 0:
                        trk.init(fr, gt[0])
                    else:
                        out.append(trk.update(fr)[0])
                    dt += time.time() - t
                f.parent.mkdir(parents=True, exist_ok=True)
                np.savetxt(f, np.array(out, float), fmt="%.2f", delimiter=",")
                f.with_suffix(".json").write_text(json.dumps({"frames": len(files), "seconds": dt}))
                line.append(f"{len(files) / dt:.0f}")
            except Exception:  # noqa: BLE001 - one failing configuration must not stop the sweep
                print(f"FAILED {cname} {name}\n{traceback.format_exc()}", flush=True)
        print(" ".join(line), flush=True)


def score(out, seqs, configs, tag="all"):
    from .metrics import sequence_scores, summarize

    rows = {}
    for c in configs:
        per = {}
        for s in seqs:
            f = Path(out) / c / f"{s.name}.txt"
            if f.exists():
                p = np.loadtxt(f, delimiter=",").reshape(-1, 4)
                per[s.name] = sequence_scores(p, s.gt[:len(p)])
        if len(per) == len(seqs):
            r = summarize(list(per.values()))
            rows[c] = {"AUC": r["AUC"], "P20": r["Precision@20px"], "NP": r["NormPrecision@0.2"],
                       "per_seq": {k: round(float(v["success"].mean()), 3) for k, v in per.items()}}
    for c in sorted(rows, key=lambda c: -rows[c]["AUC"]):
        print(f"SCORE {c:24s} AUC {100 * rows[c]['AUC']:.1f}  P20 {100 * rows[c]['P20']:.1f}  NP {100 * rows[c]['NP']:.1f}", flush=True)
    (Path(out) / f"scores_{tag}.json").write_text(json.dumps(rows))
    return rows


def main(argv=None):
    import torch.multiprocessing as mp

    from .datasets import load_otb, load_uav123

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--configs", required=True)
    p.add_argument("--out", default="results/sweep")
    p.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    p.add_argument("--dataset", choices=["otb", "uav123"], default="otb")
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args(argv)
    configs = json.loads(Path(args.configs).read_text())
    seqs = load_otb(args.root, verbose=False) if args.dataset == "otb" else load_uav123(args.root)
    if args.dataset == "otb" and args.split != "all":
        seqs = [s for s in seqs if (s.name in DEV) == (args.split == "dev")]
    for s in seqs:
        if args.max_frames:
            s.frames, s.gt = s.frames[:args.max_frames], s.gt[:args.max_frames]
    print(f"{args.split}: {len(seqs)} sequences, {sum(map(len, seqs))} frames, {len(configs)} configs", flush=True)
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    for s in sorted(seqs, key=len, reverse=True):
        q.put((s.name, s.frames, s.gt))
    ps = [ctx.Process(target=_worker, args=(r, q, args, configs)) for r in range(args.workers)]
    for _ in ps:
        q.put(None)
    for x in ps:
        x.start()
    for x in ps:
        x.join()
    if args.dataset != "otb":
        score(args.out, seqs, configs, args.dataset)
        return
    for tag in ("dev", "test"):
        part = [s for s in seqs if (s.name in DEV) == (tag == "dev")]
        if part:
            print(f"SPLIT {tag} {len(part)}", flush=True)
            score(args.out, part, configs, tag)


if __name__ == "__main__":
    main()
