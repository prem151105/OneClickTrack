"""SAM 2.1 (base-plus) as a box-prompted tracker on OTB-100, one process per GPU (Kaggle paths).

Run from the repository root: PYTHONPATH=. python kaggle/run_sam2.py
Needs: pip install git+https://github.com/facebookresearch/sam2.git
"""
import os, sys, time, json, subprocess
from pathlib import Path
import numpy as np
OUT = "/kaggle/working/results/sam2.1-b+"
ROOT = next(p for p in ("/kaggle/input/datasets/zly1402875051/otb2015/OTB100", "/kaggle/input/otb2015/OTB100") if os.path.isdir(p))

def worker(rank, q):
    import cv2, torch
    import sam2.sam2_video_predictor as vp
    torch.cuda.set_device(rank)
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]; std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    class Lazy:  # decode frames on demand: long sequences do not fit in memory
        def __init__(self, files, size): self.f, self.s = files, size
        def __len__(self): return len(self.f)
        def __getitem__(self, i):
            im = cv2.cvtColor(cv2.resize(cv2.imread(self.f[i]), (self.s, self.s)), cv2.COLOR_BGR2RGB)
            return (torch.from_numpy(im).permute(2, 0, 1).float() / 255 - mean) / std
    cur = {}
    def load(video_path=None, image_size=1024, **k):
        h, w = cv2.imread(cur["files"][0]).shape[:2]
        return Lazy(cur["files"], image_size), h, w
    vp.load_video_frames = load
    pred = vp.SAM2VideoPredictor.from_pretrained("facebook/sam2.1-hiera-base-plus", device=f"cuda:{rank}")
    while True:
        item = q.get()
        if item is None: return
        name, files, gt = item
        cur["files"] = files; t = time.time(); x, y, w, h = gt[0]
        out = np.zeros((len(files), 4)); last = np.array(gt[0], float)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            st = pred.init_state(video_path="lazy")
            pred.add_new_points_or_box(st, frame_idx=0, obj_id=1, box=np.array([x, y, x + w, y + h], np.float32))
            for i, _, m in pred.propagate_in_video(st):
                ys, xs = np.where((m[0, 0] > 0).cpu().numpy())
                if len(xs): last = np.array([xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1], float)
                out[i] = last
        out[0] = gt[0]; dt = time.time() - t
        np.savetxt(f"{OUT}/{name}.txt", out, fmt="%.2f", delimiter=",")
        Path(f"{OUT}/{name}.json").write_text(json.dumps({"frames": len(files), "seconds": dt, "fps": len(files) / dt}))
        print(f"{name} {len(files)} frames {len(files)/dt:.1f} fps", flush=True)
        del st; torch.cuda.empty_cache()

if __name__ == "__main__":
    import torch, torch.multiprocessing as mp
    from oneclicktrack.eval.datasets import load_otb
    from oneclicktrack.eval.sweep import DEV, score
    os.makedirs(OUT, exist_ok=True)
    seqs = load_otb(ROOT, verbose=False); ctx = mp.get_context("spawn"); q = ctx.Queue(); n = torch.cuda.device_count()
    print("GPUs", n, "sequences", len(seqs), flush=True)
    order = sorted(seqs, key=len); order = order[:n] + order[n:][::-1]  # short ones first: fail fast
    for s in order: q.put((s.name, s.frames, s.gt))
    for _ in range(n): q.put(None)
    ps = [ctx.Process(target=worker, args=(r, q)) for r in range(n)]
    [p.start() for p in ps]; [p.join() for p in ps]
    for tag, part in (("DEV", [s for s in seqs if s.name in DEV]), ("TEST", [s for s in seqs if s.name not in DEV])):
        print("SPLIT", tag, len(part), flush=True); score("/kaggle/working/results", part, ["sam2.1-b+"])
    sys.exit(any(p.exitcode for p in ps))
