"""Training-free click-to-track on frozen DINO patch features.

Per object
  t0           original spatial template: patch vectors of the object box (never changes)
  bank         t0 + keyframe templates, added only on strong matches that still agree with t0
  weights      object cells 1, background cells inside the box `bg_weight`
  parts        mean + k-means part prototypes (for the similarity map and the object extent)
  distractors  templates of look-alike objects seen near the target       [OneClickTrack addition]
  motion       constant-velocity Kalman filter on the centre               [OneClickTrack addition]

Per frame
  1. region match  every template is correlated with the patch grid at a few scales; the score at a
                   position is the weighted mean cosine between template and patches (1 = same object),
                   normalised by the part of the template that lies inside the frame (border-aware)
  2. distractors   positions that look more like a known distractor than like the target are penalised
  3. prior         a Gaussian around the Kalman prediction breaks ties; while lost it is weak and widens
                   with the filter's uncertainty
  4. decide        tracked if the score >= lost_thresh; a lost object is re-acquired only at
                   >= redetect_thresh with a clear margin (hysteresis)
  5. box / centre  object-like patches inside the matched box (or the matched template box)
  6. memory        keyframes on strong, unambiguous, anchored matches; distractors from strong second peaks
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from .config import TrackerConfig
from .motion import EmaMotion, KalmanCV
from .segment import (bbox, click_distinctness, box_mask, component, object_prototypes, ring, ring_prototypes, segment_box,
                      segment_click, kmeans)


@dataclass
class Track:
    oid: int
    init_frame: int
    t0: torch.Tensor                  # (C, h0, w0)
    weights: torch.Tensor             # (h0, w0)
    parts: torch.Tensor               # (P, C)
    init_region: np.ndarray           # (Hp, Wp) bool, for display
    init_pos: np.ndarray              # (row, col) peak index of the initial template
    size_px: np.ndarray               # (w, h) of the initial box in frame pixels
    bank: list = field(default_factory=list)
    distractors: list = field(default_factory=list)
    motion: object = None
    pos: np.ndarray | None = None     # current peak index (row, col), float
    scale: float = 1.0
    lost: int = 0
    box_px: np.ndarray | None = None
    trajectory: list = field(default_factory=list)
    last_keyframe: int = -10 ** 9
    from_box: bool = False
    distinct: float = 1.0             # click distinctness (low = object about one patch wide)

    @property
    def size0(self) -> tuple[int, int]:
        return int(self.t0.shape[1]), int(self.t0.shape[2])


@dataclass
class StepResult:
    sim: np.ndarray                   # (Hp, Wp) patch similarity to the object parts
    response: np.ndarray              # (Hp, Wp) region-match confidence of a template at each position
    cluster: np.ndarray               # (Hp, Wp) bool object patches
    peak: tuple[int, int]
    match: float                      # confidence at the chosen position (~1 = same object)
    raw: float                        # region match before the distractor penalty
    lo: float                         # display range of `sim`
    hi: float
    box: np.ndarray | None            # (x0, y0, x1, y1) frame pixels
    center: tuple[float, float] | None
    lost: bool
    predicted: tuple[float, float] | None = None  # motion prediction in pixels (shown while lost)


def _subpatch(m: np.ndarray, r: int, c: int) -> tuple[float, float]:
    """Sub-patch offset of a peak from a 3-point parabola fit along each axis (clamped to +-0.5)."""
    def fit(a, b, d):
        den = a - 2 * b + d
        return 0.0 if abs(den) < 1e-9 else float(np.clip(0.5 * (a - d) / den, -0.5, 0.5))
    h, w = m.shape
    dr = fit(m[r - 1, c], m[r, c], m[r + 1, c]) if 0 < r < h - 1 else 0.0
    dc = fit(m[r, c - 1], m[r, c], m[r, c + 1]) if 0 < c < w - 1 else 0.0
    return dr, dc


class Tracker:
    def __init__(self, cfg: TrackerConfig | None = None):
        self.cfg = cfg or TrackerConfig()
        self.objects: list[Track] = []
        self._next_id = 1
        self.grid = (1, 1)
        self.frame_hw = (1, 1)
        self.patch_px = (1.0, 1.0)
        self._ones = None
        self.warnings: list[str] = []

    # ================================================================== geometry
    def set_geometry(self, grid_hw, frame_hw):
        self.grid = (int(grid_hw[0]), int(grid_hw[1]))
        self.frame_hw = (int(frame_hw[0]), int(frame_hw[1]))
        self.patch_px = (frame_hw[0] / grid_hw[0], frame_hw[1] / grid_hw[1])
        self._ones = None

    def _to_patch(self, x: float, y: float) -> tuple[int, int]:
        return (int(np.clip(y / self.patch_px[0], 0, self.grid[0] - 1)),
                int(np.clip(x / self.patch_px[1], 0, self.grid[1] - 1)))

    def _box_at(self, o: Track, pos, scale: float) -> tuple[int, int, int, int]:
        """Inclusive patch box of the template whose correlation peak is at `pos` (top-left = pos - size//2)."""
        h0, w0 = o.size0
        h, w = max(1, round(h0 * scale)), max(1, round(w0 * scale))
        r0, c0 = int(round(pos[0])) - h // 2, int(round(pos[1])) - w // 2
        return r0, c0, r0 + h - 1, c0 + w - 1

    def _pbox_to_px(self, r0, c0, r1, c1) -> np.ndarray:
        ph, pw = self.patch_px
        H, W = self.frame_hw
        return np.array([max(0, c0 * pw), max(0, r0 * ph), min(W, (c1 + 1) * pw), min(H, (r1 + 1) * ph)], float)

    def _pos_to_px(self, o: Track, pos, scale: float) -> tuple[float, float]:
        """Pixel centre of the template whose peak index is `pos` (float, may include a sub-patch offset)."""
        h0, w0 = o.size0
        h, w = max(1, round(h0 * scale)), max(1, round(w0 * scale))
        ph, pw = self.patch_px
        return ((pos[1] - w // 2 + w / 2) * pw, (pos[0] - h // 2 + h / 2) * ph)

    # ================================================================== objects
    def add_object(self, feats: torch.Tensor, x: float, y: float, frame_idx: int, box_xyxy=None) -> Track:
        """New identity from a click at (x, y) or from a box (x0, y0, x1, y1), both in frame pixels."""
        cfg = self.cfg
        if box_xyxy is not None:
            x0, y0, x1, y1 = map(float, box_xyxy)
            a, b = self._to_patch(x0, y0), self._to_patch(max(x0, x1 - 1e-3), max(y0, y1 - 1e-3))
            pbox = (a[0], a[1], b[0], b[1])
            region = segment_box(feats, pbox, cfg)
            r0, c0, r1, c1 = pbox
            size_px = np.array([x1 - x0, y1 - y0], float)
            box_px = np.array([x0, y0, x1, y1], float)
        else:
            seed = self._to_patch(x, y)
            distinct = click_distinctness(feats, seed)
            region = segment_click(feats, seed, cfg)
            r0, c0, r1, c1 = bbox(region)
            box_px = self._pbox_to_px(r0, c0, r1, c1)
            size_px = np.array([box_px[2] - box_px[0], box_px[3] - box_px[1]], float)

        t0 = feats[r0:r1 + 1, c0:c1 + 1].permute(2, 0, 1).contiguous()
        fg = torch.from_numpy(region[r0:r1 + 1, c0:c1 + 1]).to(feats.device)
        weights = torch.where(fg, 1.0, cfg.bg_weight).float()
        cells = feats[torch.from_numpy(region).to(feats.device)]
        h, w = r1 - r0 + 1, c1 - c0 + 1
        pos = np.array([r0 + h // 2, c0 + w // 2], float)
        o = Track(oid=self._next_id, init_frame=frame_idx, t0=t0, weights=weights,
                  parts=object_prototypes(cells, cfg.n_parts), init_region=region, init_pos=pos,
                  size_px=size_px, bank=[t0], pos=pos.copy(), box_px=box_px, from_box=box_xyxy is not None,
                  distinct=1.0 if box_xyxy is not None else distinct)
        o.motion = self._new_motion(pos)
        self._next_id += 1
        self.objects.append(o)
        if cfg.distractor_aware:
            self._seed_distractors(feats, o)
        return o

    def remove_last(self):
        if self.objects:
            self.objects.pop()
        self._next_id = (self.objects[-1].oid + 1) if self.objects else 1

    def clear(self):
        self.objects.clear()
        self._next_id = 1

    def _new_motion(self, pos):
        if self.cfg.motion == "kalman":
            return KalmanCV(pos, self.cfg.kf_process_noise, self.cfg.kf_measure_noise)
        return EmaMotion(pos)

    def prepare_start(self, start_frame: int):
        """Reset per-run state; objects clicked on another frame are found by a global search."""
        for o in self.objects:
            o.trajectory.clear()
            o.bank = [o.t0]
            o.last_keyframe = -10 ** 9
            o.scale, o.lost = 1.0, 0
            o.pos = o.init_pos.copy()
            o.motion = self._new_motion(o.pos)
            if o.init_frame != start_frame:
                o.lost, o.pos, o.box_px = 1, None, None

    # ================================================================== matching
    def _correlate(self, fmap: torch.Tensor, kernels: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """(K, Hp, Wp) weighted mean cosine of each kernel placed at each position."""
        hp, wp = self.grid
        h, ww = kernels.shape[2:]
        pad = (h // 2, ww // 2)
        out = F.conv2d(fmap, kernels * w, padding=pad)[0, :, :hp, :wp]
        if self.cfg.border_aware:
            if self._ones is None or self._ones.device != fmap.device:
                self._ones = torch.ones(1, 1, hp, wp, device=fmap.device)
            valid = F.conv2d(self._ones, w[None, None], padding=pad)[0, 0, :hp, :wp]
            return out / valid.clamp(min=0.6 * float(w.sum()))
        return out / w.sum()

    def _response(self, fmap: torch.Tensor, o: Track, scales) -> dict:
        cfg = self.cfg
        n_bank = len(o.bank)
        use_d = cfg.distractor_aware and len(o.distractors) > 0
        stack = torch.stack(o.bank + (o.distractors if use_d else []))
        best = None
        for s in scales:
            s_abs = float(np.clip(o.scale * s, 0.15, 6.0))
            h0, w0 = o.size0
            h, w = max(1, round(h0 * s_abs)), max(1, round(w0 * s_abs))
            if (h, w) != (h0, w0):
                k = F.normalize(F.interpolate(stack, (h, w), mode="bilinear", align_corners=False), dim=1)
                wt = F.interpolate(o.weights[None, None], (h, w), mode="bilinear", align_corners=False)[0, 0]
            else:
                k, wt = stack, o.weights
            resp = self._correlate(fmap, k, wt)
            raw = resp[:n_bank].max(0).values
            conf = raw
            if use_d:
                dsim = resp[n_bank:].max(0).values
                conf = raw - cfg.distractor_weight * torch.relu(dsim - raw + cfg.distractor_margin)
            sel = conf - cfg.scale_penalty * abs(np.log(s))
            cur = dict(sel=sel, conf=conf, raw=raw, anchor=resp[0], scale=torch.full_like(sel, s_abs))
            if best is None:
                best = cur
            else:
                upd = sel > best["sel"]
                best = {key: torch.where(upd, cur[key], best[key]) for key in best}
        return {key: v.cpu().numpy() for key, v in best.items()}

    def _prior(self, o: Track, pred) -> tuple[np.ndarray, float]:
        """Gaussian around the predicted position, and its weight."""
        cfg = self.cfg
        hp, wp = self.grid
        if cfg.motion == "none" or pred is None:
            return np.ones((hp, wp)), 0.0
        weight = cfg.lost_prior_weight if o.lost else cfg.prior_weight
        if weight <= 0:
            return np.ones((hp, wp)), 0.0
        sigma = max(2.0, cfg.search_scale * o.scale * max(o.size0), o.motion.sigma)
        rr, cc = np.mgrid[0:hp, 0:wp]
        return np.exp(-((rr - pred[0]) ** 2 + (cc - pred[1]) ** 2) / (2 * sigma ** 2)), weight

    def _crop(self, fmap: torch.Tensor, o: Track, pbox) -> torch.Tensor:
        """Patch vectors under `pbox` (zero-padded outside the grid), resized to the template size."""
        r0, c0, r1, c1 = pbox
        hp, wp = self.grid
        pad = max(0, -r0, -c0, r1 - hp + 1, c1 - wp + 1)
        fm = F.pad(fmap, (pad, pad, pad, pad)) if pad else fmap
        crop = fm[0, :, r0 + pad:r1 + pad + 1, c0 + pad:c1 + pad + 1]
        crop = F.interpolate(crop[None], o.size0, mode="bilinear", align_corners=False)[0]
        return F.normalize(crop, dim=0)

    def _wsim(self, o: Track, a: torch.Tensor, b: torch.Tensor) -> float:
        return float(((a * b).sum(0) * o.weights).sum() / o.weights.sum())

    # ================================================================== distractor memory
    def _add_distractor(self, fmap, o: Track, pos, scale):
        d = self._crop(fmap, o, self._box_at(o, pos, scale))
        if max(self._wsim(o, d, t) for t in o.bank) >= self.cfg.distractor_conf:
            return  # looks like the target itself: not a distractor
        if any(self._wsim(o, d, e) >= self.cfg.distractor_dup for e in o.distractors):
            return
        o.distractors.append(d)
        if len(o.distractors) > self.cfg.distractor_bank:
            o.distractors.pop(0)

    def _seed_distractors(self, feats: torch.Tensor, o: Track, k: int = 3):
        """Look-alikes already visible in the first frame (other cars, other people ...)."""
        cfg = self.cfg
        fmap = feats.permute(2, 0, 1)[None]
        raw = self._correlate(fmap, o.t0[None], o.weights)[0].cpu().numpy()
        r0, c0, r1, c1 = self._box_at(o, o.pos, 1.0)
        blocked = box_mask(self.grid, r0 - 1, c0 - 1, r1 + 1, c1 + 1)
        h0, w0 = o.size0
        for _ in range(k):
            masked = np.where(blocked, -np.inf, raw)
            if not np.isfinite(masked).any():
                break
            p = np.unravel_index(int(np.argmax(masked)), masked.shape)
            if not (cfg.distractor_thresh <= masked[p] < cfg.distractor_conf):
                break
            self._add_distractor(fmap, o, p, 1.0)
            blocked |= box_mask(self.grid, p[0] - h0 // 2, p[1] - w0 // 2, p[0] + h0 // 2, p[1] + w0 // 2)

    # ================================================================== per frame
    @torch.inference_mode()
    def step(self, feats: torch.Tensor, frame_idx: int, commit: bool = True) -> list[StepResult]:
        cfg = self.cfg
        if not self.objects:
            return []
        hp, wp = self.grid
        fmap = feats.permute(2, 0, 1)[None]
        flat = feats.reshape(-1, feats.shape[-1])

        cands = []
        for o in self.objects:
            pred = None
            if o.pos is not None:
                if commit:
                    pred = o.motion.predict(freeze_velocity=o.lost > cfg.max_coast)
                else:
                    pred = o.pos.copy()
            r = self._response(fmap, o, cfg.redetect_scales if o.lost else cfg.scales)
            prior, weight = self._prior(o, pred)
            r["score"] = r["sel"] - weight * (1 - prior)
            r["pred"] = pred
            cands.append(r)

        # exclusivity: the most confident identity picks first; others cannot centre inside its box
        order = sorted(range(len(self.objects)), key=lambda i: -float(cands[i]["score"].max()))
        claimed = np.zeros((hp, wp), bool)
        chosen = {}
        for i in order:
            o, r = self.objects[i], cands[i]
            score = r["score"]
            masked = np.where(claimed, -np.inf, score) if (cfg.exclusive and claimed.any()) else score
            if not np.isfinite(masked).any():
                masked = score
            peak = np.unravel_index(int(np.argmax(masked)), masked.shape)
            pb = self._box_at(o, peak, float(r["scale"][peak]))
            outside = ~box_mask((hp, wp), *pb)
            others = np.where(outside, masked, -np.inf)
            margin = float(masked[peak] - others.max()) if np.isfinite(others).any() else 1.0
            chosen[i] = (peak, margin, others)
            if self._accept(o, float(r["conf"][peak]), margin):
                r0, c0, r1, c1 = pb
                ih, iw = (r1 - r0) * 0.3, (c1 - c0) * 0.3
                claimed |= box_mask((hp, wp), r0 + ih, c0 + iw, r1 - ih, c1 - iw)

        results = []
        for i, o in enumerate(self.objects):
            r = cands[i]
            peak, margin, others = chosen[i]
            conf, raw, scale = float(r["conf"][peak]), float(r["raw"][peak]), float(r["scale"][peak])
            parts = self._parts(o)
            sim = (flat @ parts.T).max(1).values.view(hp, wp).cpu().numpy()
            pred_px = self._pos_to_px(o, r["pred"], o.scale) if r["pred"] is not None else None

            if not self._accept(o, conf, margin):
                results.append(StepResult(sim, r["conf"], np.zeros((hp, wp), bool), peak, conf, raw,
                                          float(np.median(sim)), float(sim.max()), None, None, True, pred_px))
                if commit:
                    o.lost += 1
                    if isinstance(o.motion, EmaMotion):
                        o.motion.coast()
                    o.trajectory.append((frame_idx, None, None))
                continue

            box, center, cluster, lo, hi = self._locate(feats, flat, o, sim, peak, scale, r["conf"])
            results.append(StepResult(sim, r["conf"], cluster, peak, conf, raw, lo, hi, box, center, False, pred_px))
            if not commit:
                continue

            dr, dc = _subpatch(r["conf"], *peak)
            pos = np.array([peak[0] + dr, peak[1] + dc], float)
            if o.lost or o.pos is None:
                o.motion = self._new_motion(pos)  # re-acquired after a jump: velocity is unknown
            else:
                o.motion.update(pos)
            o.pos, o.scale, o.box_px, o.lost = pos, scale, box, 0
            o.trajectory.append((frame_idx, center[0], center[1]))

            if (cfg.adapt and conf >= cfg.update_thresh and margin >= cfg.update_margin
                    and float(r["anchor"][peak]) >= cfg.anchor_thresh
                    and frame_idx - o.last_keyframe >= cfg.keyframe_gap):
                self._add_keyframe(fmap, o, self._box_at(o, peak, scale), frame_idx)

            if cfg.distractor_aware and conf >= cfg.distractor_conf and np.isfinite(others).any():
                q = np.unravel_index(int(np.argmax(np.where(np.isfinite(others), r["raw"], -np.inf))), others.shape)
                if cfg.distractor_thresh <= r["raw"][q] < cfg.distractor_conf and conf - r["raw"][q] >= 0.03:
                    self._add_distractor(fmap, o, q, scale)
        return results

    def _accept(self, o: Track, conf: float, margin: float) -> bool:
        if o.lost:
            return conf >= self.cfg.redetect_thresh and margin >= self.cfg.redetect_margin
        return conf >= self.cfg.lost_thresh

    def _locate(self, feats, flat, o: Track, sim, peak, scale, conf_map):
        """Box, centre and object patches inside the matched template box."""
        cfg = self.cfg
        hp, wp = self.grid
        r0, c0, r1, c1 = self._box_at(o, peak, scale)
        inner = box_mask((hp, wp), r0, c0, r1, c1)
        if not inner.any():
            inner[peak] = True
        bg = ring_prototypes(feats, inner, cfg.ring_width, cfg.n_parts)
        s_bg = (flat @ bg.T).max(1).values.view(hp, wp).cpu().numpy()
        fg = (sim > s_bg + cfg.seg_margin) & box_mask((hp, wp), r0 - 1, c0 - 1, r1 + 1, c1 + 1)
        seed = np.unravel_index(int(np.argmax(np.where(inner, sim, -np.inf))), sim.shape)
        cluster = component(fg, seed)
        good = cluster.sum() >= 0.25 * inner.sum()
        mode = cfg.box_mode if cfg.box_mode != "auto" else ("template" if o.from_box else "cluster")

        if mode == "template" or not good:
            dr, dc = _subpatch(conf_map, *peak)
            cx, cy = self._pos_to_px(o, (peak[0] + dr, peak[1] + dc), scale)
            bw, bh = o.size_px * scale
            box = np.array([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], float)
        else:
            box = self._pbox_to_px(*bbox(cluster))
        if o.box_px is not None and cfg.box_smooth > 0 and o.lost == 0:
            box = cfg.box_smooth * o.box_px + (1 - cfg.box_smooth) * box
        H, W = self.frame_hw
        box = np.clip(box, [0, 0, 0, 0], [W, H, W, H])

        if mode == "cluster" and good:
            rows, cols = np.nonzero(cluster)
            wts = np.clip(sim[rows, cols] - s_bg[rows, cols], 1e-3, None)
            ph, pw = self.patch_px
            center = (float(((cols + 0.5) * wts).sum() / wts.sum() * pw), float(((rows + 0.5) * wts).sum() / wts.sum() * ph))
        else:
            center = (float((box[0] + box[2]) / 2), float((box[1] + box[3]) / 2))
        rg = ring(inner, cfg.ring_width)
        lo = float(np.percentile(sim[rg], 75)) if rg.any() else float(np.median(sim))
        hi = float(sim[cluster].max()) if cluster.any() else float(sim.max())
        return box, center, cluster, lo, hi

    def _parts(self, o: Track) -> torch.Tensor:
        """Initial parts + parts of the newest template (object cells only)."""
        cells = o.bank[-1].flatten(1).T[o.weights.flatten() >= 1]
        if not len(cells):
            return o.parts
        return torch.cat([o.parts, object_prototypes(cells, self.cfg.n_parts)])

    def _add_keyframe(self, fmap, o: Track, pbox, frame_idx: int):
        crop = self._crop(fmap, o, pbox)
        if max(self._wsim(o, crop, t) for t in o.bank) >= self.cfg.dup_thresh:
            return
        o.bank.append(crop)
        o.last_keyframe = frame_idx
        if len(o.bank) > self.cfg.bank_size:
            o.bank.pop(1)  # never evict the original template


__all__ = ["Tracker", "Track", "StepResult", "TrackerConfig", "kmeans"]
