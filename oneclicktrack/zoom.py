"""ZoomTracker: single-object tracking in a zoomed crop, with a closed-form online classifier.

Nothing is trained offline. The DINO backbone is frozen; per video the tracker solves small ridge regressions.

  zoom        the search region is a square crop around the object, resized so that the object always covers
              about the same number of patches: small objects get enough resolution and the cost is constant
  classifier  a k x k ridge-regression filter on PCA-reduced patch features regresses a Gaussian centred on
              the object. Everything else in the crop is a negative, so look-alikes are suppressed. The normal
              equations are accumulated over time (first frame kept with a fixed weight = anchor)
  box         width / height are fitted by aligning the current features with the first-frame template in a
              canonical box ("align"), or by a damped multi-scale search ("scales")
  lost        low classifier response -> no model update, growing search region, then the whole frame
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F

_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


@dataclass
class ZoomConfig:
    crop: int = 384                # crop resolution fed to the ViT (px)
    context: float = 4.0           # crop side = context * sqrt(w * h)
    layers: tuple = (3, 7, 11)        # ViT blocks whose patch features are concatenated
    pca: int = 64
    kernel: int = 5                # classifier kernel, in patches
    ridge: float = 1e-2            # relative to the mean diagonal of the normal matrix
    label_sigma: float = 0.2       # Gaussian label sigma as a fraction of the object size
    lr: float = 0.02               # forgetting rate of the running normal equations
    anchor: float = 0.4            # weight of the first frame in the solved system
    update_every: int = 5
    window: float = 0.3            # cosine-window influence
    augment: bool = True
    # box
    box_mode: str = "align"        # "align" | "regress" | "align+regress" | "scales" | "fixed"
    canon: int = 10                # canonical grid of the alignment
    canon_ctx: float = 1.3
    reg_ridge: float = 0.1         # "regress": closed-form box regression learned from jittered first-frame boxes
    reg_jitter: float = 0.3
    reg_center: float = 0.0        # fraction of the regressed centre shift that is applied
    refine: str = ""               # "" | "sam" (optional promptable segmenter, see refine.py)
    refine_lr: float = 0.5
    size_lr: float = 0.3
    size_step: float = 0.05        # candidate step for width / height
    size_penalty: float = 0.1
    template_lr: float = 0.02
    max_change: float = 4.0        # area may change at most by this factor squared-root wise from frame 0
    # confidence (relative to the first-frame response)
    update_conf: float = 0.45
    lost_conf: float = 0.25
    grow: float = 1.5              # crop growth after lost frames
    global_after: int = 10


class ZoomTracker:
    def __init__(self, backbone, cfg: ZoomConfig | None = None, refiner=None):
        self.bb, self.cfg = backbone, cfg or ZoomConfig()
        self.device = backbone.device
        self.refiner = refiner if self.cfg.refine else None
        p = backbone.patch
        self.g = self.cfg.crop // p
        self.R = self.g * p
        self._mean = torch.tensor(_MEAN, device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor(_STD, device=self.device).view(1, 3, 1, 1)
        hann = torch.hann_window(self.g * 8, periodic=False, device=self.device)
        self.hann = hann[:, None] * hann[None]

    # ================================================================== features
    def _crop(self, frame, cx, cy, side):
        s = self.R / side
        m = np.array([[s, 0, self.R / 2 - s * cx - 0.5 * (1 - s)], [0, s, self.R / 2 - s * cy - 0.5 * (1 - s)]], np.float64)
        return cv2.warpAffine(frame, m, (self.R, self.R), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                              borderValue=self.fill)

    @torch.inference_mode()
    def _features(self, crops) -> torch.Tensor:
        """(n, C, g, g); each layer's patch vectors are unit length before concatenation."""
        x = torch.from_numpy(np.stack(crops)[..., ::-1].copy()).to(self.device).permute(0, 3, 1, 2).float() / 255
        x = ((x - self._mean) / self._std).to(self.bb.dtype)
        outs = self.bb.model.forward_intermediates(x, indices=list(self.cfg.layers), norm=True,
                                                   output_fmt="NCHW", intermediates_only=True)
        return torch.cat([F.normalize(o.float(), dim=1) for o in outs], 1)

    def _project(self, f):
        n, c, h, w = f.shape
        z = (f.permute(0, 2, 3, 1).reshape(-1, c) - self.mu) @ self.P
        return z.view(n, h, w, -1).permute(0, 3, 1, 2)

    # ================================================================== classifier
    def _label(self, dx, dy, side, w, h):
        """Gaussian centred at offset (dx, dy) px from the crop centre."""
        g = self.g
        c = (torch.arange(g, device=self.device) + 0.5) / g * side - side / 2
        s = self.cfg.label_sigma * np.sqrt(w * h)
        s = max(s, 0.6 * side / g)
        return torch.exp(-((c[:, None] - dy) ** 2 + (c[None] - dx) ** 2) / (2 * s * s))

    def _normal(self, z, y):
        k = self.cfg.kernel
        X = F.unfold(z, k, padding=k // 2)  # (n, D k k, g g)
        X = X.permute(1, 0, 2).reshape(X.shape[1], -1)
        X = torch.cat([X, torch.ones_like(X[:1])])
        y = y.reshape(-1)
        wt = 0.1 + y  # balance the few positives against the many negatives
        XW = X * wt
        s = wt.sum()
        return XW @ X.T / s, XW @ y / s

    def _solve(self):
        a = self.cfg.anchor
        A = a * self.A0 + (1 - a) * self.A
        b = a * self.b0 + (1 - a) * self.b
        lam = self.cfg.ridge * A.diagonal()[:-1].mean()
        reg = torch.full((A.shape[0],), float(lam), device=A.device)
        reg[-1] = 1e-6
        self.w = torch.linalg.solve(A + torch.diag(reg), b)

    def _respond(self, z):
        k = self.cfg.kernel
        f = self.w[:-1].view(1, -1, k, k)
        r = F.conv2d(z, f, padding=k // 2) + self.w[-1]
        return F.interpolate(r, scale_factor=8, mode="bicubic", align_corners=False)[:, 0]

    # ================================================================== box alignment
    def _canon(self, z, dx, dy, w, h, side):
        """Features sampled on an n x n grid spanning ctx * box, for candidate boxes (tensors of length m)."""
        n, ctx = self.cfg.canon, self.cfg.canon_ctx
        u = ((torch.arange(n, device=self.device) + 0.5) / n - 0.5) * ctx
        gx = (dx[:, None, None] + u[None, None, :] * w[:, None, None]).expand(-1, n, n) * 2 / side
        gy = (dy[:, None, None] + u[None, :, None] * h[:, None, None]).expand(-1, n, n) * 2 / side
        grid = torch.stack([gx, gy], -1).reshape(1, -1, n, 2)
        s = F.grid_sample(z, grid, mode="bilinear", padding_mode="border", align_corners=False)
        return s.view(z.shape[1], -1, n, n).permute(1, 0, 2, 3)

    def _fit_size(self, z, dx, dy, side):
        cfg = self.cfg
        m = torch.tensor([-2, -1, 0, 1, 2], device=self.device) * cfg.size_step
        ew, eh = torch.meshgrid(m, m, indexing="ij")
        ew, eh = ew.reshape(-1), eh.reshape(-1)
        one = torch.ones_like(ew)
        c = self._canon(z, dx * one, dy * one, self.w_px * torch.exp(ew), self.h_px * torch.exp(eh), side)
        c = F.normalize(c, dim=1)
        score = 0.5 * (c * self.T0).sum(1).mean((1, 2)) + 0.5 * (c * self.T).sum(1).mean((1, 2))
        score = score - cfg.size_penalty * (ew.abs() + eh.abs()) / cfg.size_step * 0.1
        i = int(score.argmax())
        return float(torch.exp(ew[i])), float(torch.exp(eh[i]))

    def _learn_regression(self, z, views, side, per_view=96):
        """Ridge regression: canonical features of a jittered box -> correction back to the true box."""
        cfg, g = self.cfg, torch.Generator(device=self.device).manual_seed(0)
        Fs, Ts = [], []
        for zi, (a, b, s) in zip(z, views):
            u = torch.rand(4, per_view, device=self.device, generator=g) * 2 - 1
            w, h = self.w_px * torch.exp(u[2] * cfg.reg_jitter), self.h_px * torch.exp(u[3] * cfg.reg_jitter)
            ex, ey = u[0] * 0.15 * self.w_px, u[1] * 0.15 * self.h_px
            c = self._canon(zi[None], ex - a, ey - b, w, h, side * s)
            Fs.append(F.normalize(c, dim=1).flatten(1))
            Ts.append(torch.stack([-ex / w, -ey / h, torch.log(self.w_px / w), torch.log(self.h_px / h)], 1))
        X, T = torch.cat(Fs), torch.cat(Ts)
        self.reg_mu = X.mean(0)
        X = X - self.reg_mu
        K = X @ X.T
        K = K + cfg.reg_ridge * K.diagonal().mean() * torch.eye(len(K), device=self.device)
        self.reg_w = X.T @ torch.linalg.solve(K, T)

    def _regress(self, z, dx, dy, side):
        t = lambda v: torch.tensor([float(v)], device=self.device)  # noqa: E731
        c = F.normalize(self._canon(z, t(dx), t(dy), t(self.w_px), t(self.h_px), side), dim=1).flatten(1)
        return ((c - self.reg_mu) @ self.reg_w)[0].clamp(-0.3, 0.3).tolist()

    def _template(self, z, dx, dy, side):
        t = lambda v: torch.tensor([float(v)], device=self.device)  # noqa: E731
        return F.normalize(self._canon(z, t(dx), t(dy), t(self.w_px), t(self.h_px), side), dim=1)

    # ================================================================== public API
    @torch.inference_mode()
    def init(self, frame, xywh):
        cfg = self.cfg
        x, y, w, h = map(float, xywh)
        self.H, self.W = frame.shape[:2]
        self.fill = tuple(float(v) for v in frame.reshape(-1, 3).mean(0))
        self.cx, self.cy, self.w_px, self.h_px = x + w / 2, y + h / 2, w, h
        self.w0, self.h0 = w, h
        side = self._side()
        shifts = [(0.0, 0.0, 1.0)]
        if cfg.augment:
            d = 0.3 * side / 2
            shifts += [(d, 0, 1), (-d, 0, 1), (0, d, 1), (0, -d, 1), (d / 2, d / 2, 0.9), (-d / 2, -d / 2, 1.1), (d / 2, -d / 2, 1.1)]
        crops = [self._crop(frame, self.cx + a, self.cy + b, side * s) for a, b, s in shifts]
        f = self._features(crops)
        flat = f.permute(0, 2, 3, 1).reshape(-1, f.shape[1])
        self.mu = flat.mean(0)
        c = flat - self.mu
        _, V = torch.linalg.eigh(c.T @ c / len(c))
        self.P = V[:, -cfg.pca:].flip(1)
        self.P = self.P / (c @ self.P).norm(dim=1).mean()
        z = self._project(f)
        lab = torch.stack([self._label(-a, -b, side * s, w, h) for a, b, s in shifts])
        self.A0, self.b0 = self._normal(z, lab)
        self.A, self.b = self.A0.clone(), self.b0.clone()
        self._solve()
        self.ref = max(1e-3, float(self._respond(z[:1]).max()))
        self.T0 = self._template(z[:1], 0, 0, side)
        self.T = self.T0.clone()
        if "regress" in cfg.box_mode:
            self._learn_regression(z, shifts, side)
        if self.refiner is not None:
            self.refiner.init(frame, (x, y, w, h))
        self.lost, self.t, self.conf = 0, 0, 1.0
        self.last_crop_response, self.view = None, (self.cx, self.cy, side)

    def _side(self):
        return max(16.0, self.cfg.context * np.sqrt(self.w_px * self.h_px))

    def _peak(self, resp, side, window):
        """Best position in one response map: (windowed score, raw score, dx, dy)."""
        r = resp if window <= 0 else resp * (1 - window) + window * self.hann * self.ref
        i = int(r.argmax())
        n = r.shape[-1]
        yy, xx = divmod(i, n)
        return float(r[yy, xx]), float(resp[yy, xx]), ((xx + 0.5) / n - 0.5) * side, ((yy + 0.5) / n - 0.5) * side

    def _global(self, frame):
        """Classify overlapping crops that cover the whole frame at the current object scale."""
        side = self._side()
        step = side / 2
        xs = np.arange(step, max(self.W, step + 1), step)
        ys = np.arange(step, max(self.H, step + 1), step)
        pts = [(a, b) for b in ys for a in xs]
        if len(pts) > 48:
            f = np.sqrt(len(pts) / 48)
            xs, ys = np.arange(step, self.W, step * f), np.arange(step, self.H, step * f)
            pts = [(a, b) for b in ys for a in xs]
        best = (-1e9, 0, 0)
        for i in range(0, len(pts), 16):
            z = self._project(self._features([self._crop(frame, a, b, side) for a, b in pts[i:i + 16]]))
            for (a, b), r in zip(pts[i:i + 16], self._respond(z)):
                _, raw, dx, dy = self._peak(r, side, 0.0)
                if raw > best[0] and 0 <= a + dx < self.W and 0 <= b + dy < self.H:
                    best = (raw, a + dx, b + dy)
        return best

    @torch.inference_mode()
    def update(self, frame):
        """Returns ((x, y, w, h), confidence, lost)."""
        cfg = self.cfg
        self.t += 1
        side = self._side()
        if self.lost > 3:
            side *= cfg.grow
        if self.lost >= cfg.global_after and self.lost % cfg.global_after == 0:
            raw, gx, gy = self._global(frame)
            if raw / self.ref >= cfg.update_conf:
                self.cx, self.cy, side = gx, gy, self._side()

        self.view = (self.cx, self.cy, side)  # searched square, for display
        steps = (1 / 1.04, 1.0, 1.04) if cfg.box_mode == "scales" and not self.lost else (1.0,)
        z = self._project(self._features([self._crop(frame, self.cx, self.cy, side * s) for s in steps]))
        resp = self._respond(z)
        peaks = [self._peak(resp[i], side * s, cfg.window) for i, s in enumerate(steps)]
        i = int(np.argmax([p[0] * (1.0 if s == 1.0 else 1 - cfg.size_penalty) for p, s in zip(peaks, steps)]))
        _, raw, dx, dy = peaks[i]
        self.conf = raw / self.ref
        self.last_crop_response = resp[i]
        if self.conf < cfg.lost_conf:
            self.lost += 1
            return self.box(), self.conf, True
        self.lost = 0
        s_side = side * steps[i]
        self.cx = float(np.clip(self.cx + dx, 0, self.W))
        self.cy = float(np.clip(self.cy + dy, 0, self.H))
        zi = z[i:i + 1]

        fw = fh = steps[i]
        if self.conf >= cfg.update_conf:
            if cfg.box_mode.startswith("align"):
                fw, fh = self._fit_size(zi, dx, dy, s_side)
            if "regress" in cfg.box_mode:
                tx, ty, tw, th = self._regress(zi, dx, dy, s_side)
                mix = 0.5 if cfg.box_mode.startswith("align") else 1.0
                fw, fh = 1 + (1 - mix) * (fw - 1) + mix * (np.exp(tw) - 1), 1 + (1 - mix) * (fh - 1) + mix * (np.exp(th) - 1)
                mx, my = cfg.reg_center * tx * self.w_px, cfg.reg_center * ty * self.h_px
                self.cx, self.cy, dx, dy = self.cx + mx, self.cy + my, dx + mx, dy + my
        lim = cfg.max_change
        self.w_px = float(np.clip(self.w_px * (1 + cfg.size_lr * (fw - 1)), max(3, self.w0 / lim), self.w0 * lim))
        self.h_px = float(np.clip(self.h_px * (1 + cfg.size_lr * (fh - 1)), max(3, self.h0 / lim), self.h0 * lim))

        out = self.box()
        if self.refiner is not None and self.conf >= cfg.update_conf:
            q = self.refiner(frame, out)
            if q is not None:
                a = cfg.refine_lr
                self.w_px = float(np.clip((1 - a) * self.w_px + a * q[2], self.w0 / lim, self.w0 * lim))
                self.h_px = float(np.clip((1 - a) * self.h_px + a * q[3], self.h0 / lim, self.h0 * lim))
                out = q  # report the refined box; the classifier keeps its own centre

        if self.conf >= cfg.update_conf:
            A, b = self._normal(zi, self._label(dx, dy, s_side, self.w_px, self.h_px))
            self.A = (1 - cfg.lr) * self.A + cfg.lr * A
            self.b = (1 - cfg.lr) * self.b + cfg.lr * b
            self.T = F.normalize((1 - cfg.template_lr) * self.T + cfg.template_lr * self._template(zi, dx, dy, s_side), dim=1)
            if self.t % cfg.update_every == 0:
                self._solve()
        return (out if self.refiner is not None else self.box()), self.conf, False

    def box(self):
        return self.cx - self.w_px / 2, self.cy - self.h_px / 2, self.w_px, self.h_px
