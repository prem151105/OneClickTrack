"""All tracker settings in one place.

The defaults are the full OneClickTrack method. `TrackerConfig.preset("base")` switches off the three
additions (Kalman motion, distractor memory, border-aware scoring) and gives the plain region-matching
tracker the project started from, which is what the ablation study compares against.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace


@dataclass
class TrackerConfig:
    # ---------------------------------------------------------------- initial segmentation (click -> region)
    core_rel: float = 0.4          # core patch: sim(click) >= bg + core_rel * (1 - bg)
    core_window: float = 0.15      # search window around the click, as a fraction of the grid size
    seg_iters: int = 4             # refinement rounds (the region grows at most one patch per round)
    seg_margin: float = 0.03       # a patch is "object" if sim(object) > sim(background ring) + margin
    ring_width: int = 2            # width of the background ring, in patches
    n_parts: int = 3               # k-means part prototypes per object / per background ring

    # ---------------------------------------------------------------- region matching
    bg_weight: float = 0.25        # template weight of background cells inside the object box
    scales: tuple = (0.92, 1.0, 1.08)
    redetect_scales: tuple = (0.6, 0.75, 0.9, 1.0, 1.15, 1.35, 1.6)
    scale_penalty: float = 0.02    # score penalty per |log(scale change)|
    border_aware: bool = True      # normalise by the template weight that is inside the frame

    # Region-match score on DINO ViT-S: unrelated regions ~0.45-0.5, other objects of the same class
    # ~0.75-0.86, the same object ~0.9-1.0. Two thresholds = hysteresis (easy to keep, hard to re-acquire).
    lost_thresh: float = 0.78
    redetect_thresh: float = 0.85
    redetect_margin: float = 0.03

    # ---------------------------------------------------------------- motion model
    motion: str = "kalman"         # "kalman" | "ema" | "none"
    prior_weight: float = 0.05     # score -= prior_weight * (1 - gaussian prior around the prediction)
    lost_prior_weight: float = 0.03  # weaker prior while re-detecting (0 = search the frame uniformly)
    search_scale: float = 1.5      # prior sigma = search_scale * object size (in patches), at least
    kf_process_noise: float = 0.05
    kf_measure_noise: float = 0.5
    max_coast: int = 30            # stop extrapolating velocity after this many lost frames

    # ---------------------------------------------------------------- distractor-aware memory
    distractor_aware: bool = True
    distractor_thresh: float = 0.80  # a second peak this strong (outside the target) is a distractor
    distractor_conf: float = 0.88    # ... harvested only while the target match is at least this
    distractor_margin: float = 0.02  # penalise where sim(distractor) > sim(target) - margin
    distractor_weight: float = 1.0
    distractor_bank: int = 8
    distractor_dup: float = 0.95

    exclusive: bool = True         # two identities cannot share a location

    # ---------------------------------------------------------------- appearance memory (anchored)
    adapt: bool = True
    update_thresh: float = 0.85    # add a keyframe only on a STRONG match ...
    update_margin: float = 0.05    # ... that is unambiguous ...
    anchor_thresh: float = 0.70    # ... and still agrees with the original template (no drift)
    dup_thresh: float = 0.93
    bank_size: int = 6             # original template + up to 5 keyframes
    keyframe_gap: int = 5

    # ---------------------------------------------------------------- output box
    box_mode: str = "auto"         # "cluster" (extent of object patches) | "template" (matched template box) |
                                   # "auto" = template if the object was given as a box, cluster if clicked
    box_smooth: float = 0.4

    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def preset(cls, name: str, **overrides) -> "TrackerConfig":
        base = cls()
        presets = {
            "full": {},
            "base": dict(motion="ema", distractor_aware=False, border_aware=False, lost_prior_weight=0.0,
                         box_mode="cluster"),
            "no-kalman": dict(motion="ema", lost_prior_weight=0.0),
            "no-distractor": dict(distractor_aware=False),
            "no-border": dict(border_aware=False),
            "no-memory": dict(adapt=False),
            "no-prior": dict(motion="none"),
            "cluster-box": dict(box_mode="cluster"),
        }
        if name not in presets:
            raise ValueError(f"unknown preset '{name}', choose from {sorted(presets)}")
        return replace(base, **presets[name], **overrides)


PRESETS = ("full", "base", "no-kalman", "no-distractor", "no-border", "no-memory", "no-prior", "cluster-box")
