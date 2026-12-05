import numpy as np
import pytest

from oneclicktrack import Tracker, TrackerConfig
from synthetic import SynthScene

P = 16  # synthetic patch size in pixels


def make_tracker(scene, preset="full", **kw):
    tr = Tracker(TrackerConfig.preset(preset, **kw))
    tr.set_geometry(scene.grid, (scene.grid[0] * P, scene.grid[1] * P))
    return tr


def path(n, start=(5, 5), step=(0.4, 0.8)):
    return [(int(round(start[0] + i * step[0])), int(round(start[1] + i * step[1]))) for i in range(n)]


@pytest.mark.parametrize("init", ["box", "click"])
def test_follows_moving_object(init):
    scene = SynthScene(seed=1)
    traj = path(30)
    tr = make_tracker(scene)
    f0 = scene.frame(traj[0])
    cx, cy = scene.center_px(traj[0], P)
    if init == "box":
        tr.add_object(f0, cx, cy, 0, scene.box_px(traj[0], P))
    else:
        tr.add_object(f0, cx, cy, 0)
    tr.prepare_start(0)
    for i, pos in enumerate(traj):
        r = tr.step(scene.frame(pos), i)[0]
        assert not r.lost, f"lost at frame {i}"
        gx, gy = scene.center_px(pos, P)
        assert np.hypot(r.center[0] - gx, r.center[1] - gy) < 1.5 * P, f"frame {i}: {r.center} vs {(gx, gy)}"


def test_click_segments_whole_object():
    scene = SynthScene(seed=2)
    tr = make_tracker(scene)
    pos = (10, 12)
    cx, cy = scene.center_px(pos, P)
    o = tr.add_object(scene.frame(pos), cx, cy, 0)
    expected = scene.obj[0] * scene.obj[1]
    assert abs(int(o.init_region.sum()) - expected) <= 2


def test_lost_during_occlusion_and_reacquired():
    scene = SynthScene(seed=3)
    tr = make_tracker(scene)
    pos = (8, 8)
    tr.add_object(scene.frame(pos), *scene.center_px(pos, P), 0, scene.box_px(pos, P))
    tr.prepare_start(0)
    states = []
    for i in range(40):
        visible = not (10 <= i < 20)
        target = pos if i < 20 else (14, 22)  # reappears somewhere else
        states.append(tr.step(scene.frame(target if visible else None), i)[0])
    assert all(not s.lost for s in states[:10])
    assert all(s.lost for s in states[10:20])
    assert not states[25].lost, "not re-acquired after reappearing"
    gx, gy = scene.center_px((14, 22), P)
    assert np.hypot(states[30].center[0] - gx, states[30].center[1] - gy) < 1.5 * P


def _occlusion_with_twin(preset):
    """Target hidden for 15 frames while a look-alike stays visible. Returns frames spent on the twin."""
    scene = SynthScene(seed=4, distractor_sim=0.83)
    tr = make_tracker(scene, preset)
    target, twin = (6, 6), (18, 26)
    tr.add_object(scene.frame(target, twin), *scene.center_px(target, P), 0, scene.box_px(target, P))
    tr.prepare_start(0)
    on_twin = 0
    tx, ty = scene.center_px(twin, P)
    for i in range(35):
        hidden = 10 <= i < 25
        r = tr.step(scene.frame(None if hidden else target, twin), i)[0]
        if not r.lost and np.hypot(r.center[0] - tx, r.center[1] - ty) < 2 * P:
            on_twin += 1
    return on_twin, tr


def test_distractor_memory_prevents_identity_switch():
    on_twin_full, tr = _occlusion_with_twin("full")
    assert len(tr.objects[0].distractors) >= 1, "look-alike was not remembered"
    assert on_twin_full == 0
    on_twin_base, _ = _occlusion_with_twin("base")
    assert on_twin_base > 0, "the synthetic case should fool the base tracker"


def test_two_identities_stay_apart():
    scene = SynthScene(seed=5, distractor_sim=0.83)
    tr = make_tracker(scene)
    a, b = (5, 5), (5, 20)
    f0 = scene.frame(a, b)
    tr.add_object(f0, *scene.center_px(a, P), 0, scene.box_px(a, P))
    tr.add_object(f0, *scene.center_px(b, P), 0, scene.box_px(b, P))
    tr.prepare_start(0)
    for i in range(15):
        r1, r2 = tr.step(scene.frame(a, b), i)
        assert not r1.lost and not r2.lost
        assert abs(r1.center[0] - r2.center[0]) > 5 * P


def test_presets_exist():
    for name in ("full", "base", "no-kalman", "no-distractor", "no-border", "no-memory", "no-prior", "cluster-box"):
        TrackerConfig.preset(name)
    with pytest.raises(ValueError):
        TrackerConfig.preset("nope")
