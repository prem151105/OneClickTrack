import numpy as np

from oneclicktrack.eval.datasets import load_otb, read_boxes
from oneclicktrack.eval.metrics import center_error, iou, sequence_scores, summarize
from oneclicktrack.motion import EmaMotion, KalmanCV


def test_iou_basic():
    a = np.array([[0, 0, 10, 10], [0, 0, 10, 10], [0, 0, 10, 10]], float)
    b = np.array([[0, 0, 10, 10], [5, 0, 10, 10], [20, 20, 5, 5]], float)
    np.testing.assert_allclose(iou(a, b), [1.0, 50 / 150, 0.0])


def test_center_error():
    a = np.array([[0, 0, 10, 10]], float)
    b = np.array([[3, 4, 10, 10]], float)
    assert center_error(a, b)[0] == 5.0


def test_perfect_tracker_scores():
    gt = np.array([[10 + i, 20, 30, 40] for i in range(50)], float)
    s = summarize([sequence_scores(gt.copy(), gt)])
    assert s["Precision@20px"] == 1.0 and s["Success@0.5"] == 1.0
    assert abs(s["AUC"] - 20 / 21) < 1e-9  # success is "> threshold", so the threshold 1.0 counts 0


def test_invalid_gt_frames_ignored():
    gt = np.array([[0, 0, 10, 10]] * 5 + [[0, 0, 0, 0]] * 5, float)
    pred = np.array([[0, 0, 10, 10]] * 10, float)
    assert sequence_scores(pred, gt)["frames"] == 4  # frame 0 excluded, 5 invalid excluded


def test_otb_loader(tmp_path):
    d = tmp_path / "Car" / "img"
    d.mkdir(parents=True)
    for i in range(1, 8):
        (d / f"{i:04d}.jpg").write_bytes(b"")
    (tmp_path / "Car" / "groundtruth_rect.txt").write_text("\n".join("1,2,3,4" for _ in range(5)))
    (tmp_path / "Car" / "groundtruth_rect.1.txt").write_text("")  # empty placeholder must be skipped
    (seq,) = load_otb(tmp_path, verbose=False)
    assert seq.name == "Car" and len(seq.frames) == 5 and seq.frames[0].endswith("0003.jpg")
    p = tmp_path / "tabs.txt"
    p.write_text("1\t2\t3\t4\n5 6 7 8\n")
    np.testing.assert_allclose(read_boxes(p), [[1, 2, 3, 4], [5, 6, 7, 8]])


def test_kalman_tracks_constant_velocity():
    kf = KalmanCV(np.array([0.0, 0.0]))
    for t in range(1, 20):
        kf.predict()
        kf.update(np.array([t * 1.0, t * 0.5]))
    pred = kf.predict()
    np.testing.assert_allclose(pred, [20.0, 10.0], atol=0.3)
    s0 = kf.sigma
    for _ in range(10):  # occlusion: uncertainty grows
        kf.predict()
    assert kf.sigma > s0


def test_ema_motion():
    m = EmaMotion(np.array([0.0, 0.0]))
    for t in range(1, 30):
        m.predict()
        m.update(np.array([t * 1.0, 0.0]))
    assert abs(m.predict()[0] - 30.0) < 0.5
