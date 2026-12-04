"""Phase 4: rules, threshold calibration, evaluation report and the real-time detector (fake pose model)."""
from __future__ import annotations

import csv
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from actiondet.evaluate import calibrate, decide
from actiondet.rules import Confirmer, Rules
from test_model import ROOT, _small_train_cfg, prepared  # noqa: F401  (fixture re-export)

CLASSES = ["normal", "violence", "fall"]


def _kpts_person(cx, top, h, lying=False):
    """COCO-17 keypoints (px) for a standing or lying person."""
    k = np.zeros((17, 3), np.float32)
    k[:, 2] = 0.9
    if lying:   # torso horizontal
        k[[5, 6], :2] = [[cx - h * 0.3, top], [cx - h * 0.3, top + 5]]
        k[[11, 12], :2] = [[cx + h * 0.1, top], [cx + h * 0.1, top + 5]]
    else:
        k[[5, 6], :2] = [[cx - 10, top + 0.2 * h], [cx + 10, top + 0.2 * h]]
        k[[11, 12], :2] = [[cx - 8, top + 0.55 * h], [cx + 8, top + 0.55 * h]]
    return k


def _frame(people):
    """people: list of (tid, box[x1,y1,x2,y2], kpts) -> arrays as fed to Rules.update."""
    b = np.array([[*p[1], 0.9] for p in people], np.float32).reshape(-1, 5)
    k = np.stack([p[2] for p in people]) if people else np.zeros((0, 17, 3), np.float32)
    return b, k, np.array([p[0] for p in people], np.int32)


def test_running_vs_walking():
    cfg = yaml.safe_load((ROOT / "configs" / "realtime.yaml").read_text())["rules"]
    for speed, expect in ((0.6, False), (3.0, True)):   # body heights per second
        r = Rules(cfg)
        for i in range(20):
            t = i / 15
            x = 100 + speed * 100 * t
            r.update(t, *_frame([(1, [x - 20, 100, x + 20, 200], _kpts_person(x, 100, 100))]))
        assert ("RUNNING" in r.tracks[1].tags) == expect, speed


def test_fall_gate_needs_transition():
    cfg = yaml.safe_load((ROOT / "configs" / "realtime.yaml").read_text())["rules"]
    r = Rules(cfg)
    t = 0.0
    for i in range(10):       # standing
        t = i / 15
        r.update(t, *_frame([(1, [80, 100, 120, 200], _kpts_person(100, 100, 100))]))
    assert r.fall_gate(t) == []
    for i in range(10, 15):   # lying
        t = i / 15
        r.update(t, *_frame([(1, [50, 170, 150, 200], _kpts_person(100, 180, 100, lying=True))]))
    assert r.fall_gate(t) == [1]
    # someone who was lying all along (e.g. on a sofa) is not a fall
    r2 = Rules(cfg)
    for i in range(15):
        r2.update(i / 15, *_frame([(2, [50, 170, 150, 200], _kpts_person(100, 180, 100, lying=True))]))
    assert r2.fall_gate(14 / 15) == []


def test_violence_gate_needs_two_close_people():
    r = Rules({"violence_close": 1.2, "violence_min_frac": 0.3})
    one = np.array([[0, 0, 40, 100, 0.9]], np.float32)
    close = np.array([[0, 0, 40, 100, 0.9], [50, 0, 90, 100, 0.9]], np.float32)
    far = np.array([[0, 0, 40, 100, 0.9], [500, 0, 540, 100, 0.9]], np.float32)
    assert not r.violence_gate([one] * 10)
    assert not r.violence_gate([far] * 10)
    assert r.violence_gate([close] * 10)


def test_confirmer_needs_consecutive_and_cooldown():
    c = Confirmer({"violence": 3}, cooldown_sec=10)
    seq = [True, True, False, True, True, True, True]
    fired = [c.step(i, {"violence": s}) for i, s in enumerate(seq)]
    assert fired == [[], [], [], [], [], ["violence"], []]
    assert c.step(20, {"violence": True}) == ["violence"]   # after cooldown, still active -> fires again


def test_calibration_gives_zero_false_alarms():
    rng = np.random.default_rng(0)
    rows = []
    for lab in CLASSES:
        for _ in range(50):
            p = rng.dirichlet([1, 1, 1])
            p[CLASSES.index(lab)] += 1.0
            p /= p.sum()
            rows.append({"label": lab, "label_id": CLASSES.index(lab), **{f"p_{c}": v for c, v in zip(CLASSES, p)}})
    df = pd.DataFrame(rows)
    thr = calibrate(df, CLASSES)
    pred = decide(df, CLASSES, thr)
    normal = df["label_id"].to_numpy() == 0
    assert (pred[normal] == 0).all()                       # no alarm on any normal clip
    assert (pred[df["label"] == "violence"] != 2).all()    # violence never called fall
    assert (decide(df, CLASSES, None) == df[[f"p_{c}" for c in CLASSES]].to_numpy().argmax(1)).all()


class _FakeTensor:
    def __init__(self, a):
        self.a = np.asarray(a)

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class _Boxes:
    def __init__(self, xyxy, conf, ids):
        self.xyxy, self.conf, self.id = _FakeTensor(xyxy), _FakeTensor(conf), _FakeTensor(ids)

    def __len__(self):
        return len(self.conf.a)


class _FakeYOLO:
    """Two people walking towards each other; enough for the detector's plumbing."""

    def __init__(self, *_a, **_k):
        self.n = 0

    def track(self, frame, **_k):
        h, w = frame.shape[:2]
        self.n += 1
        boxes, kps = [], []
        for x in (0.3 * w + self.n, 0.7 * w - self.n):
            boxes.append([x - 10, 0.3 * h, x + 10, 0.8 * h])
            kps.append(_kpts_person(x, 0.3 * h, 0.5 * h))
        return [types.SimpleNamespace(boxes=_Boxes(boxes, [0.9, 0.9], [1, 2]),
                                      keypoints=types.SimpleNamespace(data=_FakeTensor(np.stack(kps))))]


def test_evaluate_and_realtime_end_to_end(prepared, tmp_path, monkeypatch):  # noqa: F811
    import actiondet.models.build as mb
    from actiondet import evaluate as ev
    from actiondet import realtime as rt
    from actiondet.train import train

    monkeypatch.setitem(mb.RGB_PRESETS, "tiny", (32, 2))
    cfg = _small_train_cfg(prepared, tmp_path, "rgb_pose")
    train(cfg, max_steps=2)
    run = Path(cfg["output_dir"])

    monkeypatch.setattr(sys, "argv", ["evaluate", "--runs", str(run), "--views", "1",
                                      "--out", str(tmp_path / "report.md")])
    ev.main()
    assert (run / "thresholds.json").exists() and (tmp_path / "report.md").read_text().startswith("# Phase 4")
    for s in ("val", "test", "fp_eval"):
        if (run / f"preds_{s}.csv").exists():
            assert {"p_normal", "p_violence", "p_fall"} <= set(pd.read_csv(run / f"preds_{s}.csv").columns)

    # real-time on a synthetic video folder (normal/ sub-folder -> false-alarm summary)
    vid_dir = tmp_path / "videos" / "normal"
    vid_dir.mkdir(parents=True)
    vw = cv2.VideoWriter(str(vid_dir / "room.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (160, 120))
    for i in range(90):
        vw.write(np.full((120, 160, 3), (i * 2) % 255, np.uint8))
    vw.release()
    rcfg = yaml.safe_load((ROOT / "configs" / "realtime.yaml").read_text())
    rcfg["run"] = str(run)
    (tmp_path / "rt.yaml").write_text(yaml.safe_dump(rcfg))
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=_FakeYOLO))
    monkeypatch.setattr(sys, "argv", ["realtime", "--source", str(tmp_path / "videos"), "--config",
                                      str(tmp_path / "rt.yaml"), "--out", str(tmp_path / "rt_out"), "--device", "cpu"])
    rt.main()
    out = tmp_path / "rt_out"
    assert (out / "normal_room_annotated.mp4").stat().st_size > 0
    rows = list(csv.DictReader(open(out / "summary.csv")))
    assert rows[0]["video"] == "normal_room" and int(rows[0]["frames"]) == 45   # 3 s at 15 fps
    cap = cv2.VideoCapture(str(out / "normal_room_annotated.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 45
