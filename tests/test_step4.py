"""Step 4: skeleton windows (time grid, track choice, normalisation, flip) and the SkelFormer model."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from actv2.data.windows import (FLIP, WindowDataset, augment, frame_indices, make_window, pick_tracks,
                                sample_weights, sliding_windows)
from actv2.models.skeleton import SkelFormer

WC = {"frames": 16, "fps": 15, "persons": 4, "eval_stride_sec": 0.5}


def person(cx, cy, h, T, P=3, slot=0, pid=1, ids=None, kpts=None, boxes=None, move=0.0):
    """A standing person (box height h, normalised units) in slot `slot` of every frame."""
    kpts = np.zeros((T, P, 17, 3), np.float32) if kpts is None else kpts
    boxes = np.zeros((T, P, 5), np.float32) if boxes is None else boxes
    ids = np.full((T, P), -1, np.int32) if ids is None else ids
    for t in range(T):
        x = cx + move * t
        boxes[t, slot] = [x - h / 4, cy - h / 2, x + h / 4, cy + h / 2, 0.9]
        kpts[t, slot, :, 0] = x + np.linspace(-h / 8, h / 8, 17)
        kpts[t, slot, :, 1] = np.linspace(cy - h / 2, cy + h / 2, 17)
        kpts[t, slot, :, 2] = 0.9
        ids[t, slot] = pid
    return kpts, boxes, ids


def test_frame_indices_grid_and_gaps():
    t = np.concatenate([np.arange(0, 2, 1 / 15), np.arange(5, 6, 1 / 15)]).astype(np.float32)
    fi = frame_indices(t, 0.4, 16, 15)
    assert (fi >= 0).all() and np.allclose(t[fi], 0.4 + np.arange(16) / 15, atol=1e-4)
    fi = frame_indices(t, 1.5, 16, 15)                        # runs into the gap 2..5 s
    assert (fi[:7] >= 0).all() and (fi[9:] == -1).all()
    assert (frame_indices(np.zeros(0, np.float32), 0, 16, 15) == -1).all()


def test_pick_tracks_prefers_large_and_present():
    T = 16
    k, b, i = person(0.3, 0.5, 0.6, T, slot=0, pid=7)
    k, b, i = person(0.8, 0.5, 0.1, T, slot=1, pid=3, ids=i, kpts=k, boxes=b)
    i[8:, 2] = 9                                               # half-present, medium size
    b[8:, 2] = [0.5, 0.3, 0.6, 0.7, 0.9]
    assert pick_tracks(i, b, 2) == [7, 9]
    assert pick_tracks(np.full((T, 3), -1), b, 2) == []


def test_make_window_normalised_and_masked():
    T = 16
    k, b, i = person(0.3, 0.5, 0.5, T, pid=1)
    k, b, i = person(0.7, 0.5, 0.5, T, slot=1, pid=2, ids=i, kpts=k, boxes=b)
    i[:4, 1] = -1                                              # person 2 appears at frame 4
    x, m = make_window(k, b, i, (640, 480), K=4)
    assert x.shape == (4, 16, 17, 5) and m.shape == (4, 16)
    assert m[0].all() and m[1, 4:].all() and not m[1, :4].any() and not m[2:].any()
    assert (x[~m] == 0).all()
    ys = x[0, :, :, 1]
    assert abs((ys.max() - ys.min()) - 1.0) < 1e-3             # body height == 1
    gap = x[1, 5, 0, 0] - x[0, 5, 0, 0]
    assert abs(gap - 0.4 * 640 / (0.5 * 480)) < 1e-3           # pixel distance / body height (aspect kept)
    assert np.allclose(x[0, :, :, 3:], 0)                      # standing still: no velocity
    xe, me = make_window(k, b, np.full_like(i, -1), (640, 480), K=4)
    assert not me.any() and (xe == 0).all()


def test_velocity_and_flip():
    T = 16
    k, b, i = person(0.3, 0.5, 0.5, T, pid=1, move=0.01)
    x, m = make_window(k, b, i, (640, 480), K=2)
    assert (x[0, 1:, :, 3] > 0).all() and (x[0, 0, :, 3] == 0).all()
    xy = np.random.default_rng(0).normal(size=(2, T, 17, 2)).astype(np.float32)
    conf = np.random.default_rng(1).random((2, T, 17)).astype(np.float32)
    f1, c1 = augment(xy, conf, {"flip": 1.0}, np.random.default_rng(0))
    assert np.allclose(f1[:, :, 5, 0], -xy[:, :, 6, 0]) and np.allclose(c1[:, :, FLIP], conf)
    f2, _ = augment(f1, c1, {"flip": 1.0}, np.random.default_rng(0))
    assert np.allclose(f2, xy, atol=1e-6)


def test_model_shapes_empty_and_person_order():
    torch.manual_seed(0)
    model = SkelFormer(3, 16, d=32, depth=2, heads=4, joint_dim=8).eval()
    x = torch.randn(3, 4, 16, 17, 5)
    m = torch.ones(3, 4, 16, dtype=torch.bool)
    m[1, 2:] = False
    m[1, 0, :5] = False
    m[2] = False                                               # empty window
    x = x * m[..., None, None]
    with torch.no_grad():
        out = model(x, m)
        perm = model(x[:, [2, 0, 3, 1]], m[:, [2, 0, 3, 1]])
        x2 = x.clone()
        x2[1, 3] = 99.0                                        # junk in an absent person must not matter
        junk = model(x2, m)
    assert out.shape == (3, 3) and torch.isfinite(out).all()
    assert torch.allclose(out, perm, atol=1e-4) and torch.allclose(out, junk, atol=1e-4)


def test_model_learns_motion_vs_static():
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(64, 2, 16, 17, 5, generator=g) * 0.1
    y = torch.arange(64) % 2
    x[y == 1, :, :, :, 3] += 1.0                               # class 1: moving (vx)
    m = torch.ones(64, 2, 16, dtype=torch.bool)
    model = SkelFormer(2, 16, d=32, depth=1, heads=2, joint_dim=8, dropout=0.0)
    opt = torch.optim.AdamW(model.parameters(), 3e-3)
    for _ in range(40):
        loss = F.cross_entropy(model(x, m), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1


def test_dataset_sampling_and_eval_windows(tmp_path):
    T = 60   # 4 s at 15 fps
    k, b, i = person(0.5, 0.5, 0.5, T, pid=1)
    for vid in ("a", "b"):
        (tmp_path / "ds").mkdir(exist_ok=True)
        np.savez(tmp_path / "ds" / f"{vid}.npz", t=(np.arange(T) / 15).astype(np.float32), kpts=k.astype(np.float16),
                 boxes=b.astype(np.float16), ids=i, range_id=np.zeros(T, np.int16), wh=np.array([640, 480]))
    df = pd.DataFrame({"dataset": ["ds"] * 3, "video_id": ["a", "a", "b"], "label": ["normal", "normal", "fall"],
                       "label_id": [0, 0, 2], "start_sec": [0.0, 2.0, 1.0], "end_sec": [2.0, 3.9, 1.5]})
    w = sample_weights(df, {"class_weights": {}, "dataset_weights": {}})
    assert np.isclose(w[2], 0.5) and np.isclose(w[0] + w[1], 0.5)          # equal share per class
    ds = WindowDataset(df, tmp_path, WC, {"flip": 0.5, "speed": [0.8, 1.25], "noise": 0.01}, seed=0)
    x, m, y = ds[2]
    assert x.shape == (4, 16, 17, 5) and m[0].all() and y == 2
    items = sliding_windows(df, WC)
    assert [r for r, _ in items] == [0, 0, 1, 1, 2]                          # short segment -> one centred window
    assert np.isclose(items[-1][1], (1.0 + 1.5 - 16 / 15) / 2)
    ev = WindowDataset(df, tmp_path, WC, items=items)
    assert len(ev) == 5 and ev[4][1][0].all()


def test_sample_weights_dataset_power():
    df = pd.DataFrame({"label": ["normal"] * 101 + ["fall"], "dataset": ["big"] * 100 + ["room", "room"]})
    w = sample_weights(df, {"dataset_power": 0.5})
    assert np.isclose(w[-1], 0.5)                              # class share stays equal
    assert np.isclose(w[100] / w[:100].sum(), 1 / 10)          # sqrt(1) : sqrt(100)
    w1 = sample_weights(df, {})
    assert np.isclose(w1[100] / w1[:100].sum(), 1 / 100)       # default: by size
