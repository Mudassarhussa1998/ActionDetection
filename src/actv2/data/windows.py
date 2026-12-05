"""Step 4a: skeleton windows - the one preprocessing path for training, evaluation and the live detector.

A window is `frames` pose frames on a fixed time grid (`fps`), holding the K main tracked persons:
    x    float32 [K, T, 17, 5]   x, y (scene-centred, in body heights), keypoint conf, vx, vy (per frame, x10)
    mask bool    [K, T]          person k is present in frame t
Coordinates keep the people's positions relative to each other (needed for violence) and the vertical
direction (needed for falls); dividing by the median body height makes them independent of camera distance.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from actv2.data.pose import pose_file

N_KPT = 17
FEAT = 5
FLIP = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15])   # COCO left <-> right
KPT_MIN_CONF = 0.05
VEL_SCALE = 10.0


def frame_indices(t: np.ndarray, start: float, T: int, fps: float, speed: float = 1.0) -> np.ndarray:
    """Nearest stored frame for each point of the time grid; -1 where nothing is close enough (gap / out of range)."""
    target = start + np.arange(T) * speed / fps
    if len(t) == 0:
        return np.full(T, -1, np.int64)
    j = np.searchsorted(t, target).clip(1, max(1, len(t) - 1)) if len(t) > 1 else np.zeros(T, np.int64)
    if len(t) > 1:
        j = np.where(np.abs(t[j - 1] - target) <= np.abs(t[j] - target), j - 1, j)
    ok = np.abs(t[j] - target) <= 1.0 / fps
    return np.where(ok, j, -1)


def pick_tracks(ids: np.ndarray, boxes: np.ndarray, K: int) -> list[int]:
    """The K main persons: present for long and large (presence x sqrt(mean box area))."""
    valid = ids >= 0
    if not valid.any():
        return []
    scores = []
    uniq = np.unique(ids[valid])
    for i in uniq:
        m = ids == i
        b = boxes[m].astype(np.float32)
        area = float(((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])).clip(0).mean())
        scores.append(m.any(1).mean() * np.sqrt(area))
    return [int(uniq[j]) for j in np.argsort(-np.asarray(scores), kind="stable")[:K]]


def make_window(kpts, boxes, ids, wh, K: int, aug: dict | None = None, rng: np.random.Generator | None = None):
    """kpts [T,P,17,3], boxes [T,P,5] (normalised to the frame), ids [T,P] (-1 = empty slot / missing frame)."""
    T = ids.shape[0]
    x = np.zeros((K, T, N_KPT, FEAT), np.float32)
    mask = np.zeros((K, T), bool)
    sel = pick_tracks(ids, boxes, K)
    if not sel:
        return x, mask
    P = np.zeros((K, T, N_KPT, 3), np.float32)
    B = np.zeros((K, T, 4), np.float32)
    for k, i in enumerate(sel):
        ti, si = np.nonzero(ids == i)
        P[k, ti] = kpts[ti, si]
        B[k, ti] = boxes[ti, si, :4]
        mask[k, ti] = True
    pix = np.asarray(wh, np.float32)
    xy = P[..., :2] * pix
    conf = P[..., 2].copy()
    bh = (B[..., 3] - B[..., 1]) * pix[1]
    scale = max(float(np.median(bh[mask])), 1.0)
    centre = ((B[..., :2] + B[..., 2:]) / 2 * pix)[mask].mean(0)
    xy = (xy - centre) / scale
    if aug and rng is not None:
        xy, conf = augment(xy, conf, aug, rng)
    seen = (conf > KPT_MIN_CONF) & mask[..., None]
    xy[~seen] = 0.0
    conf[~seen] = 0.0
    vel = np.zeros_like(xy)
    both = seen[:, 1:] & seen[:, :-1]
    vel[:, 1:][both] = (xy[:, 1:] - xy[:, :-1])[both] * VEL_SCALE
    x[..., :2], x[..., 2], x[..., 3:] = xy, conf, vel
    return x, mask


def augment(xy, conf, a: dict, rng: np.random.Generator):
    if rng.random() < a.get("flip", 0.0):
        xy = xy[:, :, FLIP] * np.array([-1.0, 1.0], np.float32)
        conf = conf[:, :, FLIP]
    s = rng.uniform(*a.get("scale", (1.0, 1.0)))
    r = np.deg2rad(rng.uniform(-1, 1) * a.get("rotate_deg", 0.0))
    R = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]], np.float32) * s
    xy = xy @ R.T
    if a.get("noise", 0.0):
        xy = xy + rng.normal(0, a["noise"], xy.shape).astype(np.float32)
    if a.get("joint_drop", 0.0):
        conf = np.where(rng.random(conf.shape) < a["joint_drop"], 0.0, conf).astype(np.float32)
    return xy.astype(np.float32), conf


def window_from_pose(z: dict, start: float, wc: dict, aug=None, rng=None, speed: float = 1.0):
    fi = frame_indices(z["t"], start, int(wc["frames"]), float(wc["fps"]), speed)
    ok = fi >= 0
    fi = np.where(ok, fi, 0)
    kp = z["kpts"][fi].astype(np.float32)
    bx = z["boxes"][fi].astype(np.float32)
    ids = np.where(ok[:, None], z["ids"][fi], -1)
    return make_window(kp, bx, ids, z["wh"], int(wc["persons"]), aug, rng)


def sliding_windows(df: pd.DataFrame, wc: dict) -> list[tuple[int, float]]:
    """Evaluation windows: every `eval_stride_sec` inside each segment (at least one, centred, for short segments)."""
    win = int(wc["frames"]) / float(wc["fps"])
    stride = float(wc["eval_stride_sec"])
    out = []
    for i, (s, e) in enumerate(zip(df["start_sec"].to_numpy(), df["end_sec"].to_numpy())):
        if e - s <= win:
            out.append((i, max(0.0, (s + e - win) / 2)))
        else:
            out.extend((i, float(st)) for st in np.arange(s, e - win + 1e-6, stride))
    return out


class WindowDataset(Dataset):
    """Training: one random window per segment draw (use with `sample_weights`). Evaluation: pass `items`
    (from `sliding_windows`) for fixed windows. Poses are loaded lazily and kept in memory."""

    def __init__(self, df: pd.DataFrame, pose_root: str | Path, wc: dict, aug: dict | None = None,
                 items: list[tuple[int, float]] | None = None, seed: int = 0):
        self.df = df.reset_index(drop=True)
        self.root = Path(pose_root)
        self.wc, self.aug, self.items = wc, aug, items
        self.rng = np.random.default_rng(seed)
        self.cache: dict[tuple[str, str], dict] = {}
        self.labels = self.df["label_id"].to_numpy()

    def __len__(self) -> int:
        return len(self.items) if self.items is not None else len(self.df)

    def pose(self, ds: str, vid: str) -> dict:
        key = (ds, vid)
        if key not in self.cache:
            with np.load(pose_file(self.root, ds, vid)) as z:
                self.cache[key] = {k: z[k] for k in ("t", "kpts", "boxes", "ids", "wh")}
        return self.cache[key]

    def __getitem__(self, i: int):
        if self.items is not None:
            row_i, start = self.items[i]
            r = self.df.iloc[row_i]
            x, m = window_from_pose(self.pose(r.dataset, r.video_id), start, self.wc)
            return torch.from_numpy(x), torch.from_numpy(m), int(r.label_id)
        r = self.df.iloc[i]
        z = self.pose(r.dataset, r.video_id)
        T, fps = int(self.wc["frames"]), float(self.wc["fps"])
        for _ in range(3):   # an event window should show the person (keep empty windows only for normal)
            speed = self.rng.uniform(*self.aug.get("speed", (1.0, 1.0))) if self.aug else 1.0
            win = T * speed / fps
            lo, hi = float(r.start_sec), float(r.end_sec) - win
            start = self.rng.uniform(lo, hi) if hi > lo else max(0.0, (lo + float(r.end_sec) - win) / 2)
            x, m = window_from_pose(z, start, self.wc, self.aug, self.rng, speed)
            if r.label == "normal" or m.any(0).mean() >= 0.5:
                break
        return torch.from_numpy(x), torch.from_numpy(m), int(r.label_id)


def sample_weights(df: pd.DataFrame, sc: dict) -> np.ndarray:
    """Per-segment draw weights. Every class gets an equal share (x class_weights). Inside a class, dataset d gets a
    share proportional to n_d ** dataset_power (x dataset_weights): power 1 = by size, 0.5 = small datasets (room
    clips) are not drowned by large ones (UBI, HMDB), 0 = every dataset equal."""
    cw = sc.get("class_weights") or {}
    dw = sc.get("dataset_weights") or {}
    a = float(sc.get("dataset_power", 1.0))
    n = df.groupby(["label", "dataset"]).size()
    share = {(l, d): dw.get(d, 1.0) * c ** a for (l, d), c in n.items()}
    tot = {l: sum(v for (l2, _), v in share.items() if l2 == l) for l in n.index.get_level_values(0)}
    w = np.array([cw.get(l, 1.0) * share[(l, d)] / tot[l] / n[(l, d)] for l, d in zip(df["label"], df["dataset"])])
    return w / w.sum()
