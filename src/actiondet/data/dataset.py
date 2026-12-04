"""PyTorch Dataset: RGB clip (person-union crop) + top-K pose tracks.

Each item:
    video      float32 [3, T, S, S]   ImageNet-normalised RGB
    pose       float32 [T, K, 17, 3]  (x, y) in crop coordinates scaled to [-1, 1], conf in [0, 1]
    pose_mask  bool    [T, K]         person present in that frame
    label      int64
    sample_id  str

Temporal sampling (clip.temporal_sampling):
    "window"  : T frames at a fixed stride (deployment-like; random position in train, centre in eval)
    "uniform" : T frames spread over the whole segment (paper setup; TSN-style jitter in train)
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from actiondet.data.frames import video_frame_dir
from actiondet.data.pose import N_KPT, pose_file
from actiondet.utils.common import resolve

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
# COCO-17 left/right pairs for horizontal flip
FLIP_PERM = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


@lru_cache(maxsize=None)
def _read_meta(path: str) -> dict:
    return json.loads(Path(path).read_text())


def sample_indices(n_avail: int, start: int, end: int, T: int, mode: str, stride: int,
                   train: bool, rng: np.random.Generator, view: tuple[int, int] = (0, 1)) -> np.ndarray:
    """Pick T frame indices inside [start, end) (end exclusive, clipped to n_avail).
    view=(v, V): in eval, the v-th of V evenly spaced temporal views (V=1 -> centre)."""
    end = min(end, n_avail)
    start = min(max(0, start), max(0, end - 1))
    length = max(1, end - start)
    v, V = view
    if mode == "window":
        span = (T - 1) * stride + 1
        if length >= span:
            if train:
                off = rng.integers(0, length - span + 1)
            else:
                off = (length - span) // 2 if V == 1 else int(round(v * (length - span) / (V - 1)))
            idx = start + off + np.arange(T) * stride
        else:  # segment shorter than the window -> spread over what exists
            idx = start + np.linspace(0, length - 1, T)
    elif mode == "uniform":
        seg = length / T
        jitter = rng.random(T) if train else np.full(T, (v + 0.5) / V)
        idx = start + (np.arange(T) + jitter) * seg
    else:
        raise ValueError(f"unknown temporal_sampling {mode}")
    return np.clip(np.floor(idx).astype(int), start, end - 1)


class ClipOps:
    """Clip preprocessing shared by the training Dataset and real-time inference (same crop, same pose encoding)."""

    def __init__(self, clip_cfg: dict):
        cc = clip_cfg
        self.T = int(cc["num_frames"])
        self.S = int(cc["size"])
        self.K = int(cc["max_persons"])
        self.margin = float(cc["crop_margin"])
        self.min_kc = float(cc["min_kpt_conf"])
        self.mode = cc.get("temporal_sampling", "window")
        self.stride = int(cc.get("frame_stride", 2))

    def to_video_tensor(self, clip: np.ndarray) -> torch.Tensor:
        """[T, S, S, 3] RGB float in [0, 1] -> normalised [3, T, S, S]."""
        clip = (clip - MEAN) / STD
        return torch.from_numpy(np.ascontiguousarray(clip.transpose(3, 0, 1, 2), dtype=np.float32))

    def encode_pose(self, kp: np.ndarray, mask: np.ndarray, box: np.ndarray, flip: bool = False) -> np.ndarray:
        """Keypoints of the selected tracks -> crop coordinates in [-1, 1], low-confidence / absent zeroed."""
        kp = kp.copy()
        bw, bh = box[2] - box[0], box[3] - box[1]
        xy = kp[..., :2]
        xy[..., 0] = (xy[..., 0] - box[0]) / bw * 2 - 1
        xy[..., 1] = (xy[..., 1] - box[1]) / bh * 2 - 1
        kp[kp[..., 2] < self.min_kc] = 0.0
        kp[~mask] = 0.0
        if flip:
            kp = kp[:, :, FLIP_PERM]
            kp[..., 0] = np.where(kp[..., 2] > 0, -kp[..., 0], 0.0)
        return kp

    def build_eval_inputs(self, frames_rgb: list[np.ndarray], kpts: np.ndarray, boxes: np.ndarray,
                          tids: np.ndarray) -> dict:
        """Model inputs for T frames (RGB uint8, any size) and their pose arrays [T, P, ...] (no augmentation)."""
        h, w = frames_rgb[0].shape[:2]
        idx = np.arange(len(frames_rgb))
        box = self._union_box(boxes, idx, w / h)
        clip = np.stack([self._crop(f, box) for f in frames_rgb]).astype(np.float32) / 255.0
        kp, mask = self._select_tracks(kpts, boxes, tids, idx)
        return {"video": self.to_video_tensor(clip), "pose": torch.from_numpy(self.encode_pose(kp, mask, box)),
                "pose_mask": torch.from_numpy(mask), "box": box}


    def _union_box(self, boxes: np.ndarray | None, idx: np.ndarray, aspect: float) -> np.ndarray:
        """Union of person boxes over the sampled frames (normalised), squared in pixels, with margin."""
        if boxes is not None:
            b = boxes[idx].reshape(-1, 5)
            b = b[b[:, 4] > 0]
        if boxes is None or len(b) == 0:
            return np.array([0.0, 0.0, 1.0, 1.0], np.float32)
        x1, y1 = b[:, 0].min(), b[:, 1].min()
        x2, y2 = b[:, 2].max(), b[:, 3].max()
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        # work in pixel-proportional units: width units scaled by aspect (= W/H)
        w_px, h_px = (x2 - x1) * aspect, (y2 - y1)
        side = max(w_px, h_px) * (1 + 2 * self.margin)
        side = max(side, 0.25)  # never zoom in beyond 1/4 of frame height
        hw, hh = side / aspect / 2, side / 2
        return np.array([cx - hw, cy - hh, cx + hw, cy + hh], np.float32)

    def _jitter_box(self, box: np.ndarray, rng) -> np.ndarray:
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        w, h = box[2] - box[0], box[3] - box[1]
        s = rng.uniform(0.85, 1.2)
        cx += rng.uniform(-0.1, 0.1) * w
        cy += rng.uniform(-0.1, 0.1) * h
        return np.array([cx - w * s / 2, cy - h * s / 2, cx + w * s / 2, cy + h * s / 2], np.float32)

    def _crop(self, img: np.ndarray, box: np.ndarray) -> np.ndarray:
        """Crop normalised box (may extend outside the image -> zero padding) and resize to S x S."""
        H, W = img.shape[:2]
        x1, y1, x2, y2 = box[0] * W, box[1] * H, box[2] * W, box[3] * H
        sx, sy = self.S / max(x2 - x1, 1e-3), self.S / max(y2 - y1, 1e-3)
        M = np.array([[sx, 0, -x1 * sx], [0, sy, -y1 * sy]], np.float32)
        return cv2.warpAffine(img, M, (self.S, self.S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    def _select_tracks(self, kpts, boxes, tids, idx) -> tuple[np.ndarray, np.ndarray]:
        """Pick top-K tracks by summed (area x conf) over the sampled frames."""
        T = len(idx)
        out = np.zeros((T, self.K, N_KPT, 3), np.float32)
        mask = np.zeros((T, self.K), bool)
        tb, tk, ti = boxes[idx], kpts[idx], tids[idx]
        area = (tb[..., 2] - tb[..., 0]) * (tb[..., 3] - tb[..., 1]) * tb[..., 4]
        valid = tb[..., 4] > 0
        # untracked detections (id -1) get a unique pseudo id per frame slot
        ids = np.where(ti >= 0, ti, -(np.arange(ti.size).reshape(ti.shape) + 1))
        score: dict[int, float] = {}
        for t in range(T):
            for p in np.nonzero(valid[t])[0]:
                score[int(ids[t, p])] = score.get(int(ids[t, p]), 0.0) + float(area[t, p])
        top = sorted(score, key=lambda k: -score[k])[: self.K]
        for slot, tid in enumerate(top):
            for t in range(T):
                hit = np.nonzero(valid[t] & (ids[t] == tid))[0]
                if len(hit):
                    out[t, slot] = tk[t, hit[0]]
                    mask[t, slot] = True
        return out, mask


class ClipDataset(ClipOps, Dataset):
    def __init__(self, cfg: dict, splits: str | list[str], train: bool, manifest: pd.DataFrame | None = None,
                 require_pose: bool = False, view: tuple[int, int] = (0, 1)):
        ClipOps.__init__(self, cfg["clip"])
        self.view = view
        self.cfg = cfg
        self.train = train
        self.require_pose = require_pose
        self.frames_root = resolve(cfg["paths"]["frames"])
        self.pose_root = resolve(cfg["paths"]["pose"])
        if manifest is None:
            manifest = pd.read_csv(resolve(cfg["paths"]["manifests"]) / "all.csv")
        splits = [splits] if isinstance(splits, str) else list(splits)
        self.df = manifest[manifest["split"].isin(splits)].reset_index(drop=True)
        self.classes = list(cfg["classes"])

    def __len__(self) -> int:
        return len(self.df)

    # ------------------------------------------------------------------ helpers
    def _rng(self) -> np.random.Generator:
        # per-worker RNG derived from torch's seed (set by DataLoader + worker_init / generator)
        return np.random.default_rng(torch.initial_seed() % 2**32 + int(torch.randint(0, 2**31, (1,))))

    def _load_pose(self, r) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        f = pose_file(self.pose_root, r.dataset, r.video_id)
        if not f.exists():
            if self.require_pose:
                raise FileNotFoundError(f)
            return None
        z = np.load(f)
        return z["kpts"].astype(np.float32), z["boxes"].astype(np.float32), z["track_ids"]

    # ------------------------------------------------------------------ main
    def __getitem__(self, i: int) -> dict:
        r = self.df.iloc[i]
        rng = self._rng() if self.train else np.random.default_rng(i)
        fdir = video_frame_dir(self.frames_root, r.dataset, r.video_id)
        meta = _read_meta(str(fdir / "meta.json"))
        n, fps = int(meta["n_frames"]), float(meta["out_fps"])
        if n == 0:
            raise RuntimeError(f"no frames for {r.sample_id}")
        start = int(math.floor(r.start_sec * fps)) if r.end_sec > 0 else 0
        end = int(math.ceil(r.end_sec * fps)) if r.end_sec > 0 else n
        idx = sample_indices(n, start, end, self.T, self.mode, self.stride, self.train, rng, self.view)

        pose = self._load_pose(r)
        if pose is not None and len(pose[0]) != n:
            raise RuntimeError(f"pose/frames length mismatch for {r.sample_id}: {len(pose[0])} vs {n}")
        aspect = meta["width"] / meta["height"]
        box = self._union_box(pose[1] if pose else None, idx, aspect)
        if self.train:
            box = self._jitter_box(box, rng)
        flip = self.train and rng.random() < 0.5

        frames = []
        for t in idx:
            img = cv2.imread(str(fdir / f"{t:06d}.jpg"), cv2.IMREAD_COLOR)
            if img is None:
                raise FileNotFoundError(fdir / f"{t:06d}.jpg")
            frames.append(self._crop(img[:, :, ::-1], box))  # BGR -> RGB
        clip = np.stack(frames).astype(np.float32) / 255.0  # [T, S, S, 3]
        if self.train:
            clip = self._photometric(clip, rng)
        if flip:
            clip = clip[:, :, ::-1]
        video = self.to_video_tensor(clip)

        if pose is not None:
            kp, mask = self._select_tracks(*pose, idx)
            kp = self.encode_pose(kp, mask, box, flip)
        else:
            kp = np.zeros((self.T, self.K, N_KPT, 3), np.float32)
            mask = np.zeros((self.T, self.K), bool)

        return {
            "video": video,
            "pose": torch.from_numpy(np.ascontiguousarray(kp, dtype=np.float32)),
            "pose_mask": torch.from_numpy(mask),
            "label": torch.tensor(int(r.label_id), dtype=torch.long),
            "sample_id": r.sample_id,
        }

    @staticmethod
    def _photometric(clip: np.ndarray, rng) -> np.ndarray:
        """CCTV-style augmentation, same params for every frame of the clip."""
        clip = clip * rng.uniform(0.7, 1.3) + rng.uniform(-0.1, 0.1)          # brightness / contrast
        mean = clip.mean(axis=(1, 2, 3), keepdims=True)
        clip = (clip - mean) * rng.uniform(0.7, 1.3) + mean
        if rng.random() < 0.2:                                                  # grayscale (IR / night cams)
            clip = np.repeat(clip.mean(axis=3, keepdims=True), 3, axis=3)
        if rng.random() < 0.3:                                                  # low-resolution degradation
            T, S = clip.shape[0], clip.shape[1]
            small = int(S * rng.uniform(0.3, 0.7))
            clip = np.stack([cv2.resize(cv2.resize(f, (small, small), interpolation=cv2.INTER_AREA), (S, S),
                                        interpolation=cv2.INTER_LINEAR) for f in clip])
        if rng.random() < 0.2:                                                  # sensor noise
            clip = clip + rng.normal(0, 0.03, clip.shape).astype(np.float32)
        return np.clip(clip, 0, 1).astype(np.float32)


def make_balanced_sampler(ds: ClipDataset, seed: int, num_samples: int | None = None) -> WeightedRandomSampler:
    """Inverse-frequency sampling over labels (each class drawn equally often in expectation)."""
    counts = ds.df["label_id"].value_counts()
    w = np.array(ds.df["label_id"].map(lambda c: 1.0 / counts[c]), dtype=np.float64)
    g = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(torch.from_numpy(w), num_samples or len(ds), replacement=True, generator=g)


def class_weights(ds: ClipDataset) -> torch.Tensor:
    """Inverse-frequency loss weights (normalised to mean 1) for classes present in the split."""
    counts = np.bincount(ds.df["label_id"], minlength=len(ds.classes)).astype(np.float64)
    w = np.where(counts > 0, counts.sum() / np.maximum(counts, 1) / len(ds.classes), 0.0)
    return torch.tensor(w / w[w > 0].mean(), dtype=torch.float32)
