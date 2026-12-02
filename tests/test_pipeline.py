"""End-to-end test of the data pipeline on tiny synthetic videos (no downloads, no GPU)."""
from __future__ import annotations

import copy
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from actiondet.data import frames as frames_mod
from actiondet.data.dataset import ClipDataset, class_weights, make_balanced_sampler, sample_indices
from actiondet.data.manifest import build_manifest, check_no_leakage, write_manifest
from actiondet.data.pose import pose_file
from actiondet.utils.common import load_config

CFG = Path(__file__).resolve().parents[1] / "configs" / "data.yaml"


def write_video(path: Path, n: int, fps: float, w: int, h: int, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    for i in range(n):
        f = base.copy()
        cv2.rectangle(f, (5 + i % (w // 2), 10), (25 + i % (w // 2), 60), (255, 255, 255), -1)
        vw.write(f)
    vw.release()


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("data")
    raw = tmp / "raw"
    # SURV-like: 10 fight + 10 noFight, 2 s at 30 fps
    for i in range(10):
        write_video(raw / "surv" / "fight" / f"fi{i:03d}.mp4", 60, 30, 160, 120, i)
        write_video(raw / "surv" / "noFight" / f"nofi{i:03d}.mp4", 60, 30, 160, 120, 100 + i)
    # UR-Fall-like: depth|RGB side by side 640x240, 5 falls + 5 ADLs, 4 s at 30 fps
    rows = []
    for i in range(1, 6):
        write_video(raw / "urfall" / f"fall-{i:02d}-cam0.mp4", 120, 30, 640, 240, 200 + i)
        write_video(raw / "urfall" / f"adl-{i:02d}-cam0.mp4", 90, 30, 640, 240, 300 + i)
        for fr in range(1, 121):
            lab = -1 if fr < 60 else (0 if fr < 80 else 1)
            rows.append([f"fall-{i:02d}", fr, lab, 0.0])
    with open(raw / "urfall" / "urfall-cam0-falls.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows)

    cfg = load_config(CFG)
    cfg = copy.deepcopy(cfg)
    cfg["paths"] = {k: str(tmp / k) for k in ("frames", "pose", "manifests")}
    for name in cfg["datasets"]:
        cfg["datasets"][name]["enabled"] = False
    cfg["datasets"]["surv"].update(enabled=True, root=str(raw / "surv"))
    cfg["datasets"]["urfall"].update(enabled=True, root=str(raw / "urfall"))
    return cfg, tmp


def test_manifest(env):
    cfg, tmp = env
    df = build_manifest(cfg)
    write_manifest(df, Path(cfg["paths"]["manifests"]))
    assert set(df["split"]) == {"train", "val", "test"}
    assert set(df["label"]) == {"normal", "violence", "fall"}
    check_no_leakage(df)
    fall = df[(df.dataset == "urfall") & (df.label == "fall")]
    assert len(fall) == 5
    # falling frames 60..79 (1-based) at 30 fps with 0.5 s context
    r = fall.iloc[0]
    assert r.start_sec == pytest.approx(59 / 30 - 0.5) and r.end_sec == pytest.approx(79 / 30 + 0.5)
    assert (fall.width == 320).all()
    # both segments of one fall video share a group -> same split
    assert df.groupby("group")["split"].nunique().max() == 1
    # deterministic
    assert build_manifest(cfg)["split"].tolist() == df["split"].tolist()


def test_frames_and_dataset(env):
    cfg, tmp = env
    df = pd.read_csv(Path(cfg["paths"]["manifests"]) / "all.csv")
    root = Path(cfg["paths"]["frames"])
    for r in frames_mod.unique_videos(df).itertuples():
        crop = (int(r.crop_x0), int(r.crop_x1)) if r.crop_x0 >= 0 else None
        frames_mod.extract_one(r.video_path, str(frames_mod.video_frame_dir(root, r.dataset, r.video_id)), crop,
                               64, 15, 90)
    some = frames_mod.video_frame_dir(root, "urfall", "fall-01-cam0")
    meta = json.loads((some / "meta.json").read_text())
    assert meta["n_frames"] == 60 and meta["out_fps"] == 15
    img = cv2.imread(str(some / "000000.jpg"))
    assert img.shape[:2] == (64, 85)  # 320x240 RGB half -> short side 64

    # fake pose for one video: 2 persons, person 7 bigger
    T = meta["n_frames"]
    P = cfg["pose"]["max_persons"]
    kp = np.zeros((T, P, 17, 3), np.float16)
    bx = np.zeros((T, P, 5), np.float16)
    ids = np.full((T, P), -1, np.int32)
    bx[:, 0] = [0.4, 0.2, 0.7, 0.9, 0.9]
    ids[:, 0] = 7
    kp[:, 0, :, :2] = 0.55
    kp[:, 0, :, 2] = 0.9
    kp[:, 0, 5] = [0.45, 0.4, 0.9]  # left shoulder left of centre
    bx[:, 1] = [0.1, 0.5, 0.2, 0.7, 0.8]
    ids[:, 1] = 3
    kp[:, 1, :, :2] = 0.15
    kp[:, 1, :, 2] = 0.8
    pf = pose_file(Path(cfg["paths"]["pose"]), "urfall", "fall-01-cam0")
    pf.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(pf, kpts=kp, boxes=bx, track_ids=ids)

    for split, train in (("train", True), ("val", False), ("test", False)):
        ds = ClipDataset(cfg, split, train=train)
        for i in range(len(ds)):
            item = ds[i]
            assert item["video"].shape == (3, 16, 160, 160)
            assert item["pose"].shape == (16, 4, 17, 3)
            assert item["pose_mask"].shape == (16, 4)
            assert torch.isfinite(item["video"]).all()

    all_ds = ClipDataset(cfg, ["train", "val", "test"], train=False)
    j = all_ds.df.index[all_ds.df.sample_id.str.startswith("urfall/fall-01-cam0")][0]
    it = all_ds[j]
    assert it["pose_mask"][:, :2].all() and not it["pose_mask"][:, 2:].any()
    assert it["pose"][0, 0, 0, 2] > 0.5                     # bigger track (id 7) is slot 0
    assert (it["pose"][..., :2].abs() <= 1.0 + 1e-5).all()  # person keypoints inside the union crop
    # eval is deterministic
    assert torch.equal(all_ds[j]["video"], it["video"])

    tr = ClipDataset(cfg, "train", train=True)
    s = make_balanced_sampler(tr, seed=0, num_samples=3000)
    drawn = tr.df["label_id"].to_numpy()[list(s)]
    freq = np.bincount(drawn, minlength=3) / len(drawn)
    present = np.bincount(tr.df["label_id"], minlength=3) > 0
    assert np.allclose(freq[present], 1 / present.sum(), atol=0.06)
    w = class_weights(tr)
    assert w.shape == (3,) and torch.isfinite(w).all()

    loader = torch.utils.data.DataLoader(tr, batch_size=4, sampler=s, num_workers=0)
    b = next(iter(loader))
    assert b["video"].shape == (4, 3, 16, 160, 160) and b["label"].shape == (4,)


def test_sample_indices():
    rng = np.random.default_rng(0)
    idx = sample_indices(100, 10, 60, 16, "window", 2, False, rng)
    assert len(idx) == 16 and np.all(np.diff(idx) == 2) and idx[0] >= 10 and idx[-1] < 60
    idx = sample_indices(100, 0, 8, 16, "window", 2, True, rng)  # shorter than the window
    assert idx.min() >= 0 and idx.max() <= 7
    idx = sample_indices(75, 0, 75, 16, "uniform", 1, False, rng)
    assert idx[0] < 5 and idx[-1] > 69 and np.all(np.diff(idx) > 0)


def test_resample_alignment(tmp_path):
    p = tmp_path / "v.mp4"
    write_video(p, 75, 25, 64, 48, 0)
    ks = [k for k, _ in frames_mod.iter_resampled(str(p), None, 25.0, 15.0)]
    assert ks == list(range(len(ks))) and len(ks) == 45
