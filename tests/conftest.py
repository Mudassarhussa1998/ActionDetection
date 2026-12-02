"""Shared synthetic data for tests (tiny fake SURV + UR Fall datasets, no downloads)."""
from __future__ import annotations

import copy
import csv
from pathlib import Path

import cv2
import numpy as np
import pytest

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


@pytest.fixture(scope="session")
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


