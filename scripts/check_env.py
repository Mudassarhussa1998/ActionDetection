"""Step 1 check: GPU + libraries, YOLO26-pose on this machine (speed of n / s / m), and the shared V1 videos.

    .venv\\Scripts\\python.exe scripts\\check_env.py [--models n,s,m] [--device 0]
"""
from __future__ import annotations

import argparse
import platform
import time
from pathlib import Path

import cv2
import numpy as np

from actv2.utils.common import PROJECT_ROOT, load_config, resolve

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".mpg", ".mpeg", ".wmv", ".m4v"}


def dataset_root(cfg: dict, root: str) -> Path:
    if root.startswith("shared:"):
        return resolve(cfg["paths"]["shared_raw"]) / root.split(":", 1)[1]
    return resolve(cfg["paths"]["raw"]) / root


def count_videos(d: Path) -> int:
    return sum(1 for p in d.rglob("*") if p.suffix.lower() in VIDEO_EXTS) if d.exists() else 0


def first_frame(cfg: dict) -> np.ndarray:
    """A real frame with people (from RLVS) for the pose speed test, else a blank image."""
    for name in ("rlvs", "surv", "vioperu"):
        d = dataset_root(cfg, cfg["datasets"][name]["root"])
        for v in sorted(d.rglob("*.mp4"))[:5] if d.exists() else []:
            cap = cv2.VideoCapture(str(v))
            cap.set(cv2.CAP_PROP_POS_FRAMES, 30)
            ok, f = cap.read()
            cap.release()
            if ok:
                return f
    return np.full((480, 640, 3), 128, np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--models", default="n,s,m")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    cfg = load_config(resolve(args.config))

    import torch
    import ultralytics

    print(f"project      {PROJECT_ROOT}")
    print(f"python       {platform.python_version()} | torch {torch.__version__} | ultralytics {ultralytics.__version__}")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"GPU          {p.name} | {p.total_memory / 2**30:.1f} GB | sm_{p.major}{p.minor}")
        device = args.device or 0
    else:
        device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
        print(f"GPU          none -> {device}")

    print("\nDatasets (video files found):")
    missing = []
    for name, d in cfg["datasets"].items():
        root = dataset_root(cfg, d["root"])
        n = count_videos(root)
        where = "shared V1" if d["root"].startswith("shared:") else "new"
        print(f"  {name:10s} {n:6d}  [{where}] {root}")
        if n == 0:
            missing.append(name)

    print("\nYOLO26-pose speed (one real frame, after warm-up):")
    from ultralytics import YOLO

    img = first_frame(cfg)
    for size in args.models.split(","):
        name = f"yolo26{size}-pose.pt"
        m = YOLO(name)
        for _ in range(3):
            m.predict(img, imgsz=int(cfg["pose"]["imgsz"]), device=device, verbose=False)
        t = time.perf_counter()
        for _ in range(10):
            r = m.predict(img, imgsz=int(cfg["pose"]["imgsz"]), device=device, verbose=False)[0]
        ms = (time.perf_counter() - t) / 10 * 1000
        n_p = 0 if r.keypoints is None else len(r.keypoints)
        print(f"  {name:18s} {ms:6.1f} ms/frame ({1000 / ms:5.1f} fps) | persons found: {n_p} | "
              f"keypoints {tuple(r.keypoints.data.shape[1:]) if n_p else '-'}")

    print("\nTO DOWNLOAD (step 2):", ", ".join(missing) if missing else "nothing")
    print("OK")


if __name__ == "__main__":
    main()
