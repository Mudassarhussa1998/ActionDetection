"""Extract frames once per video: resample to <= max_fps, resize short side, save JPEGs + meta.json.

    python -m actiondet.data.frames --config configs/data.yaml [--split train,val,test,fp_eval]

Layout: <frames>/<dataset>/<video_id>/000000.jpg ... + meta.json. Resumable: finished videos are skipped.
Pose extraction (pose.py) reuses `keep_mask` so pose frame t == JPEG frame t.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm

from actiondet.utils.common import get_logger, load_config, resolve
from actiondet.utils.video import iter_frames, probe

log = get_logger("frames")


def out_fps_for(src_fps: float, max_fps: float) -> float:
    return float(min(src_fps, max_fps))


def iter_resampled(video_path: str, crop_x: tuple[int, int] | None, src_fps: float, out_fps: float):
    """Stream source frames and keep output frame k at source index round(k * src_fps / out_fps).

    Shared by frame and pose extraction so output index t refers to the same image in both.
    """
    step = src_fps / out_fps
    k = 0
    for i, f in iter_frames(video_path, crop_x):
        if i == int(round(k * step)):
            yield k, f
            k += 1


def resize_short(img: np.ndarray, short: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = short / min(h, w)
    if abs(s - 1) < 1e-3:
        return img
    return cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))),
                      interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)


def video_frame_dir(frames_root: Path, dataset: str, video_id: str) -> Path:
    return frames_root / dataset / video_id


def extract_one(video_path: str, out_dir: str, crop_x: tuple[int, int] | None, short_side: int,
                max_fps: float, jpeg_quality: int) -> tuple[str, int]:
    out = Path(out_dir)
    meta_file = out / "meta.json"
    if meta_file.exists():
        return out_dir, json.loads(meta_file.read_text())["n_frames"]
    out.mkdir(parents=True, exist_ok=True)
    info = probe(video_path)
    out_fps = out_fps_for(info.fps, max_fps)
    k = 0
    h = w = 0
    for k, f in iter_resampled(video_path, crop_x, info.fps, out_fps):
        f = resize_short(f, short_side)
        h, w = f.shape[:2]
        cv2.imwrite(str(out / f"{k:06d}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
    k = k + 1 if h else 0
    meta = {"video_path": str(video_path), "src_fps": info.fps, "out_fps": out_fps,
            "n_frames": k, "width": w, "height": h, "crop_x": list(crop_x) if crop_x else None}
    meta_file.write_text(json.dumps(meta, indent=1))  # written last = completion marker
    return out_dir, k


def unique_videos(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop_duplicates(["dataset", "video_id"])[["dataset", "video_id", "video_path", "crop_x0", "crop_x1"]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--split", default="train,val,test,fp_eval")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    fc = cfg["frames"]
    df = pd.read_csv(resolve(cfg["paths"]["manifests"]) / "all.csv")
    df = df[df["split"].isin(args.split.split(","))]
    vids = unique_videos(df)
    root = resolve(cfg["paths"]["frames"])
    workers = args.workers or int(fc.get("workers", 8))
    log.info("extracting %d videos with %d workers -> %s", len(vids), workers, root)
    failed = []
    with ProcessPoolExecutor(workers) as ex:
        futs = {}
        for r in vids.itertuples():
            crop = (int(r.crop_x0), int(r.crop_x1)) if r.crop_x0 >= 0 else None
            fut = ex.submit(extract_one, str(resolve(r.video_path)), str(video_frame_dir(root, r.dataset, r.video_id)),
                            crop, int(fc["short_side"]), float(fc["max_fps"]), int(fc["jpeg_quality"]))
            futs[fut] = r.video_path
        for fut in tqdm(as_completed(futs), total=len(futs), desc="frames"):
            try:
                _, n = fut.result()
                if n == 0:
                    failed.append(futs[fut])
            except Exception as e:
                log.warning("failed %s: %s", futs[fut], e)
                failed.append(futs[fut])
    if failed:
        log.warning("%d videos failed/empty, e.g. %s", len(failed), failed[:5])
    log.info("done")


if __name__ == "__main__":
    main()
