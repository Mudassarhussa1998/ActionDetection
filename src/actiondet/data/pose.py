"""Pose + tracking extraction with YOLOv8-pose and ByteTrack (ultralytics).

    python -m actiondet.data.pose --config configs/data.yaml [--split ...] [--device 0]

Runs on the ORIGINAL video resolution (better for small/far people) at exactly the frames kept by frames.py,
and stores coordinates normalised to [0, 1] of the (cropped) source frame, so they line up with the JPEGs.

<pose>/<dataset>/<video_id>.npz:
    kpts      float16 [T, P, 17, 3]  (x, y, conf), COCO-17 order, zeros where empty
    boxes     float16 [T, P, 5]      (x1, y1, x2, y2, conf)
    track_ids int32   [T, P]         -1 = empty slot
    persons sorted by box area (largest first), P = pose.max_persons
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from actiondet.data.frames import iter_resampled, out_fps_for, unique_videos, video_frame_dir
from actiondet.utils.common import get_logger, load_config, resolve
from actiondet.utils.video import probe

log = get_logger("pose")
N_KPT = 17


def pose_file(pose_root: Path, dataset: str, video_id: str) -> Path:
    return pose_root / dataset / f"{video_id}.npz"


def frame_result_to_arrays(res, max_persons: int, w: int, h: int):
    """Convert one ultralytics Results object to fixed-size arrays."""
    kp = np.zeros((max_persons, N_KPT, 3), np.float32)
    bx = np.zeros((max_persons, 5), np.float32)
    ids = np.full((max_persons,), -1, np.int32)
    if res.boxes is None or len(res.boxes) == 0 or res.keypoints is None:
        return kp, bx, ids
    xyxy = res.boxes.xyxy.cpu().numpy()
    conf = res.boxes.conf.cpu().numpy()
    tid = res.boxes.id.cpu().numpy().astype(np.int32) if res.boxes.id is not None else np.full(len(conf), -1, np.int32)
    k = res.keypoints.data.cpu().numpy()  # [N, 17, 3] pixels + conf
    area = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
    order = np.argsort(-area)[:max_persons]
    n = len(order)
    scale = np.array([w, h], np.float32)
    kp[:n, :, :2] = k[order, :, :2] / scale
    kp[:n, :, 2] = k[order, :, 2]
    bx[:n, :4] = xyxy[order] / np.concatenate([scale, scale])
    bx[:n, 4] = conf[order]
    ids[:n] = tid[order]
    np.clip(kp[..., :2], 0, 1, out=kp[..., :2])
    np.clip(bx[:, :4], 0, 1, out=bx[:, :4])
    return kp, bx, ids


def extract_video(model, video_path: str, crop_x, out_file: Path, pc: dict, expected_frames: int | None) -> int:
    info = probe(video_path)
    out_fps = out_fps_for(info.fps, float(pc["max_fps"]))
    P = int(pc["max_persons"])
    K, B, I = [], [], []
    for t, frame in iter_resampled(video_path, crop_x, info.fps, out_fps):
        h, w = frame.shape[:2]
        # persist=False on the first frame creates fresh ByteTrack state -> IDs never leak across videos
        kw = {"half": True} if pc.get("half") else {}  # only pass when wanted ('half' is deprecated in new ultralytics)
        res = model.track(frame, persist=t > 0, tracker=pc["tracker"], conf=float(pc["conf"]),
                          imgsz=int(pc["imgsz"]), device=pc["device"], verbose=False, **kw)[0]
        kp, bx, ids = frame_result_to_arrays(res, P, w, h)
        K.append(kp), B.append(bx), I.append(ids)
    T = len(K)
    if expected_frames is not None and T != expected_frames:
        raise RuntimeError(f"pose frames {T} != extracted JPEG frames {expected_frames} for {video_path}")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_file.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,
                        kpts=np.stack(K).astype(np.float16) if T else np.zeros((0, P, N_KPT, 3), np.float16),
                        boxes=np.stack(B).astype(np.float16) if T else np.zeros((0, P, 5), np.float16),
                        track_ids=np.stack(I) if T else np.zeros((0, P), np.int32))
    tmp.replace(out_file)  # atomic: a present .npz is always complete
    return T


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--split", default="train,val,test,fp_eval")
    ap.add_argument("--device", default=None, help="override pose.device, e.g. 0 or cpu")
    ap.add_argument("--shard", default="0/1", help="i/n: process every n-th video starting at i (multi-process)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    pc = {**cfg["pose"], "max_fps": cfg["frames"]["max_fps"]}
    if args.device is not None:
        pc["device"] = args.device

    from ultralytics import YOLO  # imported late so the rest of the package works without it

    model = YOLO(pc["model"])
    df = pd.read_csv(resolve(cfg["paths"]["manifests"]) / "all.csv")
    df = df[df["split"].isin(args.split.split(","))]
    vids = unique_videos(df).reset_index(drop=True)
    si, sn = map(int, args.shard.split("/"))
    vids = vids.iloc[si::sn]
    pose_root, frames_root = resolve(cfg["paths"]["pose"]), resolve(cfg["paths"]["frames"])
    failed = []
    for r in tqdm(list(vids.itertuples()), desc=f"pose {args.shard}"):
        out = pose_file(pose_root, r.dataset, r.video_id)
        if out.exists():
            continue
        meta_f = video_frame_dir(frames_root, r.dataset, r.video_id) / "meta.json"
        expected = json.loads(meta_f.read_text())["n_frames"] if meta_f.exists() else None
        crop = (int(r.crop_x0), int(r.crop_x1)) if r.crop_x0 >= 0 else None
        try:
            extract_video(model, str(resolve(r.video_path)), crop, out, pc, expected)
        except Exception as e:
            log.warning("failed %s: %s", r.video_path, e)
            failed.append(r.video_path)
    if failed:
        log.warning("%d videos failed, e.g. %s", len(failed), failed[:5])
    log.info("done")


if __name__ == "__main__":
    main()
