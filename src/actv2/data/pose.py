"""Step 3b: YOLO26-pose + BoT-SORT tracking on every manifest segment, resampled to `pose.fps`.

    python -m actv2.data.pose [--shard 0/2] [--limit N]

Only the time ranges that the manifest needs are processed (all segments of a video, +1 s margin, merged).
Each range starts a fresh tracker, so ids never jump across gaps. Output per video:
    <pose>/<dataset>/<video_id>.npz
        t       float32 [N]          time (s) of each processed frame in the source video
        kpts    float16 [N, P, 17, 3] x, y normalised to [0, 1] of the (cropped) frame, keypoint confidence
        boxes   float16 [N, P, 5]    x1, y1, x2, y2 normalised, detection confidence
        ids     int32   [N, P]       track id (-1 = empty slot); persons sorted by box area
        range_id int16  [N]          which merged time range a frame belongs to
        wh      int32   [2]          frame width, height (after crop)
Resumable (finished videos are skipped; files are written atomically). `--shard i/n` splits the work.
Crash guard: a video still marked .inprogress when a worker restarts made the decoder crash; it is renamed to
.failed and skipped (run the worker in a restart loop: logs/pose_shard<i>.bat).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from actv2.utils.common import get_logger, load_config, resolve

log = get_logger("pose")
N_KPT = 17


def pose_file(root: Path, dataset: str, video_id: str) -> Path:
    return root / dataset / f"{video_id}.npz"


def merged_ranges(segs: pd.DataFrame, margin: float, duration: float) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for s, e in sorted(zip(segs["start_sec"], segs["end_sec"])):
        s, e = max(0.0, s - margin), min(duration, e + margin)
        if out and s <= out[-1][1] + 0.5:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(a, b) for a, b in out]


def to_arrays(res, P: int, w: int, h: int):
    kp = np.zeros((P, N_KPT, 3), np.float32)
    bx = np.zeros((P, 5), np.float32)
    ids = np.full(P, -1, np.int32)
    if res.boxes is None or len(res.boxes) == 0 or res.keypoints is None:
        return kp, bx, ids
    xyxy = res.boxes.xyxy.cpu().numpy()
    conf = res.boxes.conf.cpu().numpy()
    tid = res.boxes.id.cpu().numpy().astype(np.int32) if res.boxes.id is not None else np.full(len(conf), -1, np.int32)
    k = res.keypoints.data.cpu().numpy()
    order = np.argsort(-(xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1]))[:P]
    n = len(order)
    s = np.array([w, h], np.float32)
    kp[:n, :, :2] = k[order, :, :2] / s
    kp[:n, :, 2] = k[order, :, 2] if k.shape[-1] > 2 else 1.0
    bx[:n, :4] = xyxy[order] / np.concatenate([s, s])
    bx[:n, 4] = conf[order]
    ids[:n] = tid[order]
    np.clip(kp[..., :2], 0, 1, out=kp[..., :2])
    np.clip(bx[:, :4], 0, 1, out=bx[:, :4])
    return kp, bx, ids


def extract_video(model, path: str, ranges, fps_out: float, crop, pc: dict) -> dict:
    cap = cv2.VideoCapture(path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    src_fps = src_fps if 1 < src_fps < 240 else 25.0
    P = int(pc["max_persons"])
    T, K, B, I, R = [], [], [], [], []
    w = h = 0
    try:
        for ri, (a, b) in enumerate(ranges):
            first = int(round(a * src_fps))
            cap.set(cv2.CAP_PROP_POS_FRAMES, first)
            i, next_t, new_track = first, a, True
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                t = i / src_fps
                i += 1
                if t > b:
                    break
                if t + 0.5 / src_fps < next_t:     # resample to fps_out on source timestamps
                    continue
                next_t += 1.0 / fps_out
                if crop is not None:
                    frame = frame[:, crop[0]:crop[1]]
                h, w = frame.shape[:2]
                res = model.track(frame, persist=not new_track, tracker=pc["tracker"], conf=float(pc["conf"]),
                                  imgsz=int(pc["imgsz"]), device=pc["device"], verbose=False)[0]
                new_track = False
                kp, bx, ids = to_arrays(res, P, w, h)
                T.append(t), K.append(kp), B.append(bx), I.append(ids), R.append(ri)
    finally:
        cap.release()
    n = len(T)
    return {"t": np.array(T, np.float32),
            "kpts": np.stack(K).astype(np.float16) if n else np.zeros((0, P, N_KPT, 3), np.float16),
            "boxes": np.stack(B).astype(np.float16) if n else np.zeros((0, P, 5), np.float16),
            "ids": np.stack(I) if n else np.zeros((0, P), np.int32),
            "range_id": np.array(R, np.int16), "wh": np.array([w, h], np.int32)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--shard", default="0/1", help="i/n: process every n-th video starting at i")
    ap.add_argument("--limit", type=int, default=None, help="only the first N videos (smoke test)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    cfg = load_config(resolve(args.config))
    pc = {**cfg["pose"], **({"device": args.device} if args.device is not None else {})}
    root = resolve(cfg["paths"]["pose"])
    df = pd.read_csv(resolve(cfg["paths"]["manifests"]) / "all.csv")
    vids = df.groupby(["dataset", "video_id"], sort=True)
    keys = list(vids.groups)
    i, n = map(int, args.shard.split("/"))
    keys = keys[i::n][: args.limit]
    for k in keys:   # a video that was in progress when a worker died crashed the decoder: skip it from now on
        f = pose_file(root, *k)
        busy = f.with_suffix(".inprogress")
        if busy.exists():
            busy.replace(f.with_suffix(".failed"))
            log.warning("skipping %s/%s: the previous run crashed on it", *k)
    todo = [k for k in keys if not pose_file(root, *k).exists() and not pose_file(root, *k).with_suffix(".failed").exists()]
    log.info("shard %s: %d videos, %d to do (model %s, tracker %s, %s fps)", args.shard, len(keys), len(todo),
             pc["model"], pc["tracker"], pc["fps"])
    from ultralytics import YOLO

    model = YOLO(pc["model"])
    t0, done_sec = time.time(), 0.0
    for j, key in enumerate(todo):
        segs = vids.get_group(key)
        r0 = segs.iloc[0]
        crop = (int(r0.crop_x0), int(r0.crop_x1)) if r0.crop_x0 >= 0 else None
        ranges = merged_ranges(segs, 1.0, float(r0.duration))
        f = pose_file(root, *key)
        f.parent.mkdir(parents=True, exist_ok=True)
        busy = f.with_suffix(".inprogress")
        busy.write_text(str(r0.video_path))
        try:
            out = extract_video(model, r0.video_path if Path(r0.video_path).is_absolute() else str(resolve(r0.video_path)),
                                ranges, float(pc["fps"]), crop, pc)
        except Exception as e:  # noqa: BLE001 (one broken video must not stop the run)
            log.warning("failed %s: %s", r0.video_path, e)
            busy.replace(f.with_suffix(".failed"))
            continue
        tmp = f.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **out)
        tmp.replace(f)
        busy.unlink(missing_ok=True)
        done_sec += sum(b - a for a, b in ranges)
        if (j + 1) % 25 == 0 or j + 1 == len(todo):
            el = time.time() - t0
            log.info("%d/%d videos | %.2f h of video in %.1f min | eta %.0f min", j + 1, len(todo), done_sec / 3600,
                     el / 60, el / (j + 1) * (len(todo) - j - 1) / 60)


if __name__ == "__main__":
    main()
