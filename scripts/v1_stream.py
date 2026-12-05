"""Step 6: run V1 (FuseMamba-Pose, as deployed) along the same test videos as V2, for the streaming comparison.
Runs with V1's own environment and code (V1 is only read, never changed):

    I:\\ActionDetection\\.venv\\Scripts\\python.exe -u scripts\\v1_stream.py [--splits test fp_eval]
Same loop as V1's real-time detector in file mode (15 fps, YOLOv8-pose + ByteTrack, 2.1 s window, a decision every
5 frames), but without drawing; logs every decision: p(normal, violence, fall) and V1's two pose gates.
Output: runs/step6/v1_stream_<split>.csv (resumable: one part file per video in runs/step6/v1_parts/).
"""
from __future__ import annotations

import argparse
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import yaml

V2 = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-config", default=str(V2 / "configs/eval.yaml"))
    ap.add_argument("--splits", nargs="+", default=["test", "fp_eval"])
    ap.add_argument("--v1-run", default="runs/rgb_pose_tiny")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--reverse", action="store_true", help="second worker: process the list from the end")
    ap.add_argument("--no-concat", action="store_true", help="do not write the combined csv (second worker)")
    args = ap.parse_args()
    ec = yaml.safe_load(Path(args.eval_config).read_text())
    v1_root = (V2 / ec["v1"]["root"]).resolve()
    sys.path.insert(0, str(v1_root / "src"))
    from actiondet.data.dataset import ClipOps
    from actiondet.data.frames import resize_short
    from actiondet.data.pose import frame_result_to_arrays
    from actiondet.evaluate import load_run
    from actiondet.rules import Rules
    from ultralytics import YOLO

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _, dcfg = load_run(v1_root / args.v1_run, dev)
    model.eval()
    classes = dcfg["classes"]
    ops = ClipOps(dcfg["clip"])
    span = (ops.T - 1) * ops.stride + 1
    fps, short, pc = float(dcfg["frames"]["max_fps"]), int(dcfg["frames"]["short_side"]), dcfg["pose"]
    yolo = YOLO(str(v1_root / pc["model"]) if (v1_root / pc["model"]).exists() else pc["model"])
    every = 5
    out = V2 / ec["out"]
    man = pd.read_csv(V2 / "data/manifests/all.csv")
    man = man[man.dataset.isin(ec["compare_datasets"])]
    for split in args.splits:
        parts = out / "v1_parts" / split
        parts.mkdir(parents=True, exist_ok=True)
        vids = list(man[man.split == split].groupby(["dataset", "video_id"], sort=True))[: args.limit]
        if args.reverse:
            vids = vids[::-1]
        print(f"V1 stream {split}: {len(vids)} videos", flush=True)
        for n, ((ds, vid), segs) in enumerate(vids):
            pf = parts / f"{ds}__{vid}.csv"
            if pf.exists():
                continue
            r0 = segs.iloc[0]
            crop = (int(r0.crop_x0), int(r0.crop_x1)) if r0.crop_x0 >= 0 else None
            t_end = float(segs.end_sec.max()) + 1.0
            cap = cv2.VideoCapture(str(r0.video_path))
            src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            src_fps = src_fps if 1 < src_fps < 240 else 30.0
            rules = Rules(ec["rules"])
            buf = deque(maxlen=span)
            rows, i_src, k = [], -1, 0
            with torch.no_grad():
                while True:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    i_src += 1
                    if i_src != int(round(k * max(1.0, src_fps / fps))):
                        continue
                    t = k / fps
                    if t > t_end:
                        break
                    if crop is not None:
                        frame = frame[:, crop[0]:crop[1]]
                    h, w = frame.shape[:2]
                    rules.c["_frame_wh"] = (w, h)
                    res = yolo.track(frame, persist=k > 0, tracker=pc["tracker"], conf=float(pc["conf"]),
                                     imgsz=int(pc["imgsz"]), device=0 if dev.type == "cuda" else "cpu", verbose=False)[0]
                    kp, bx, ids = frame_result_to_arrays(res, int(pc["max_persons"]), w, h)
                    buf.append((resize_short(frame, short)[:, :, ::-1], kp, bx, ids))
                    s4 = np.array([w, h, w, h, 1], np.float32)
                    kp_px = kp.copy()
                    kp_px[..., :2] *= np.array([w, h], np.float32)
                    rules.update(t, bx * s4, kp_px, ids)
                    if len(buf) == span and k % every == 0:
                        win = list(buf)[:: ops.stride]
                        inp = ops.build_eval_inputs([f[0] for f in win], np.stack([f[1] for f in win]),
                                                    np.stack([f[2] for f in win]), np.stack([f[3] for f in win]))
                        logits = model(video=inp["video"][None].to(dev), pose=inp["pose"][None].to(dev),
                                       pose_mask=inp["pose_mask"][None].to(dev))
                        p = torch.softmax(logits.float(), 1)[0].cpu().numpy()
                        rows.append({"dataset": ds, "video_id": vid, "t": round(t, 3),
                                     "gate_violence": bool(rules.violence_gate([f[2] * s4 for f in buf])),
                                     "gate_fall": bool(rules.fall_gate(t)),
                                     **{f"p_{c}": float(v) for c, v in zip(classes, p)}})
                    k += 1
            cap.release()
            cols = ["dataset", "video_id", "t", "gate_violence", "gate_fall"] + [f"p_{c}" for c in classes]
            pd.DataFrame(rows, columns=cols).to_csv(pf, index=False)
            if (n + 1) % 25 == 0:
                print(f"  {n + 1}/{len(vids)}", flush=True)
        if args.no_concat:
            continue
        allp = [pd.read_csv(f) for f in sorted(parts.glob("*.csv"))]
        pd.concat([a for a in allp if len(a)], ignore_index=True).to_csv(out / f"v1_stream_{split}.csv", index=False)
        print(f"wrote {out / f'v1_stream_{split}.csv'}", flush=True)


if __name__ == "__main__":
    main()
