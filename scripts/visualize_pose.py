"""Step 3c: visual check of the extracted poses. One contact sheet per dataset: for a few random segments,
the middle frame with the saved skeletons, track ids and the segment label drawn on it.

    .venv\\Scripts\\python.exe scripts\\visualize_pose.py [--per-dataset 6]
Writes data/pose/_check/<dataset>.jpg and prints pose statistics (persons found, tracked, keypoint conf).
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np
import pandas as pd

from actv2.data.pose import pose_file
from actv2.utils.common import load_config, resolve

SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14),
            (14, 16), (0, 1), (0, 2), (1, 3), (2, 4)]
COLORS = {"normal": (0, 200, 0), "violence": (0, 0, 255), "fall": (0, 140, 255)}


def draw(frame, kpts, boxes, ids, label):
    h, w = frame.shape[:2]
    col = COLORS.get(label, (255, 255, 255))
    for k, b, i in zip(kpts, boxes, ids):
        if b[4] <= 0:
            continue
        x1, y1, x2, y2 = (b[:4] * [w, h, w, h]).astype(int)
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
        cv2.putText(frame, f"id {i}", (x1, max(12, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
        p = (k[:, :2] * [w, h]).astype(int)
        for a, c in SKELETON:
            if k[a, 2] > 0.3 and k[c, 2] > 0.3:
                cv2.line(frame, tuple(p[a]), tuple(p[c]), (255, 255, 0), 2)
    cv2.rectangle(frame, (0, 0), (w, 22), (0, 0, 0), -1)
    cv2.putText(frame, label.upper(), (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    return frame


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--per-dataset", type=int, default=6)
    args = ap.parse_args()
    cfg = load_config(resolve(args.config))
    root = resolve(cfg["paths"]["pose"])
    out = root / "_check"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(resolve(cfg["paths"]["manifests"]) / "all.csv")
    df = df[[pose_file(root, r.dataset, r.video_id).exists() for r in df.itertuples()]]
    rows = []
    for ds, part in df.groupby("dataset"):
        # one sample per label first, then random
        pick = pd.concat([part[part.label == lab].sample(1, random_state=0) for lab in part.label.unique()])
        pick = pd.concat([pick, part.drop(pick.index).sample(min(len(part) - len(pick), max(0, args.per_dataset - len(pick))),
                                                               random_state=1)])
        tiles = []
        for r in pick.itertuples():
            z = np.load(pose_file(root, r.dataset, r.video_id))
            t = z["t"]
            sel = np.nonzero((t >= r.start_sec) & (t <= r.end_sec))[0]
            if not len(sel):
                continue
            j = sel[len(sel) // 2]
            cap = cv2.VideoCapture(r.video_path)
            cap.set(cv2.CAP_PROP_POS_MSEC, float(t[j]) * 1000)
            ok, frame = cap.read()
            cap.release()
            if not ok:
                continue
            if r.crop_x0 >= 0:
                frame = frame[:, int(r.crop_x0):int(r.crop_x1)]
            tile = draw(frame, z["kpts"][j].astype(np.float32), z["boxes"][j].astype(np.float32), z["ids"][j], r.label)
            tiles.append(cv2.resize(tile, (320, int(320 * tile.shape[0] / tile.shape[1]))))
            seg = (t >= r.start_sec) & (t <= r.end_sec)
            present = z["boxes"][seg][..., 4] > 0
            kc = z["kpts"][seg][..., 2].astype(np.float32)[present]
            rows.append({"dataset": ds, "label": r.label, "frames": int(seg.sum()),
                         "frames_with_person": float(present.any(1).mean()) if seg.any() else 0.0,
                         "tracked": float((z["ids"][seg][present] >= 0).mean()) if present.any() else 0.0,
                         "kpt_conf": float(kc.mean()) if kc.size else 0.0})
        if tiles:
            H = max(t.shape[0] for t in tiles)
            tiles = [cv2.copyMakeBorder(t, 0, H - t.shape[0], 0, 2, cv2.BORDER_CONSTANT) for t in tiles]
            grid = [np.hstack(tiles[i:i + 3] + [np.zeros_like(tiles[0])] * (3 - len(tiles[i:i + 3])))
                    for i in range(0, len(tiles), 3)]
            cv2.imwrite(str(out / f"{ds}.jpg"), np.vstack(grid))
    stats = pd.DataFrame(rows).groupby(["dataset", "label"]).mean(numeric_only=True).round(2)
    print(stats.to_string())
    print(f"\ncontact sheets: {out}")


if __name__ == "__main__":
    main()
