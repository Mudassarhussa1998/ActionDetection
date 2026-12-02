"""Render what the model will see for a sample: cropped frames with the selected pose tracks drawn on top.

    python scripts/visualize_sample.py --config configs/data.yaml --split train --index 0 --out sample.jpg
    python scripts/visualize_sample.py --sample-id "urfall/fall-01-cam0#0"
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np

from actiondet.data.dataset import MEAN, STD, ClipDataset
from actiondet.utils.common import load_config

SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15),
            (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4)]
COLORS = [(0, 255, 0), (0, 128, 255), (255, 0, 255), (255, 255, 0)]


def render(item: dict, cols: int = 8) -> np.ndarray:
    v = item["video"].numpy().transpose(1, 2, 3, 0) * STD + MEAN  # [T, S, S, 3] RGB
    v = (np.clip(v, 0, 1) * 255).astype(np.uint8)[..., ::-1].copy()
    pose, mask = item["pose"].numpy(), item["pose_mask"].numpy()
    T, S = v.shape[0], v.shape[1]
    for t in range(T):
        for k in range(pose.shape[1]):
            if not mask[t, k]:
                continue
            pts = (pose[t, k, :, :2] + 1) / 2 * S
            ok = pose[t, k, :, 2] > 0
            c = COLORS[k % len(COLORS)]
            for a, b in SKELETON:
                if ok[a] and ok[b]:
                    cv2.line(v[t], tuple(map(int, pts[a])), tuple(map(int, pts[b])), c, 1, cv2.LINE_AA)
            for j in np.nonzero(ok)[0]:
                cv2.circle(v[t], tuple(map(int, pts[j])), 2, c, -1)
        cv2.putText(v[t], str(t), (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    rows = [np.concatenate(list(v[i:i + cols]), axis=1) for i in range(0, T, cols)]
    return np.concatenate(rows, axis=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--split", default="train")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--sample-id", default=None)
    ap.add_argument("--augment", action="store_true", help="show training augmentation")
    ap.add_argument("--out", default="sample.jpg")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ds = ClipDataset(cfg, ["train", "val", "test", "fp_eval"] if args.sample_id else args.split, train=args.augment)
    i = int(ds.df.index[ds.df.sample_id == args.sample_id][0]) if args.sample_id else args.index % len(ds)
    item = ds[i]
    cv2.imwrite(args.out, render(item))
    print(f"{item['sample_id']}  label={ds.classes[int(item['label'])]}  -> {args.out}")


if __name__ == "__main__":
    main()
