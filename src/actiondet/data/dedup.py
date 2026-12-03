"""Cross-dataset near-duplicate check between train/val and test (leakage control, as in FuseMamba-VD).

    python -m actiondet.data.dedup --config configs/data.yaml

Hashes `dedup.frames_per_video` frames per video with a 64-bit difference hash (dHash) and flags every
(test, train/val) video pair where at least `min_matching_frames` test frames have a train frame within
`hamming_threshold` bits. Also checks flipped frames. Run after frames.py (uses the extracted JPEGs).

By default only pairs from DIFFERENT datasets are compared (the leakage FuseMamba-VD guards against when
merging datasets). Within one dataset, fixed CCTV cameras make different recordings share the same background,
which a frame hash cannot tell apart from a copy; official splits are trusted there. Add a dataset name to
`dedup.within_datasets` to also check inside it (useful for scraped YouTube sets with seeded splits).

Writes <manifests>/dedup_pairs.csv for review. With --write-exclude, <manifests>/exclude.txt is REWRITTEN with
the TEST side group of every flagged pair; then re-run manifest.py, which drops those groups.
"""
from __future__ import annotations

import argparse
import json

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from actiondet.data.frames import unique_videos, video_frame_dir
from actiondet.utils.common import get_logger, load_config, resolve

log = get_logger("dedup")
_POP8 = np.array([bin(i).count("1") for i in range(256)], np.uint8)


def dhash(img: np.ndarray) -> np.uint64:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    small = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return np.uint64(int("".join("1" if b else "0" for b in bits), 2))


def popcount64(x: np.ndarray) -> np.ndarray:
    return _POP8[x.view(np.uint8).reshape(*x.shape, 8)].sum(-1)


def video_hashes(frame_dir, k: int) -> tuple[np.ndarray, np.ndarray]:
    meta = json.loads((frame_dir / "meta.json").read_text())
    n = meta["n_frames"]
    idx = np.unique(np.linspace(0, n - 1, k).round().astype(int)) if n else []
    h, hf = [], []
    for t in idx:
        img = cv2.imread(str(frame_dir / f"{t:06d}.jpg"))
        if img is None:
            continue
        h.append(dhash(img))
        hf.append(dhash(img[:, ::-1]))
    return np.array(h, np.uint64), np.array(hf, np.uint64)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--write-exclude", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    dc = cfg["dedup"]
    k, thr, min_match = int(dc["frames_per_video"]), int(dc["hamming_threshold"]), int(dc["min_matching_frames"])
    man_dir = resolve(cfg["paths"]["manifests"])
    src = man_dir / "all_unfiltered.csv"
    df = pd.read_csv(src if src.exists() else man_dir / "all.csv")
    within = set(dc.get("within_datasets", []) or [])
    frames_root = resolve(cfg["paths"]["frames"])

    vids = unique_videos(df).merge(df.drop_duplicates(["dataset", "video_id"])[["dataset", "video_id", "split", "group"]])
    H, HF = {}, {}
    for r in tqdm(list(vids.itertuples()), desc="hash"):
        d = video_frame_dir(frames_root, r.dataset, r.video_id)
        if (d / "meta.json").exists():
            H[r.Index], HF[r.Index] = video_hashes(d, k)
    test = vids[vids["split"].isin(["test", "fp_eval"]) & vids.index.isin(H)]
    ref = vids[vids["split"].isin(["train", "val"]) & vids.index.isin(H)]
    if ref.empty or test.empty:
        log.warning("nothing to compare (extract frames first)")
        return
    ref_h = np.concatenate([H[i] for i in ref.index])
    ref_owner = np.concatenate([np.full(len(H[i]), i) for i in ref.index])

    pairs = []
    for ti in tqdm(test.index, desc="compare"):
        best: dict[int, int] = {}
        for th in (H[ti], HF[ti]):
            if len(th) == 0:
                continue
            dist = popcount64(np.bitwise_xor(th[:, None], ref_h[None, :]))  # [k_test, N_ref_frames]
            close = dist <= thr
            for owner in np.unique(ref_owner[close.any(0)]):
                n_match = int(close[:, ref_owner == owner].any(1).sum())
                best[owner] = max(best.get(owner, 0), n_match)
        for owner, n_match in best.items():
            a, b = vids.loc[ti], vids.loc[owner]
            if a.dataset == b.dataset and a.dataset not in within:
                continue
            if n_match >= min_match:
                pairs.append({"test_group": a.group, "test_video": a.video_path, "ref_group": b.group,
                              "ref_video": b.video_path, "ref_split": b.split, "matching_frames": n_match})
    out = pd.DataFrame(pairs)
    out.to_csv(man_dir / "dedup_pairs.csv", index=False)
    log.info("%d suspicious test/train pairs -> %s (review them!)", len(out), man_dir / "dedup_pairs.csv")
    if args.write_exclude:
        excl = man_dir / "exclude.txt"
        groups = sorted(set(out["test_group"])) if len(out) else []
        excl.write_text("# written by dedup.py --write-exclude\n" + "".join(g + "\n" for g in groups))
        log.info("wrote %d test groups to %s; now re-run: python -m actiondet.data.manifest", len(groups), excl)


if __name__ == "__main__":
    main()
