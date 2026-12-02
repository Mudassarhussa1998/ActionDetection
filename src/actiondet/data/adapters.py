"""Dataset adapters: scan a raw dataset folder and emit sample records.

A record is one training/eval sample. It is either a whole video or a time segment of one:
    dataset, video_id, video_path, label, split ("train" | "test" | "fp_eval"),
    group (leakage group; all records of a group land in the same split),
    start_sec, end_sec (-1 = whole video), crop_x0, crop_x1 (-1 = no horizontal crop)

Official splits are kept where they exist. Otherwise a seeded split grouped by source is used.
"""
from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path
from typing import Callable

import numpy as np

from actiondet.utils.video import VIDEO_EXTS, list_videos

Record = dict

ADAPTERS: dict[str, Callable[[dict, int], list[Record]]] = {}


def register(name: str):
    def deco(fn):
        ADAPTERS[name] = fn
        return fn

    return deco


def safe_id(*parts: str) -> str:
    s = "_".join(parts)
    return re.sub(r"[^A-Za-z0-9._-]+", "-", s).strip("-")


def make_record(dataset, video_id, path, label, split, group=None, start=-1.0, end=-1.0, crop_x=None) -> Record:
    return {
        "dataset": dataset,
        "video_id": video_id,
        "video_path": str(Path(path).resolve()),
        "label": label,
        "split": split,
        "group": f"{dataset}/{group or video_id}",
        "start_sec": float(start),
        "end_sec": float(end),
        "crop_x0": crop_x[0] if crop_x else -1,
        "crop_x1": crop_x[1] if crop_x else -1,
    }


def grouped_stratified_split(group_labels: dict[str, str], test_ratio: float, seed: int) -> set[str]:
    """Return the set of groups assigned to the held-out side, stratified by group label."""
    rng = np.random.default_rng(seed)
    by_label: dict[str, list[str]] = defaultdict(list)
    for g, lab in sorted(group_labels.items()):
        by_label[lab].append(g)
    held = set()
    for lab in sorted(by_label):
        gs = by_label[lab]
        rng.shuffle(gs)
        n = int(round(len(gs) * test_ratio))
        if test_ratio > 0 and len(gs) > 1:
            n = max(1, n)
        held.update(gs[:n])
    return held


def _find_dir(root: Path, name: str) -> list[Path]:
    """Case-insensitive search for directories called `name` under root (root itself included)."""
    name = name.lower()
    out = [p for p in [root, *root.rglob("*")] if p.is_dir() and p.name.lower() == name]
    return sorted(out)


def _videos_in(d: Path) -> list[Path]:
    return sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS)


def _require(root: Path, ds: str) -> None:
    if not root.exists():
        raise FileNotFoundError(f"[{ds}] root not found: {root} (download it or set enabled: false)")


# --------------------------------------------------------------------------- violence datasets


@register("rwf2000")
def rwf2000(cfg: dict, seed: int) -> list[Record]:
    """RWF-2000: train/{Fight,NonFight}, val/{Fight,NonFight}. Official val is used as test."""
    root = Path(cfg["root"])
    _require(root, "rwf2000")
    recs = []
    for split_dir, split in (("train", "train"), ("val", "test")):
        for cls, label in (("Fight", "violence"), ("NonFight", "normal")):
            dirs = [d for d in _find_dir(root, cls) if d.parent.name.lower() == split_dir]
            for d in dirs:
                for v in _videos_in(d):
                    recs.append(make_record("rwf2000", safe_id(split_dir, cls, v.stem), v, label, split))
    if not recs:
        raise RuntimeError(f"[rwf2000] no videos found under {root}; expected train/Fight etc.")
    return recs


def _binary_folder_dataset(name, root, pos_dirs, neg_dirs, test_ratio, seed) -> list[Record]:
    _require(root, name)
    seen = set()  # Kaggle RLVS zip ships the same folders twice; keep first copy per (class, filename)
    recs = []
    for dirnames, label in ((pos_dirs, "violence"), (neg_dirs, "normal")):
        for dn in dirnames:
            for d in _find_dir(root, dn):
                for v in _videos_in(d):
                    key = (label, v.name.lower())
                    if key in seen:
                        continue
                    seen.add(key)
                    recs.append(make_record(name, safe_id(label, v.stem), v, label, "train"))
    if not recs:
        raise RuntimeError(f"[{name}] no videos found under {root}")
    held = grouped_stratified_split({r["group"]: r["label"] for r in recs}, test_ratio, seed)
    for r in recs:
        if r["group"] in held:
            r["split"] = "test"
    return recs


@register("rlvs")
def rlvs(cfg: dict, seed: int) -> list[Record]:
    """RLVS (Kaggle): Violence/, NonViolence/. No official split -> seeded stratified split."""
    return _binary_folder_dataset("rlvs", Path(cfg["root"]), ["Violence"], ["NonViolence"], cfg.get("test_ratio", 0.2), seed)


@register("surv")
def surv(cfg: dict, seed: int) -> list[Record]:
    """Surveillance Camera Fight dataset: fight/, noFight/. No official split."""
    return _binary_folder_dataset("surv", Path(cfg["root"]), ["fight"], ["noFight"], cfg.get("test_ratio", 0.2), seed)


@register("vioperu")
def vioperu(cfg: dict, seed: int) -> list[Record]:
    """VioPeru: train/{Fight,NonFight}, val/{Fight,NonFight} (= test), false_positives_validation/."""
    root = Path(cfg["root"])
    _require(root, "vioperu")
    recs = []
    for split_dir, split in (("train", "train"), ("val", "test")):
        for cls, label in (("Fight", "violence"), ("NonFight", "normal")):
            d = root / split_dir / cls
            if d.exists():
                for v in _videos_in(d):
                    recs.append(make_record("vioperu", safe_id(split_dir, cls, v.stem), v, label, split))
    fp = root / "false_positives_validation"
    if cfg.get("include_false_positive_set", True) and fp.exists():
        for v in _videos_in(fp):
            recs.append(make_record("vioperu", safe_id("fp", v.stem), v, "normal", "fp_eval"))
    if not recs:
        raise RuntimeError(f"[vioperu] no videos found under {root}")
    return recs


# --------------------------------------------------------------------------- fall datasets


def _read_urfall_labels(csv_path: Path) -> dict[str, list[tuple[int, int]]]:
    """urfall-cam0-falls.csv rows: seq, frame(1-based), label(-1 not lying, 0 falling, 1 lying), features..."""
    out: dict[str, list[tuple[int, int]]] = defaultdict(list)
    with open(csv_path, newline="") as f:
        for row in csv.reader(f):
            if len(row) < 3:
                continue
            try:
                out[row[0].strip()].append((int(row[1]), int(float(row[2]))))
            except ValueError:
                continue  # header or malformed line
    return out


@register("urfall")
def urfall(cfg: dict, seed: int) -> list[Record]:
    """UR Fall Detection, cam0. Each mp4 is depth|RGB side by side (640x240) -> keep RGB half x=[320,640).

    Fall videos: the labelled 'falling' frames (+context) become a `fall` segment; the standing part before it
    becomes a `normal` segment if long enough. ADL videos are `normal` as a whole.
    """
    root = Path(cfg["root"])
    _require(root, "urfall")
    ctx = float(cfg.get("context_sec", 0.5))
    min_normal = float(cfg.get("min_normal_sec", 1.0))
    crop = (320, 640)
    fps = 30.0  # UR Fall is recorded at 30 fps (verified on fall-01-cam0.mp4)
    labels_csv = next(iter(root.rglob("urfall-cam0-falls.csv")), None)
    if labels_csv is None:
        raise FileNotFoundError(f"[urfall] urfall-cam0-falls.csv not found under {root}")
    frame_labels = _read_urfall_labels(labels_csv)

    recs = []
    for v in list_videos(root):
        m = re.match(r"(fall|adl)-(\d+)-cam0$", v.stem)
        if not m:
            continue
        kind, seq = m.group(1), m.group(0)[: -len("-cam0")]
        if kind == "adl":
            recs.append(make_record("urfall", v.stem, v, "normal", "train", group=seq, crop_x=crop))
            continue
        falling = [fr for fr, lab in frame_labels.get(seq, []) if lab == 0]
        if not falling:
            continue
        t0, t1 = (min(falling) - 1) / fps, max(falling) / fps
        recs.append(make_record("urfall", v.stem, v, "fall", "train", group=seq,
                                start=max(0.0, t0 - ctx), end=t1 + ctx, crop_x=crop))
        if t0 - ctx >= min_normal:
            recs.append(make_record("urfall", v.stem, v, "normal", "train", group=seq,
                                    start=0.0, end=t0 - ctx, crop_x=crop))
    if not recs:
        raise RuntimeError(f"[urfall] no fall-NN-cam0 / adl-NN-cam0 videos under {root}")
    group_label = {}
    for r in recs:
        group_label[r["group"]] = "fall" if r["label"] == "fall" or group_label.get(r["group"]) == "fall" else r["label"]
    held = grouped_stratified_split(group_label, cfg.get("test_ratio", 0.2), seed)
    for r in recs:
        if r["group"] in held:
            r["split"] = "test"
    return recs


@register("le2i")
def le2i(cfg: dict, seed: int) -> list[Record]:
    """Le2i fall dataset. ASSUMED layout (verify after download):
        <scene>/Videos/video (N).avi
        <scene>/Annotation_files/video (N).txt   line 1 = fall start frame, line 2 = fall end frame (0/0 = no fall)
    Fails loudly if annotations are missing so a wrong assumption cannot silently mislabel data.
    """
    root = Path(cfg["root"])
    _require(root, "le2i")
    ctx = float(cfg.get("context_sec", 0.5))
    recs = []
    for vdir in _find_dir(root, "Videos"):
        scene = vdir.parent.name
        adir = vdir.parent / "Annotation_files"
        if not adir.exists():
            adir = vdir.parent / "Annotations_files"
        for v in _videos_in(vdir):
            ann = adir / f"{v.stem}.txt"
            if not ann.exists():
                raise FileNotFoundError(f"[le2i] missing annotation {ann}; check the dataset layout")
            lines = [ln.strip() for ln in ann.read_text(errors="ignore").splitlines() if ln.strip()]
            start_f, end_f = int(lines[0]), int(lines[1])
            vid = safe_id(scene, v.stem)
            fps = 25.0
            if start_f > 0 and end_f > start_f:
                recs.append(make_record("le2i", vid, v, "fall", "train", group=vid,
                                        start=max(0.0, start_f / fps - ctx), end=end_f / fps + ctx))
                if start_f / fps - ctx >= 1.0:
                    recs.append(make_record("le2i", vid, v, "normal", "train", group=vid,
                                            start=0.0, end=start_f / fps - ctx))
            else:
                recs.append(make_record("le2i", vid, v, "normal", "train", group=vid))
    if not recs:
        raise RuntimeError(f"[le2i] no videos found under {root}")
    group_label = {}
    for r in recs:
        group_label[r["group"]] = "fall" if r["label"] == "fall" or group_label.get(r["group"]) == "fall" else r["label"]
    held = grouped_stratified_split(group_label, cfg.get("test_ratio", 0.2), seed)
    for r in recs:
        if r["group"] in held:
            r["split"] = "test"
    return recs
