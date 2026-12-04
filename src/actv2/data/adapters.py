"""Dataset adapters: scan a raw dataset folder and emit sample records.

A record is one training/eval sample. It is either a whole video or a time segment of one:
    dataset, video_id, video_path, label, split ("train" | "test" | "fp_eval"),
    group (leakage group; all records of a group land in the same split),
    start_sec, end_sec (-1 = whole video), crop_x0, crop_x1 (-1 = no horizontal crop)

Official splits are kept where they exist. Otherwise a seeded split grouped by source is used.
V1 adapters (rlvs, surv, vioperu, urfall) are kept unchanged so V1 and V2 share the exact same test clips.
New in V2: le2i (rewritten for the real layout), gmdcsa24, caucafall, ubifights, hmdb51.
"""
from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path
from typing import Callable

import numpy as np

from actv2.utils.video import VIDEO_EXTS, list_videos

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


# --------------------------------------------------------------------------- V2 helpers


def video_fps(path: Path, default: float = 25.0) -> float:
    import cv2

    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    cap.release()
    return float(fps) if 1 < fps < 240 else default


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) index runs where mask is True."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.diff(m.astype(np.int8))
    return list(zip(np.nonzero(d == 1)[0].tolist(), np.nonzero(d == -1)[0].tolist()))


def event_segments(mask: np.ndarray, fps: float, merge_gap_sec: float = 1.0, min_sec: float = 0.4) -> list[tuple[float, float]]:
    """Per-frame event mask -> merged (start_sec, end_sec) segments."""
    out: list[list[float]] = []
    for a, b in runs(mask):
        s, e = a / fps, b / fps
        if out and s - out[-1][1] <= merge_gap_sec:
            out[-1][1] = e
        else:
            out.append([s, e])
    return [(s, e) for s, e in out if e - s >= min_sec]


def quiet_segments(events: list[tuple[float, float]], duration: float, margin: float, min_sec: float) -> list[tuple[float, float]]:
    """Time ranges at least `margin` seconds away from every event, at least `min_sec` long."""
    out, t = [], 0.0
    for s, e in sorted(events) + [(duration + margin, duration + margin)]:
        a, b = t, s - margin
        if b - a >= min_sec:
            out.append((a, b))
        t = max(t, e + margin)
    return out


def split_by_key(recs: list[Record], key_of, test_keys: set, val_keys: set = frozenset()) -> list[Record]:
    for r in recs:
        k = key_of(r)
        r["split"] = "test" if k in test_keys else ("val" if k in val_keys else "train")
    return recs


def stratified_test_split(recs: list[Record], test_ratio: float, seed: int) -> list[Record]:
    """Grouped split stratified by the 'worst' label of each group (fall > violence > normal)."""
    rank = {"normal": 0, "violence": 1, "fall": 2}
    gl: dict[str, str] = {}
    for r in recs:
        g = r["group"]
        if g not in gl or rank[r["label"]] > rank[gl[g]]:
            gl[g] = r["label"]
    held = grouped_stratified_split(gl, test_ratio, seed)
    for r in recs:
        r["split"] = "test" if r["group"] in held else "train"
    return recs


# --------------------------------------------------------------------------- V2 fall datasets


@register("le2i")
def le2i(cfg: dict, seed: int) -> list[Record]:
    """Le2i: <scene>/<scene>/Videos/video (N).avi + Annotation(s)_files/video (N).txt
    (line 1 = fall start frame, line 2 = fall end frame, 0/0 = no fall). Scenes without annotation files
    (Lecture room, Office) are skipped. Split by scene: `test_scenes` are held out entirely."""
    root = Path(cfg["root"])
    _require(root, "le2i")
    ctx = float(cfg.get("context_sec", 0.5))
    recs = []
    for vdir in _find_dir(root, "Videos"):
        scene = vdir.parent.name
        adir = next((vdir.parent / n for n in ("Annotation_files", "Annotations_files") if (vdir.parent / n).exists()), None)
        if adir is None:
            continue
        for v in _videos_in(vdir):
            ann = adir / f"{v.stem}.txt"
            if not ann.exists():
                continue
            mp4 = vdir.parent / "Videos_mp4" / f"{v.stem}.mp4"   # converted copy (scripts/convert_le2i.py)
            if mp4.exists():
                v = mp4
            lines = [ln.strip() for ln in ann.read_text(errors="ignore").splitlines() if ln.strip()]
            try:
                start_f, end_f = int(lines[0]), int(lines[1])
            except (IndexError, ValueError):
                continue
            vid = safe_id(scene, v.stem)
            fps = video_fps(v)
            if start_f > 0 and end_f > start_f:
                recs.append(make_record("le2i", vid, v, "fall", "train", group=scene,
                                        start=max(0.0, start_f / fps - ctx), end=end_f / fps + ctx))
                if start_f / fps - ctx >= 1.0:
                    recs.append(make_record("le2i", vid, v, "normal", "train", group=scene,
                                            start=0.0, end=start_f / fps - ctx))
            else:
                recs.append(make_record("le2i", vid, v, "normal", "train", group=scene))
    if not recs:
        raise RuntimeError(f"[le2i] no annotated videos under {root}")
    test = set(cfg.get("test_scenes", ["Coffee_room_02", "Home_02"]))
    return split_by_key(recs, lambda r: r["group"].split("/", 1)[1], test)


_GMD_INTERVAL = re.compile(r"([A-Za-z][^;\[\],]*?)\s*\[\s*([\d.]+)\s*to\s*([\d.]+)\s*\]")


@register("gmdcsa24")
def gmdcsa24(cfg: dict, seed: int) -> list[Record]:
    """GMDCSA-24: Subject N/{ADL,Fall}/NN.mp4 with Subject N/{ADL,Fall}.csv whose 'Classes' column lists
    intervals like 'Falling (SW)[3.4 to 6]; Sitting[0 to 3.4]'. Falling intervals -> fall (+context),
    the part before the fall -> normal, ADL videos -> normal. Split by subject (`test_subjects`)."""
    root = Path(cfg["root"])
    _require(root, "gmdcsa24")
    ctx = float(cfg.get("context_sec", 0.5))
    recs = []
    for sdir in sorted(d for d in root.rglob("Subject *") if d.is_dir()):
        subj = int(re.findall(r"\d+", sdir.name)[0])
        for kind in ("ADL", "Fall"):
            csv_path, vdir = sdir / f"{kind}.csv", sdir / kind
            if not csv_path.exists() or not vdir.exists():
                continue
            for line in csv_path.read_text(errors="ignore").splitlines()[1:]:
                name = line.split(",", 1)[0].strip()
                v = vdir / name
                if not name or not v.exists():
                    continue
                vid = safe_id(f"S{subj}", kind, v.stem)
                ivs = [(lab.strip().lower(), float(a), float(b)) for lab, a, b in _GMD_INTERVAL.findall(line)]
                falls = [(a, b) for lab, a, b in ivs if "fall" in lab]
                if kind == "ADL" or not falls:
                    if kind == "ADL":
                        recs.append(make_record("gmdcsa24", vid, v, "normal", "train", group=f"S{subj}"))
                    continue
                f0, f1 = min(a for a, _ in falls), max(b for _, b in falls)
                recs.append(make_record("gmdcsa24", vid, v, "fall", "train", group=f"S{subj}",
                                        start=max(0.0, f0 - ctx), end=f1 + ctx))
                if f0 - ctx >= 1.0:
                    recs.append(make_record("gmdcsa24", vid, v, "normal", "train", group=f"S{subj}",
                                            start=0.0, end=f0 - ctx))
    if not recs:
        raise RuntimeError(f"[gmdcsa24] no videos under {root}")
    test = {f"S{s}" for s in cfg.get("test_subjects", [4])}
    return split_by_key(recs, lambda r: r["group"].split("/", 1)[1], test)


@register("caucafall")
def caucafall(cfg: dict, seed: int) -> list[Record]:
    """CAUCAFall: Subject.N/<Action>/<video>.avi + one YOLO .txt per frame (class 0 = nofall, 1 = fall).
    Fall actions: frames with class 1 -> fall segment, the part before -> normal. Other actions
    (walk, sit down, kneel, pick up object, hop) -> normal. Split by subject (`test_subjects`)."""
    root = Path(cfg["root"])
    _require(root, "caucafall")
    ctx = float(cfg.get("context_sec", 0.5))
    recs = []
    for adir in sorted(d for d in root.rglob("*") if d.is_dir() and d.parent.name.startswith("Subject.")):
        subj = int(re.findall(r"\d+", adir.parent.name)[0])
        vids = _videos_in(adir)
        if not vids:
            continue
        v = vids[0]
        vid = safe_id(f"S{subj}", adir.name)
        if not adir.name.lower().startswith("fall"):
            recs.append(make_record("caucafall", vid, v, "normal", "train", group=f"S{subj}"))
            continue
        txts = sorted(t for t in adir.glob("*.txt") if t.name != "classes.txt")
        mask = []
        for t in txts:
            first = t.read_text(errors="ignore").split()
            mask.append(bool(first) and first[0] == "1")
        fps = video_fps(v, 20.0)
        ev = event_segments(np.array(mask), fps)
        if not ev:
            continue
        f0, f1 = ev[0][0], ev[-1][1]
        recs.append(make_record("caucafall", vid, v, "fall", "train", group=f"S{subj}",
                                start=max(0.0, f0 - ctx), end=f1 + ctx))
        if f0 - ctx >= 1.0:
            recs.append(make_record("caucafall", vid, v, "normal", "train", group=f"S{subj}", start=0.0, end=f0 - ctx))
    if not recs:
        raise RuntimeError(f"[caucafall] no videos under {root}")
    test = {f"S{s}" for s in cfg.get("test_subjects", [9, 10])}
    return split_by_key(recs, lambda r: r["group"].split("/", 1)[1], test)


# --------------------------------------------------------------------------- V2 violence datasets


@register("ubifights")
def ubifights(cfg: dict, seed: int) -> list[Record]:
    """UBI-Fights: fight/F_*.mp4 with annotation/<name>.csv (one 0/1 per frame), normal/N_*.mp4.
    Fight frames -> violence segments; parts of fight videos >= `margin_sec` away from any fight -> normal
    (hard negatives from the same scene); normal videos -> normal. Seeded grouped 80/20 split."""
    root = Path(cfg["root"])
    _require(root, "ubifights")
    margin = float(cfg.get("margin_sec", 2.0))
    ann_dir = root / "annotation"
    recs = []
    for v in sorted(root.rglob("*.mp4")):
        vid = v.stem
        if vid.startswith("N_"):
            recs.append(make_record("ubifights", vid, v, "normal", "train"))
            continue
        ann = ann_dir / f"{vid}.csv"
        if not vid.startswith("F_") or not ann.exists():
            continue
        vals = [ln.strip() for ln in ann.read_text(errors="ignore").splitlines() if ln.strip()]
        mask = np.array([v_ in ("1", "1.0") for v_ in vals])
        fps = video_fps(v, 30.0)
        ev = event_segments(mask, fps)
        for s_, e_ in ev:
            recs.append(make_record("ubifights", vid, v, "violence", "train", start=s_, end=e_))
        for s_, e_ in quiet_segments(ev, len(mask) / fps, margin, 2.0):
            recs.append(make_record("ubifights", vid, v, "normal", "train", start=s_, end=e_))
    if not recs:
        raise RuntimeError(f"[ubifights] no videos under {root}")
    return stratified_test_split(recs, cfg.get("test_ratio", 0.2), seed)


HMDB_MAP = {
    "normal": ["hug", "shake_hands", "kiss", "sit", "stand", "walk", "talk", "smile", "laugh", "clap", "wave",
               "eat", "drink", "pick", "pour", "turn", "climb_stairs", "chew", "brush_hair"],
    "violence": ["punch", "kick"],
    "fall": ["fall_floor"],
}


@register("hmdb51")
def hmdb51(cfg: dict, seed: int) -> list[Record]:
    """HMDB51 (selected classes, see HMDB_MAP): hard negatives (hug, shake hands, sit...) as normal,
    punch / kick as violence, fall_floor as fall. Clips are grouped by source film (name before the class
    token) so cuts of one film never straddle splits. Seeded grouped 80/20 split."""
    root = Path(cfg["root"])
    _require(root, "hmdb51")
    cls_map = {c: lab for lab, cs in HMDB_MAP.items() for c in cs}
    recs = []
    for cdir in sorted(d for d in root.rglob("*") if d.is_dir() and d.name in cls_map):
        for v in _videos_in(cdir):
            src = v.stem.split(f"_{cdir.name}_")[0]
            recs.append(make_record("hmdb51", safe_id(cdir.name, v.stem), v, cls_map[cdir.name], "train",
                                    group=safe_id(src)))
    if not recs:
        raise RuntimeError(f"[hmdb51] no videos under {root}")
    return stratified_test_split(recs, cfg.get("test_ratio", 0.2), seed)
