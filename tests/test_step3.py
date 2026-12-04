"""Step 3: adapters for the new datasets, manifest (splits, chunking, leakage) and pose extraction (fake YOLO)."""
from __future__ import annotations

import copy
import types
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from actv2.data import adapters as A
from actv2.data.manifest import build_manifest, check_no_leakage, write_manifest
from actv2.utils.common import PROJECT_ROOT, load_config


def vid(path: Path, sec: float, fps: float = 20, w: int = 96, h: int = 72) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(int(sec * fps)):
        f = np.full((h, w, 3), 40, np.uint8)
        cv2.rectangle(f, (10 + i % 40, 10), (30 + i % 40, 60), (255, 255, 255), -1)
        vw.write(f)
    vw.release()
    return path


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    r = tmp_path_factory.mktemp("raw")
    # GMDCSA-24: 4 subjects, 1 ADL + 1 fall video each
    for s in range(1, 5):
        sd = r / "GMDCSA24" / "repo" / f"Subject {s}"
        vid(sd / "ADL" / "01.mp4", 4)
        vid(sd / "Fall" / "01.mp4", 6)
        (sd / "ADL.csv").write_text("File Name,Length,Time,Attire,Description, Classes\n"
                                    "01.mp4,04, Day, Shirt, Sitting on the bed, Sitting[0 to 4]\n")
        (sd / "Fall.csv").write_text("File Name,Length,Time,Attire,Description, Classes\n"
                                     "01.mp4,06, Day, Shirt, Falling from chair, Left side, Falling (SW)[3.4 to 6]; Sitting[0 to 3.4]\n")
    # CAUCAFall: 10 subjects, a fall (frames 60..119 = fall) and a walk
    for s in range(1, 11):
        fd = r / "CAUCAFall" / "Dataset CAUCAFall" / "CAUCAFall" / f"Subject.{s}" / "Fall forward"
        vid(fd / f"FallForwardS{s}.avi", 6)
        for i in range(120):
            (fd / f"cas{100001 + i}.txt").write_text(f"{1 if i >= 60 else 0} 0.5 0.5 0.2 0.4\n")
        (fd / "classes.txt").write_text("nofall\nfall\n")
        vid(fd.parent / "Walk" / f"WalkS{s}.avi", 4)
    # UBI-Fights: fight video with frames 60..149 fighting (30 fps, 10 s), normal videos
    for k in range(12):
        vid(r / "UBI-Fights" / "UBI_FIGHTS" / "fight" / f"F_{k}_0_0_0_0.mp4", 10, fps=30)
        ann = ["1" if 60 <= i < 150 else "0" for i in range(300)]
        (r / "UBI-Fights" / "annotation").mkdir(parents=True, exist_ok=True)
        (r / "UBI-Fights" / "annotation" / f"F_{k}_0_0_0_0.csv").write_text("\n".join(ann))
        vid(r / "UBI-Fights" / "UBI_FIGHTS" / "normal" / f"N_{k}_0_0_1_0.mp4", 3, fps=30)
    # Le2i: two scenes with annotations, one without (skipped)
    for scene in ("Home_01", "Home_02", "Coffee_room_02"):
        base = r / "Le2i" / scene / scene
        vid(base / "Videos" / "video (1).avi", 6, fps=25)
        vid(base / "Videos" / "video (2).avi", 4, fps=25)
        (base / "Annotation_files").mkdir(parents=True, exist_ok=True)
        (base / "Annotation_files" / "video (1).txt").write_text("75\n110\n1,1,0,0,0,0\n")
        (base / "Annotation_files" / "video (2).txt").write_text("0\n0\n")
    vid(r / "Le2i" / "Office" / "Office" / "video (1).avi", 3, fps=25)
    # HMDB51: selected + ignored classes, two clips per source film
    for c in ("hug", "punch", "fall_floor", "cartwheel"):
        for film in range(5):
            for k in range(2):
                vid(r / "HMDB51" / "hmdb51_org" / c / f"Film{film}_{c}_u_nm_np1_fr_med_{k}.avi", 2, fps=30)
    return r


def cfg_for(raw: Path, tmp: Path) -> dict:
    cfg = copy.deepcopy(load_config(PROJECT_ROOT / "configs" / "data.yaml"))
    cfg["paths"] = {"shared_raw": str(raw), "raw": str(raw), "pose": str(tmp / "pose"), "manifests": str(tmp / "man")}
    for name, d in cfg["datasets"].items():
        d["enabled"] = name in ("gmdcsa24", "caucafall", "ubifights", "le2i", "hmdb51")
    return cfg


def test_gmdcsa24_intervals_and_subject_split(raw):
    recs = A.gmdcsa24({"root": str(raw / "GMDCSA24")}, 42)
    falls = [r for r in recs if r["label"] == "fall"]
    assert len(falls) == 4 and all(abs(r["start_sec"] - 2.9) < 1e-6 and r["end_sec"] == 6.5 for r in falls)
    assert {r["split"] for r in recs if r["group"].endswith("S4")} == {"test"}
    assert sum(r["label"] == "normal" for r in recs) == 8   # 4 ADL + 4 pre-fall parts (2.9 s >= 1 s)


def test_caucafall_frame_labels(raw):
    recs = A.caucafall({"root": str(raw / "CAUCAFall")}, 42)
    f = [r for r in recs if r["label"] == "fall"]
    assert len(f) == 10 and all(abs(r["start_sec"] - 2.5) < 1e-6 for r in f)   # frame 60 @ 20 fps - 0.5 s
    assert {r["split"] for r in recs if r["group"].endswith(("S9", "S10"))} == {"test"}


def test_ubifights_segments(raw):
    recs = A.ubifights({"root": str(raw / "UBI-Fights")}, 42)
    v = [r for r in recs if r["label"] == "violence"]
    assert len(v) == 12 and all(r["start_sec"] == 2.0 and r["end_sec"] == 5.0 for r in v)
    hard_neg = [r for r in recs if r["label"] == "normal" and r["video_id"].startswith("F_")]
    assert all(r["start_sec"] >= 7.0 for r in hard_neg) and hard_neg   # >= 2 s after the fight
    assert {r["split"] for r in recs} == {"train", "test"}


def test_le2i_skips_unannotated_and_splits_by_scene(raw):
    recs = A.le2i({"root": str(raw / "Le2i")}, 42)
    assert not any("Office" in r["video_id"] for r in recs)
    assert {r["split"] for r in recs if "Home_02" in r["group"]} == {"test"}
    assert sum(r["label"] == "fall" for r in recs) == 3


def test_hmdb51_mapping_and_film_groups(raw):
    recs = A.hmdb51({"root": str(raw / "HMDB51")}, 42)
    assert {r["label"] for r in recs} == {"normal", "violence", "fall"}
    assert not any("cartwheel" in r["video_id"] for r in recs)
    split_by_group = pd.DataFrame(recs).groupby("group")["split"].nunique()
    assert (split_by_group == 1).all()


def test_manifest_chunks_and_no_leakage(raw, tmp_path):
    cfg = cfg_for(raw, tmp_path)
    cfg["manifest"]["chunk_sec"] = 2
    cfg["manifest"]["max_chunks_per_segment"] = 2
    df = build_manifest(cfg)
    assert ((df["end_sec"] - df["start_sec"]) <= 3.0 + 1e-6).all()   # 1.5 x chunk_sec
    assert set(df["split"]) >= {"train", "val", "test"}
    check_no_leakage(df)
    text = write_manifest(df, Path(cfg["paths"]["manifests"]))
    assert "HOURS" in text and (Path(cfg["paths"]["manifests"]) / "train.csv").exists()


class _T:
    def __init__(self, a):
        self.a = np.asarray(a, np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class _Boxes:
    def __init__(self, n):
        self.xyxy = _T([[10, 10, 40, 60]] * n)
        self.conf = _T([0.9] * n)
        self.id = _T(list(range(1, n + 1)))

    def __len__(self):
        return len(self.conf.a)


class FakeYOLO:
    calls = []

    def __init__(self, *_a, **_k):
        pass

    def track(self, frame, persist, **_k):
        FakeYOLO.calls.append(persist)
        return [types.SimpleNamespace(boxes=_Boxes(2), keypoints=types.SimpleNamespace(data=_T(np.ones((2, 17, 3)) * 20)))]


def test_pose_extraction_ranges_and_resample(raw, tmp_path, monkeypatch):
    import sys

    from actv2.data import pose as P

    cfg = cfg_for(raw, tmp_path)
    for name in cfg["datasets"]:
        cfg["datasets"][name]["enabled"] = name == "ubifights"
    df = build_manifest(cfg)
    write_manifest(df, Path(cfg["paths"]["manifests"]))
    cfg_path = tmp_path / "data.yaml"
    import yaml

    cfg_path.write_text(yaml.safe_dump({k: v for k, v in cfg.items() if not k.startswith("_")}))
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=FakeYOLO))
    monkeypatch.setattr(sys, "argv", ["pose", "--config", str(cfg_path), "--limit", "3", "--device", "cpu"])
    P.main()
    files = sorted((tmp_path / "pose" / "ubifights").glob("*.npz"))
    assert len(files) == 3
    z = np.load(files[0])
    assert z["kpts"].shape[1:] == (20, 17, 3) and z["ids"].shape == z["kpts"].shape[:2]
    dt = np.diff(z["t"][z["range_id"] == 0])
    assert np.allclose(dt.mean(), 1 / 15, atol=0.01)            # resampled 30 -> 15 fps
    assert z["kpts"][..., :2].max() <= 1.0 and tuple(z["wh"]) == (96, 72)
    assert FakeYOLO.calls[0] is False                            # fresh tracker per range
    n_before = len(FakeYOLO.calls)
    P.main()                                                     # resumable: nothing redone
    assert len(FakeYOLO.calls) == n_before
