"""ONE-FILE RUNNER for Phase 4 (evaluation + real-time demo). Run after Phase 3 has trained a model.

    py -3.11 run_phase4.py                                   # evaluate + demo on held-out test videos
    py -3.11 run_phase4.py --steps demo --source D:/my_room  # run the detector on your own recordings
    py -3.11 run_phase4.py --steps live --source 0 --show    # webcam (or an rtsp:// URL), q to quit

Steps:
  evaluate  per-dataset results, old-vs-new comparison, zero-false-alarm thresholds -> runs/phase4_report.md
  demo      full detector (pose + model + rules + confirmation) on whole test videos (never trained on):
            normal / violence / fall / look-alike folders -> runs/realtime/ (annotated videos, alerts, summary)
            With --source DIR: your own videos instead. Put them in sub-folders normal/ violence/ fall/
            to get the false-alarm and miss counts.
  live      webcam / RTSP stream (--source)
"""
from __future__ import annotations

import argparse
import datetime as dt
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
IS_WIN = platform.system() == "Windows"
PY = ROOT / ".venv" / ("Scripts/python.exe" if IS_WIN else "bin/python")
RUNS = ["runs/rgb_pose_tiny", "runs/rgb_pose_tiny_v1_noRLVS"]


def log(msg: str) -> None:
    print(f"\n[{dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


def run(cmd: list) -> None:
    log("$ " + " ".join(map(str, cmd)))
    rc = subprocess.run([str(c) for c in cmd], cwd=ROOT).returncode
    if rc != 0:
        sys.exit(f"FAILED (exit {rc})")


def crop_copy(src: Path, dst: Path, x0: int, x1: int) -> None:
    import cv2

    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = None
    while True:
        ok, f = cap.read()
        if not ok:
            break
        f = f[:, x0:x1]
        if w is None:
            w = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (f.shape[1], f.shape[0]))
        w.write(f)
    cap.release()
    if w is not None:
        w.release()


def build_demo_set(per_class: int) -> Path:
    """Copy whole held-out test videos into data/demo/{normal,violence,fall,lookalike}/ (not RLVS: CCTV only)."""
    import pandas as pd

    df = pd.read_csv(ROOT / "data" / "manifests" / "all.csv")
    df = df[df["split"].isin(["test", "fp_eval"]) & (df["dataset"] != "rlvs")]
    vids = df.groupby(["video_path"]).agg(split=("split", "first"), labels=("label", set), ds=("dataset", "first"),
                                          x0=("crop_x0", "first"), x1=("crop_x1", "first"))
    demo = ROOT / "data" / "demo"
    picks = {
        "fall": vids[vids["labels"].map(lambda s: "fall" in s)],
        "violence": vids[(vids["split"] == "test") & vids["labels"].map(lambda s: s == {"violence"})],
        "normal": vids[(vids["split"] == "test") & vids["labels"].map(lambda s: s == {"normal"})],
        "lookalike": vids[vids["split"] == "fp_eval"],
    }
    for folder, part in picks.items():
        part = part.sample(min(per_class, len(part)), random_state=0) if folder != "fall" else part
        for vp in part.index:
            dst = demo / folder / f"{part.loc[vp, 'ds']}_{Path(vp).name}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                continue
            if part.loc[vp, "x0"] >= 0:   # UR Fall: keep only the RGB half of the depth|RGB video
                crop_copy(ROOT / vp, dst.with_suffix(".mp4"), int(part.loc[vp, "x0"]), int(part.loc[vp, "x1"]))
            else:
                shutil.copy2(ROOT / vp, dst)
    log(f"demo videos in {demo}: " + ", ".join(f"{k} {len(list((demo / k).glob('*')))}" for k in picks))
    return demo


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", default="evaluate,demo")
    ap.add_argument("--source", default=None, help="folder / video for demo, webcam index or URL for live")
    ap.add_argument("--per-class", type=int, default=10, help="demo videos per class (CCTV test sets)")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()
    steps = args.steps.split(",")
    if not PY.exists():
        sys.exit("No .venv: run run_phase2.py first.")
    if Path(sys.executable).resolve() != PY.resolve():   # launched with system Python (no pandas/cv2): use the venv
        sys.exit(subprocess.run([str(PY), __file__, *sys.argv[1:]], cwd=ROOT).returncode)
    run([PY, "-m", "pip", "install", "-q", "-e", "."])
    if "evaluate" in steps:
        runs = [r for r in RUNS if (ROOT / r / "best.pt").exists()]
        run([PY, "-m", "actiondet.evaluate", "--runs", *runs])
    if "demo" in steps:
        src = args.source or build_demo_set(args.per_class)
        run([PY, "-m", "actiondet.realtime", "--source", src, *(["--show"] if args.show else [])])
    if "live" in steps:
        run([PY, "-m", "actiondet.realtime", "--source", args.source or "0", "--show"])
    log("DONE. See runs/phase4_report.md and runs/realtime/ (annotated videos, *_alerts.csv, summary.csv).")


if __name__ == "__main__":
    main()
