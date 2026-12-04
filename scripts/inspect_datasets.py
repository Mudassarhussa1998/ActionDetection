"""Step 2 check: what is inside every dataset folder (videos per sub-folder, label files, video properties).

    .venv\\Scripts\\python.exe scripts\\inspect_datasets.py [--samples 5]
Writes data/raw/_inventory.txt (also printed).
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import cv2

from actv2.utils.common import load_config, resolve

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".mpg", ".mpeg", ".wmv", ".m4v"}
LABEL_EXTS = {".txt", ".csv", ".json", ".xml", ".xlsx", ".mat"}


def root_of(cfg: dict, r: str) -> Path:
    return resolve(cfg["paths"]["shared_raw"]) / r[7:] if r.startswith("shared:") else resolve(cfg["paths"]["raw"]) / r


def probe(p: Path) -> tuple[float, int, int, float]:
    cap = cv2.VideoCapture(str(p))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return fps, w, h, (n / fps if fps else 0.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--depth", type=int, default=3, help="folder depth used to group videos")
    args = ap.parse_args()
    cfg = load_config(resolve(args.config))
    out = []
    for name, d in cfg["datasets"].items():
        root = root_of(cfg, d["root"])
        files = [p for p in root.rglob("*") if p.is_file()] if root.exists() else []
        vids = [p for p in files if p.suffix.lower() in VIDEO_EXTS]
        labels = [p for p in files if p.suffix.lower() in LABEL_EXTS]
        imgs = sum(p.suffix.lower() in {".png", ".jpg", ".jpeg"} for p in files)
        out.append(f"\n=== {name}  ({root})")
        out.append(f"videos {len(vids)} | label files {len(labels)} | images {imgs} | "
                   f"size {sum(p.stat().st_size for p in files) / 2**30:.2f} GB")
        groups = Counter("/".join(p.relative_to(root).parts[:-1][: args.depth]) or "." for p in vids)
        for g, n in sorted(groups.items())[:40]:
            out.append(f"  {n:5d}  {g}")
        if len(groups) > 40:
            out.append(f"  ... {len(groups) - 40} more folders")
        exts = Counter(p.suffix.lower() for p in labels)
        if labels:
            out.append(f"  label files by type: {dict(exts)}; e.g. {labels[0].relative_to(root)}")
            try:
                head = labels[0].read_text(errors="replace").splitlines()[:3]
                out.append("  first lines: " + " | ".join(h[:80] for h in head))
            except OSError:
                pass
        step = max(1, len(vids) // max(1, args.samples))
        for p in vids[::step][: args.samples]:
            fps, w, h, dur = probe(p)
            out.append(f"  sample {p.relative_to(root)}: {w}x{h} {fps:.1f} fps {dur:.1f} s")
    text = "\n".join(out)
    print(text)
    dst = resolve(cfg["paths"]["raw"]) / "_inventory.txt"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
