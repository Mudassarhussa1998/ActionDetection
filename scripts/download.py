"""Download the datasets that are publicly downloadable; print instructions for the gated ones.

    python scripts/download.py --what surv,vioperu,urfall,rlvs     (default: all automatic ones)

Automatic : SURV (GitHub, MIT), VioPeru (GitHub), UR Fall cam0 (university site), RLVS (Kaggle API, needs
            ~/.kaggle/kaggle.json). Gated / manual: RWF-2000 (request from the authors), Le2i, CCTV-Fights.
Everything goes to data/raw/<name>/. Already-downloaded files are skipped.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
UA = {"User-Agent": "actiondet-dataset-downloader"}

GITHUB = {
    "surv": ("seymanurakti/fight-detection-surv-dataset", "master", "fight-detection-surv-dataset"),
    "vioperu": ("hhuillcen/VioPeru", "main", "VioPeru"),
}
URFALL_BASE = "https://fenix.ur.edu.pl/~mkepski/ds/data/"
URFALL_FILES = ([f"fall-{i:02d}-cam0.mp4" for i in range(1, 31)] + [f"adl-{i:02d}-cam0.mp4" for i in range(1, 41)]
                + ["urfall-cam0-falls.csv"])
RLVS_KAGGLE = "mohamedmustafa/real-life-violence-situations-dataset"

MANUAL = """
Manual / gated datasets (put them under data/raw/ as shown):
  RWF-2000    Videos are not public. Request access from the authors:
              https://github.com/mchengny/RWF2000-Video-Database-for-Violence-Detection
              (or the gated HF copy https://huggingface.co/datasets/SMIIP-lab/RWF-2000 if granted)
              -> data/raw/RWF-2000/{train,val}/{Fight,NonFight}/*.avi
  Le2i        Find an official copy, then -> data/raw/Le2i/<scene>/{Videos,Annotation_files}/
              and set datasets.le2i.enabled: true (layout is checked when the manifest is built)
  CCTV-Fights Request at https://rose1.ntu.edu.sg/dataset/cctvFights/ (adapter added once data arrives)
"""


def fetch(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    tmp.replace(dst)


def safe_extract(zf: zipfile.ZipFile, dest: Path, strip_top: bool = True) -> None:
    dest = dest.resolve()
    for m in zf.infolist():
        parts = Path(m.filename).parts[1:] if strip_top else Path(m.filename).parts
        if not parts or m.is_dir():
            continue
        target = (dest / Path(*parts)).resolve()
        if dest not in target.parents:  # zip-slip guard
            raise RuntimeError(f"unsafe path in archive: {m.filename}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(m) as src, open(target, "wb") as out:
            shutil.copyfileobj(src, out, 1 << 20)


def github_repo(key: str) -> None:
    repo, branch, name = GITHUB[key]
    dest = RAW / name
    if dest.exists() and any(dest.iterdir()):
        print(f"[{key}] already present: {dest}")
        return
    z = RAW / "_downloads" / f"{name}.zip"
    print(f"[{key}] downloading {repo} ...")
    fetch(f"https://codeload.github.com/{repo}/zip/refs/heads/{branch}", z)
    with zipfile.ZipFile(z) as zf:
        safe_extract(zf, dest)
    print(f"[{key}] -> {dest}")


def urfall() -> None:
    dest = RAW / "urfall"
    for i, fn in enumerate(URFALL_FILES, 1):
        print(f"\r[urfall] {i}/{len(URFALL_FILES)} {fn}   ", end="", flush=True)
        fetch(URFALL_BASE + fn, dest / fn)
    print(f"\n[urfall] -> {dest}")


def _kaggle_cmd() -> list[str] | None:
    """kaggle CLI from this venv (it is not on PATH when the venv isn't activated), else from PATH."""
    here = Path(sys.executable).parent
    for name in ("kaggle.exe", "kaggle"):
        if (here / name).exists():
            return [str(here / name)]
    found = shutil.which("kaggle")
    return [found] if found else None


def rlvs() -> None:
    dest = RAW / "RLVS"
    if dest.exists() and any(dest.rglob("*.mp4")):
        print(f"[rlvs] already present: {dest}")
        return
    cmd = _kaggle_cmd()
    token_dir = Path.home() / ".kaggle"
    has_token = (token_dir / "kaggle.json").exists() or (token_dir / "access_token").exists() \
        or bool(os.environ.get("KAGGLE_API_TOKEN") or os.environ.get("KAGGLE_KEY"))
    if cmd is None or not has_token:
        print("[rlvs] needs a Kaggle API token: kaggle.com -> Settings -> API -> Create New Token,\n"
              f"       save the downloaded kaggle.json as {token_dir / 'kaggle.json'} and run again,\n"
              f"       or download manually from https://www.kaggle.com/datasets/{RLVS_KAGGLE} and unzip into {dest}")
        return
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd + ["datasets", "download", "-d", RLVS_KAGGLE, "-p", str(dest), "--unzip"], check=True)
    print(f"[rlvs] -> {dest}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--what", default="surv,vioperu,urfall,rlvs")
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    jobs = {"surv": lambda: github_repo("surv"), "vioperu": lambda: github_repo("vioperu"), "urfall": urfall, "rlvs": rlvs}
    ok = True
    for k in args.what.split(","):
        try:
            jobs[k.strip()]()
        except Exception as e:  # keep going with the others
            ok = False
            print(f"[{k}] FAILED: {e}", file=sys.stderr)
    print(MANUAL)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
