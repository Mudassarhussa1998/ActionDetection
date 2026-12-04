"""Step 2: download the new datasets into data/raw/<name>/ (resumable; a finished dataset gets a .done marker).

    .venv\\Scripts\\python.exe scripts\\download.py --what gmdcsa24,caucafall
    .venv\\Scripts\\python.exe scripts\\download.py --what le2i,hmdb51,ubifights      (Kaggle copies, need token)

Sources
  gmdcsa24   Zenodo (official, v2.1, CC BY 4.0)                          ~1.1 GB zip
  caucafall  Mendeley Data (official, v5, CC BY 4.0)                     ~8.3 GB zip
  le2i       Kaggle tuyenldvn/falldataset-imvia (official site has no files any more)       ~10 GB
  hmdb51     Kaggle kodurujagruthaaditya/hmdb51 (original hmdb51_org .avi; Brown host gone) ~2.1 GB
  ubifights  Kaggle smmohiuddinkhanshiam/ubi-fights (official SOCIA-lab host unreachable) ~8.1 GB
             + frame annotations from Kaggle kathmapriyan/ubi-fights (annotation/*.csv only)
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import requests

from actv2.utils.common import load_config, resolve

HTTP = {
    "gmdcsa24": ("GMDCSA24", "https://zenodo.org/api/records/13354453/files/"
                 "ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-v2.1.zip/content"),
    "caucafall": ("CAUCAFall", "https://data.mendeley.com/public-api/zip/7w7fccy7ky/download/5"),
}
KAGGLE = {
    "le2i": ("Le2i", "tuyenldvn/falldataset-imvia"),
    "hmdb51": ("HMDB51", "kodurujagruthaaditya/hmdb51"),
    "ubifights": ("UBI-Fights", "smmohiuddinkhanshiam/ubi-fights"),
}


def fetch(url: str, dst: Path, tries: int = 20) -> None:
    """Resumable HTTP download (Range requests); the URL is re-requested on every try (signed S3 links expire)."""
    part = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(1, tries + 1):
        have = part.stat().st_size if part.exists() else 0
        try:
            with requests.get(url, headers={"Range": f"bytes={have}-"} if have else {}, stream=True,
                              timeout=60, allow_redirects=True) as r:
                if r.status_code == 416:      # already complete
                    break
                r.raise_for_status()
                if have and r.status_code != 206:
                    have = 0                  # server ignored Range -> restart
                total = have + int(r.headers.get("content-length", 0))
                t0, done = time.time(), have
                with open(part, "ab" if have else "wb") as f:
                    for chunk in r.iter_content(8 << 20):
                        f.write(chunk)
                        done += len(chunk)
                        if time.time() - t0 > 30:
                            print(f"  {dst.name}: {done / 2**30:.2f} / {total / 2**30:.2f} GB", flush=True)
                            t0 = time.time()
                if total and done >= total:
                    break
        except (requests.RequestException, OSError) as e:
            print(f"  retry {attempt}/{tries} after error: {e}", flush=True)
            time.sleep(min(60, 5 * attempt))
    else:
        raise RuntimeError(f"download failed: {url}")
    part.replace(dst)


def extract(zf: Path, dest: Path) -> None:
    print(f"  extracting {zf.name} -> {dest}", flush=True)
    with zipfile.ZipFile(zf) as z:
        z.extractall(dest)


def kaggle_cmd() -> list[str]:
    exe = Path(sys.executable).parent / ("kaggle.exe" if sys.platform == "win32" else "kaggle")
    if exe.exists():
        return [str(exe)]
    found = shutil.which("kaggle")
    if not found:
        sys.exit("kaggle CLI missing: pip install kaggle")
    return [found]


def kaggle_folder(ref: str, prefix: str, dest: Path) -> int:
    """Download only the files under `prefix` from a Kaggle dataset (e.g. UBI-Fights annotation CSVs)."""
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    names, token = [], None
    while True:
        res = api.dataset_list_files(ref, page_token=token, page_size=200)
        names += [f.name for f in res.files if f.name.startswith(prefix)]
        token = getattr(res, "next_page_token", None) or getattr(res, "nextPageToken", None)
        if not token:
            break
    dest.mkdir(parents=True, exist_ok=True)
    for i, n in enumerate(names):
        if not (dest / Path(n).name).exists():
            api.dataset_download_file(ref, n, path=str(dest), quiet=True)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(names)}", flush=True)
    return len(names)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--what", default="gmdcsa24,caucafall,le2i,hmdb51,ubifights")
    ap.add_argument("--keep-zip", action="store_true")
    args = ap.parse_args()
    raw = resolve(load_config(resolve(args.config))["paths"]["raw"])
    dl = raw / "_downloads"
    dl.mkdir(parents=True, exist_ok=True)

    for name in args.what.split(","):
        folder, src = HTTP.get(name) or KAGGLE.get(name) or (None, None)
        if folder is None:
            sys.exit(f"unknown dataset {name}")
        dest = raw / folder
        if name == "ubifights" and (dest / ".done").exists() and not (dest / "annotation" / ".done").exists():
            # the video copy has no frame labels; a second Kaggle copy has them (per-frame 0/1 CSV)
            n = kaggle_folder("kathmapriyan/ubi-fights", "UBI_FIGHTS/annotation/", dest / "annotation")
            (dest / "annotation" / ".done").write_text(f"{n} files from kathmapriyan/ubi-fights\n")
            print(f"[ubifights] {n} annotation files -> {dest / 'annotation'}", flush=True)
        if (dest / ".done").exists():
            print(f"[{name}] already done: {dest}")
            continue
        print(f"[{name}] downloading from {src}", flush=True)
        dest.mkdir(parents=True, exist_ok=True)
        if name in HTTP:
            zf = dl / f"{folder}.zip"
            if not zf.exists():
                fetch(src, zf)
            extract(zf, dest)
            if not args.keep_zip:
                zf.unlink()
        else:
            subprocess.run(kaggle_cmd() + ["datasets", "download", "-d", src, "-p", str(dest), "--unzip"], check=True)
        (dest / ".done").write_text(src + "\n")
        print(f"[{name}] done -> {dest}", flush=True)


if __name__ == "__main__":
    main()
