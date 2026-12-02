"""ONE-FILE RUNNER for the training server (Windows or Linux).

Copy the whole ActionDetection folder to the server, open a terminal IN that folder and run:

    python run_phase2.py

It will:
  1. create .venv and install PyTorch (CUDA build chosen from your GPU) + requirements
  2. check the GPU / environment
  3. download the public datasets (SURV, VioPeru, UR Fall, RLVS if a Kaggle token exists)
  4. build the manifest (train/val/test lists)
  5. extract frames
  6. near-duplicate check (report only, unless --auto-exclude)
  7. pose + tracking on the GPU
  8. render 3 sample images + run the tests

Every step is resumable: if it stops, just run it again. A log is written to logs/.

Options:
    --steps install,check,download,manifest,frames,dedup,pose,samples   (default: all)
    --workers 16          CPU processes for frame extraction (default: CPU cores - 2)
    --device 0            GPU for pose extraction ("cpu" if no GPU)
    --auto-exclude        drop test videos flagged as duplicates without manual review
    --torch-index URL     force a PyTorch wheel index (e.g. https://download.pytorch.org/whl/cu126)
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import platform
import shutil
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
IS_WIN = platform.system() == "Windows"
PY = VENV / ("Scripts/python.exe" if IS_WIN else "bin/python")
ALL_STEPS = ["install", "check", "download", "manifest", "frames", "dedup", "pose", "samples"]
LOG_FILE: Path | None = None


def log(msg: str) -> None:
    line = f"[{dt.datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    if LOG_FILE:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def run(cmd: list[str], check: bool = True) -> int:
    log("$ " + " ".join(str(c) for c in cmd))
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    with subprocess.Popen([str(c) for c in cmd], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace", env=env) as p:
        with open(LOG_FILE, "a", encoding="utf-8") as lf:
            for line in p.stdout:
                print(line, end="", flush=True)
                lf.write(line)
    if check and p.returncode != 0:
        log(f"FAILED (exit {p.returncode}). Fix the error above and run this script again (finished work is kept).")
        sys.exit(p.returncode)
    return p.returncode


def detect_gpu() -> tuple[str, float] | None:
    """(name, compute capability) of GPU 0 via nvidia-smi, or None."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
        name, cc, mem = [x.strip() for x in out[0].split(",")]
        log(f"GPU detected: {name}, compute capability {cc}, {mem}")
        return name, float(cc)
    except Exception as e:
        log(f"nvidia-smi present but query failed: {e}")
        return None


def torch_index(forced: str | None) -> str | None:
    if forced:
        return forced
    gpu = detect_gpu()
    if gpu is None:
        log("No NVIDIA GPU found -> installing CPU PyTorch (pose extraction will be slow).")
        return "https://download.pytorch.org/whl/cpu"
    if gpu[1] < 7.0:
        # Pascal/Maxwell (e.g. Quadro P4000 = 6.1): newest CUDA 12.8+ builds dropped these GPUs
        return "https://download.pytorch.org/whl/cu126"
    return "https://download.pytorch.org/whl/cu128"


def step_install(args) -> None:
    if sys.version_info < (3, 10):
        log(f"Python {sys.version.split()[0]} is too old; install Python 3.10-3.12 and re-run.")
        sys.exit(1)
    if not PY.exists():
        log(f"creating virtual env {VENV}")
        venv.EnvBuilder(with_pip=True).create(VENV)
    run([PY, "-m", "pip", "install", "--upgrade", "pip", "wheel", "setuptools"])
    have_torch = run([PY, "-c", "import torch"], check=False) == 0
    if not have_torch:
        idx = torch_index(args.torch_index)
        log(f"installing PyTorch from {idx}")
        if run([PY, "-m", "pip", "install", "torch", "torchvision", "--index-url", idx], check=False) != 0:
            log("latest torch not available for this index -> trying torch<2.8")
            run([PY, "-m", "pip", "install", "torch<2.8", "torchvision<0.23", "--index-url", idx])
    run([PY, "-m", "pip", "install", "-r", "requirements.txt"])
    run([PY, "-m", "pip", "install", "-e", "."])


_IMPORT_TEST = """
import importlib, sys
bad = []
for m in ("numpy", "pandas", "cv2", "torch", "ultralytics"):
    try:
        importlib.import_module(m)
    except Exception as e:
        bad.append(f"{m}: {e}")
print("\\n".join(bad) if bad else "all libraries load OK")
sys.exit(1 if bad else 0)
"""


def preflight() -> None:
    """Fail early (with a fix) if the OS blocks the installed libraries, e.g. Windows Smart App Control."""
    out = subprocess.run([str(PY), "-c", _IMPORT_TEST], cwd=ROOT, capture_output=True, text=True)
    text = (out.stdout + out.stderr).strip()
    log(text)
    if out.returncode == 0:
        return
    if "Application Control" in text:
        log("""
STOP: Windows is blocking the Python libraries' DLL files ("An Application Control policy has blocked this file").
This is Windows Smart App Control (or a company WDAC policy), not a problem with the code. Fix ONE of:
  A) Personal PC: Windows Security -> App & browser control -> Smart App Control settings -> Off.
     (Note: on most Windows 11 versions it can't be switched back on without resetting Windows.)
  B) Company-managed PC: ask IT to allow Python packages in this folder.
  C) Use WSL2 Ubuntu instead (not affected): see docs/phase2_setup.md, section 1.
Then run this script again; everything already downloaded is kept.""")
    else:
        log("Some libraries failed to import (see above). Re-run with --steps install to repair.")
    sys.exit(1)


def step_check(args) -> None:
    rc = run([PY, "scripts/check_env.py"], check=False)
    if rc != 0 and str(args.device) != "cpu":
        log("check_env reported issues (see above). Data steps can still run; GPU training may not. Continuing.")


def step_download(args) -> None:
    run([PY, "scripts/download.py"], check=False)  # partial success is fine; gated datasets are listed


_MAKE_CFG = """
import yaml, pathlib
root = pathlib.Path('.')
cfg = yaml.safe_load((root / 'configs/data.yaml').read_text())
for name, d in cfg['datasets'].items():
    if d.get('enabled') and not (root / d['root']).exists():
        print(f"dataset '{name}' not found at {d['root']} -> disabled for this run")
        d['enabled'] = False
(root / 'configs/data.server.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
"""


def enabled_config() -> str:
    """Write configs/data.server.yaml with datasets disabled when their folder is missing (runs in the venv)."""
    run([PY, "-c", _MAKE_CFG])
    return "configs/data.server.yaml"


def main() -> None:
    global LOG_FILE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", default=",".join(ALL_STEPS))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    ap.add_argument("--device", default="0")
    ap.add_argument("--auto-exclude", action="store_true")
    ap.add_argument("--torch-index", default=None)
    args = ap.parse_args()

    (ROOT / "logs").mkdir(exist_ok=True)
    LOG_FILE = ROOT / "logs" / f"run_phase2_{dt.datetime.now():%Y%m%d_%H%M%S}.log"
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    bad = set(steps) - set(ALL_STEPS)
    if bad:
        sys.exit(f"unknown steps {bad}; choose from {ALL_STEPS}")
    log(f"ActionDetection Phase 2 runner | {platform.platform()} | python {sys.version.split()[0]} | steps {steps}")

    if "install" in steps:
        step_install(args)
    elif not PY.exists():
        sys.exit("no .venv yet: run with the 'install' step first")
    if "download" in steps:
        step_download(args)  # pure Python, works even when the DLL check below fails
    preflight()
    if "check" in steps:
        step_check(args)

    # the remaining steps run inside the venv's python, with a config that skips missing datasets
    cfg = enabled_config()
    if "manifest" in steps:
        run([PY, "-m", "actiondet.data.manifest", "--config", cfg])
    if "frames" in steps:
        run([PY, "-m", "actiondet.data.frames", "--config", cfg, "--workers", str(args.workers)])
    if "dedup" in steps:
        run([PY, "-m", "actiondet.data.dedup", "--config", cfg] + (["--write-exclude"] if args.auto_exclude else []))
        if args.auto_exclude:
            run([PY, "-m", "actiondet.data.manifest", "--config", cfg])
        else:
            log("REVIEW data/manifests/dedup_pairs.csv. If pairs are real duplicates, run:\n"
                f"    python run_phase2.py --steps dedup,manifest --auto-exclude")
    if "pose" in steps:
        run([PY, "-m", "actiondet.data.pose", "--config", cfg, "--device", str(args.device)])
    if "samples" in steps:
        (ROOT / "logs" / "samples").mkdir(parents=True, exist_ok=True)
        for i in range(3):
            run([PY, "scripts/visualize_sample.py", "--config", cfg, "--split", "train", "--index", str(i * 50),
                 "--out", f"logs/samples/train_{i}.jpg"], check=False)
        run([PY, "-m", "pytest", "-q"], check=False)

    log("ALL DONE. Check data/manifests/stats.txt and logs/samples/*.jpg, then send me the log: " + str(LOG_FILE))


if __name__ == "__main__":
    main()
