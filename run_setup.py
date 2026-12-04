"""Step 1: create the V2 environment and check it. Safe to run again (skips what is already installed).

    py -3.11 run_setup.py            (Windows: double-click SETUP.bat)

1. .venv with PyTorch (CUDA build that fits the GPU: cu126 for Pascal cards like the Quadro P4000)
2. requirements.txt + this package (pip install -e .)
3. scripts/check_env.py: GPU, YOLO26-pose speed (n / s / m), shared V1 videos, datasets still to download
Log: logs/setup_<time>.log
"""
from __future__ import annotations

import datetime as dt
import platform
import shutil
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
IS_WIN = platform.system() == "Windows"
VENV = ROOT / ".venv"
PY = VENV / ("Scripts/python.exe" if IS_WIN else "bin/python")
LOG = ROOT / "logs" / f"setup_{dt.datetime.now():%Y%m%d_%H%M%S}.log"


def log(msg: str) -> None:
    line = f"[{dt.datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(cmd: list, check: bool = True) -> int:
    log("$ " + " ".join(map(str, cmd)))
    with subprocess.Popen([str(c) for c in cmd], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace") as p, open(LOG, "a", encoding="utf-8") as lf:
        for line in p.stdout:
            print(line, end="", flush=True)
            lf.write(line)
    if check and p.returncode:
        log(f"FAILED (exit {p.returncode}). Send me {LOG}")
        sys.exit(p.returncode)
    return p.returncode


def torch_index() -> str:
    """cu126 supports Pascal (sm_61); newer builds dropped it. CPU wheels when there is no NVIDIA GPU."""
    if platform.system() == "Darwin":
        return "https://pypi.org/simple"
    if not shutil.which("nvidia-smi"):
        return "https://download.pytorch.org/whl/cpu"
    out = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip().splitlines()
    cc = float(out[0]) if out else 0.0
    return "https://download.pytorch.org/whl/cu126" if cc < 7.5 else "https://download.pytorch.org/whl/cu128"


def main() -> None:
    LOG.parent.mkdir(exist_ok=True)
    log(f"V2 setup | {platform.platform()} | python {platform.python_version()} | {ROOT}")
    if sys.version_info < (3, 10):
        sys.exit("Python 3.10+ needed (use: py -3.11 run_setup.py)")
    if not PY.exists():
        log("creating .venv")
        venv.EnvBuilder(with_pip=True).create(VENV)
    run([PY, "-m", "pip", "install", "-q", "--upgrade", "pip"])
    if run([PY, "-c", "import torch, torchvision"], check=False):
        idx = torch_index()
        log(f"installing PyTorch from {idx}")
        run([PY, "-m", "pip", "install", "torch", "torchvision", "--index-url", idx])
    run([PY, "-m", "pip", "install", "-q", "-r", "requirements.txt"])
    run([PY, "-m", "pip", "install", "-q", "-e", "."])
    run([PY, "scripts/check_env.py"])
    log(f"STEP 1 DONE. Log: {LOG}")


if __name__ == "__main__":
    main()
