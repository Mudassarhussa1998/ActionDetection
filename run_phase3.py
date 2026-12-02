"""ONE-FILE RUNNER for Phase 3 (training) on the server. Run Phase 2 (run_phase2.py) first.

    py -3.11 run_phase3.py                                   # benchmark, then train the proposed model, then test
    py -3.11 run_phase3.py --steps benchmark                 # only measure speed / memory on this GPU
    py -3.11 run_phase3.py --config configs/train_rgb_tiny.yaml          # an ablation
    py -3.11 run_phase3.py --set train.batch_size=2 train.accum_steps=8  # override config values

Steps: check -> benchmark -> train -> test. Training resumes automatically from <output_dir>/last.pt,
so if the machine restarts just run the same command again. A log is written to logs/.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
IS_WIN = platform.system() == "Windows"
PY = ROOT / ".venv" / ("Scripts/python.exe" if IS_WIN else "bin/python")
ALL_STEPS = ["check", "benchmark", "train", "test"]
LOG: Path | None = None


def log(msg: str) -> None:
    line = f"[{dt.datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(cmd: list, check: bool = True) -> int:
    log("$ " + " ".join(map(str, cmd)))
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    with subprocess.Popen([str(c) for c in cmd], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace", env=env) as p, \
            open(LOG, "a", encoding="utf-8") as lf:
        for line in p.stdout:
            print(line, end="", flush=True)
            lf.write(line)
    if check and p.returncode != 0:
        log(f"FAILED (exit {p.returncode}). Send me {LOG}. Re-running this command resumes where it stopped.")
        sys.exit(p.returncode)
    return p.returncode


def main() -> None:
    global LOG
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/train_rgb_pose_tiny.yaml")
    ap.add_argument("--steps", default=",".join(ALL_STEPS))
    ap.add_argument("--set", nargs="*", default=[], help="config overrides like train.batch_size=2")
    args = ap.parse_args()
    (ROOT / "logs").mkdir(exist_ok=True)
    LOG = ROOT / "logs" / f"run_phase3_{dt.datetime.now():%Y%m%d_%H%M%S}.log"
    steps = [s for s in args.steps.split(",") if s]
    log(f"Phase 3 runner | {platform.platform()} | config {args.config} | steps {steps} | overrides {args.set}")
    if not PY.exists():
        sys.exit("No .venv found: run `py -3.11 run_phase2.py` first.")
    if not (ROOT / "data" / "manifests" / "all.csv").exists():
        sys.exit("No data/manifests/all.csv: run Phase 2 first (py -3.11 run_phase2.py).")
    run([PY, "-m", "pip", "install", "-q", "-e", "."])  # pick up new code after `git pull`

    if "check" in steps:
        run([PY, "scripts/check_env.py"], check=False)
    if "benchmark" in steps:
        run([PY, "scripts/benchmark.py", "--config", args.config, "--iters", "3", *args.set], check=False)
    if "train" in steps:
        run([PY, "-m", "actiondet.train", "--config", args.config, *args.set])
    elif "test" in steps:
        run([PY, "-m", "actiondet.train", "--config", args.config, "--eval-only", *args.set])
    log(f"DONE. Results: see output_dir in {args.config} (metrics.csv, test_report.json). Log: {LOG}")


if __name__ == "__main__":
    main()
