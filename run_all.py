"""RUN EVERYTHING with one command (Windows or Linux):

    py -3.11 run_all.py                    # Phase 2 (setup + data) -> Phase 3 (benchmark + train + test)
    py -3.11 run_all.py --ablations        # also train the pose-only and RGB-only baselines afterwards
    py -3.11 run_all.py --skip-data        # data already prepared: go straight to training

Double-click RUN_ALL.bat on Windows does the same as the first line.

Every stage is resumable: if anything stops (error, restart, power cut) just run it again and it continues
where it stopped (downloads, frames, pose and training checkpoints are all kept).

Order:
  1. git pull (if this folder is a git clone)         - get the latest code
  2. run_phase2.py --auto-exclude                     - venv + PyTorch, download data, manifest, frames,
                                                        duplicate check (auto-drops leaked test clips), pose
  3. run_phase3.py (proposed model)                   - env check, speed benchmark, train, final test
  4. (--ablations) pose-only and RGB-only baselines
  5. summary of all test results -> logs/summary.txt
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MAIN = "configs/train_rgb_pose_tiny.yaml"
ABLATIONS = ["configs/train_pose.yaml", "configs/train_rgb_tiny.yaml"]


def say(msg: str) -> None:
    print(f"\n{'=' * 80}\n[{dt.datetime.now():%H:%M:%S}] {msg}\n{'=' * 80}", flush=True)


def run(cmd: list[str], must_pass: bool = True) -> int:
    rc = subprocess.run(cmd, cwd=ROOT).returncode
    if rc != 0 and must_pass:
        say(f"STOPPED: '{' '.join(cmd)}' failed (exit {rc}).\n"
            "Fix the message above, then run run_all.py again - finished work is kept.\n"
            "If unsure, send the newest file in the logs folder.")
        sys.exit(rc)
    return rc


def output_dir(config: str) -> Path:
    import re

    text = (ROOT / config).read_text()
    m = re.search(r"^output_dir:\s*(\S+)", text, re.M)
    if m:
        return ROOT / m.group(1)
    base = re.search(r"^base:\s*(\S+)", text, re.M)
    return output_dir(base.group(1)) if base else ROOT / "runs"


def summary(configs: list[str]) -> None:
    lines = [f"Results summary ({dt.datetime.now():%Y-%m-%d %H:%M})", ""]
    for c in configs:
        f = output_dir(c) / "test_report.json"
        if not f.exists():
            lines.append(f"{c}: no test_report.json yet")
            continue
        r = json.loads(f.read_text())
        t = r.get("test", {})
        lines.append(f"{c}")
        lines.append(f"   test acc {t.get('acc', float('nan')):.4f} | macro-F1 {t.get('macro_f1', float('nan')):.4f}"
                     f" | n={t.get('n')}")
        for k in sorted(k for k in t if k.startswith("recall_")):
            lines.append(f"   {k:<18} {t[k]:.4f}")
        if "fp_eval" in r:
            lines.append(f"   VioPeru false-positive rate {r['fp_eval']['false_positive_rate']:.4f}")
    text = "\n".join(lines)
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs" / "summary.txt").write_text(text + "\n", encoding="utf-8")
    say("SUMMARY (also saved to logs/summary.txt)")
    print(text)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ablations", action="store_true", help="also train pose-only and RGB-only baselines")
    ap.add_argument("--skip-data", action="store_true", help="skip Phase 2 (data already prepared)")
    ap.add_argument("--no-pull", action="store_true", help="don't run git pull first")
    ap.add_argument("--device", default="0", help="GPU index for pose extraction, or cpu")
    args = ap.parse_args()
    py = sys.executable

    if not args.no_pull and (ROOT / ".git").exists() and shutil.which("git"):
        say("Step 1/5: updating code (git pull)")
        if run(["git", "pull", "--ff-only"], must_pass=False) != 0:
            print("git pull failed (local changes or no network?) - continuing with the current code.")

    if not args.skip_data:
        say("Step 2/5: Phase 2 - setup + data pipeline")
        run([py, "run_phase2.py", "--auto-exclude", "--device", args.device])

    say(f"Step 3/5: Phase 3 - train the proposed model ({MAIN})")
    run([py, "run_phase3.py", "--config", MAIN])

    configs = [MAIN]
    if args.ablations:
        for i, c in enumerate(ABLATIONS, 1):
            say(f"Step 4/5: baseline {i}/{len(ABLATIONS)} ({c})")
            run([py, "run_phase3.py", "--config", c, "--steps", "train"], must_pass=False)
            configs.append(c)

    summary(configs)
    say("ALL DONE. Send me logs/summary.txt and the runs/*/metrics.csv files.")


if __name__ == "__main__":
    main()
