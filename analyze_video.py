"""ActionDetection V2: pick a video -> SkelFormer detector -> watch the result.

    Windows: double-click ANALYZE_VIDEO.bat        Mac: double-click analyze_video.command
    or:      python analyze_video.py [video]       (no argument -> file dialog)
    Live laptop camera: CAMERA.bat / camera.command  (= python analyze_video.py --camera [index])

Shows a live window while it works (press q to stop early), then a summary of the alerts, and opens the
annotated video. Outputs go to runs/analyzed/<video name>_annotated.mp4 and <video name>_alerts.csv.
"""
from __future__ import annotations

import csv
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
IS_WIN = platform.system() == "Windows"
IS_MAC = platform.system() == "Darwin"
_BIN = "Scripts/python.exe" if IS_WIN else "bin/python"
# V2 venv; on the Mac the V1 venv has every package V2 needs (torch, ultralytics), so it is used as a fallback
PY = next((p for p in (ROOT / ".venv" / _BIN, ROOT.parent / "ActionDetection" / ".venv" / _BIN) if p.exists()),
          ROOT / ".venv" / _BIN)
ENV = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
OUT = ROOT / "runs" / "analyzed"
VIDEO_TYPES = ("*.mp4", "*.avi", "*.mov", "*.mkv", "*.mpg", "*.mpeg", "*.wmv", "*.m4v")
NAMES = {"violence": "VIOLENCE / FIGHT", "fall": "FALL", "running": "RUNNING", "loitering": "LOITERING"}


def pick_video() -> str | None:
    if IS_MAC:  # native dialog (Homebrew Python often has no Tk)
        r = subprocess.run(["osascript", "-e", 'POSIX path of (choose file with prompt "Choose a video to analyze" '
                            'of type {"public.movie"})'], capture_output=True, text=True)
        return r.stdout.strip() or None
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        path = filedialog.askopenfilename(title="Choose a video to analyze",
                                          filetypes=[("Videos", " ".join(VIDEO_TYPES)), ("All files", "*.*")])
        root.destroy()
        return path or None
    except Exception:
        p = input("Video file path: ").strip().strip('"')
        return p or None


def message(title: str, text: str) -> None:
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}\n{text}\n")
    try:
        if IS_MAC:
            safe = text.replace("\\", "\\\\").replace('"', '\\"')
            subprocess.run(["osascript", "-e", f'display dialog "{safe}" with title "{title}" buttons {{"OK"}}'],
                           capture_output=True)
        else:
            import tkinter as tk
            from tkinter import messagebox

            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            messagebox.showinfo(title, text)
            root.destroy()
    except Exception:
        pass


def open_file(path: Path) -> None:
    try:
        if IS_WIN:
            os.startfile(path)  # noqa: S606 (default video player)
        elif IS_MAC:
            subprocess.run(["open", str(path)])
        else:
            subprocess.run(["xdg-open", str(path)])
    except Exception as e:
        print(f"open {path} yourself ({e})")


def summarize(alerts_csv: Path) -> str:
    rows = list(csv.DictReader(open(alerts_csv))) if alerts_csv.exists() else []
    if not rows:
        return "No alerts: the video looks NORMAL."
    lines = [f"{len(rows)} alert(s):", ""]
    for r in rows:
        t = float(r["time_sec"])
        score = f"  (confidence {float(r['score']):.0%})" if r.get("score") else ""
        lines.append(f"  {int(t // 60):02d}:{t % 60:04.1f}  {NAMES.get(r['event'], r['event'].upper())}{score}")
    return "\n".join(lines)


def main() -> None:
    if not PY.exists():
        sys.exit("No .venv found: run SETUP.bat first.")
    if Path(sys.executable).resolve() != PY.resolve():   # always run inside the project venv
        sys.exit(subprocess.run([str(PY), __file__, *sys.argv[1:]], cwd=ROOT, env=ENV).returncode)
    if not (ROOT / "runs" / "skelformer_w32" / "best.pt").exists():
        sys.exit("No trained model at runs/skelformer_w32/best.pt")

    if len(sys.argv) > 1 and sys.argv[1] == "--camera":     # live laptop camera (CAMERA.bat / camera.command)
        cam = sys.argv[2] if len(sys.argv) > 2 else "0"
        out = ROOT / "runs" / "camera"
        out.mkdir(parents=True, exist_ok=True)
        print("Live camera: a window shows the detections (press q in the window to stop).")
        rc = subprocess.run([str(PY), "-m", "actv2.realtime", "--source", cam, "--show", "--out", str(out)],
                            cwd=ROOT, env=ENV).returncode
        if rc != 0:
            message("Camera failed", "Could not read the camera. Allow camera access for the terminal and close "
                                     "other apps that use the camera, then try again.")
            sys.exit(1)
        message("Camera session", summarize(out / "camera_alerts.csv") + f"\n\nRecording:\n{out / 'camera_annotated.mp4'}")
        return
    video = sys.argv[1] if len(sys.argv) > 1 else pick_video()
    if not video:
        sys.exit("No video chosen.")
    video = Path(video)
    print(f"Analyzing {video.name} ... a window shows the detections live (press q to stop early).")
    OUT.mkdir(parents=True, exist_ok=True)
    rc = subprocess.run([str(PY), "-m", "actv2.realtime", "--source", str(video), "--show", "--out", str(OUT)],
                        cwd=ROOT, env=ENV).returncode
    annotated, alerts = OUT / f"{video.stem}_annotated.mp4", OUT / f"{video.stem}_alerts.csv"
    if rc != 0 or not annotated.exists():
        message("Analysis failed", f"Could not analyze {video.name}. See the messages in the black window.")
        sys.exit(1)
    message(f"Result: {video.name}", summarize(alerts) + f"\n\nAnnotated video:\n{annotated}")
    open_file(annotated)


if __name__ == "__main__":
    main()
