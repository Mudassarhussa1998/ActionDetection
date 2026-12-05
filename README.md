# ActionDetection V2

New model for room CCTV: **YOLO26-pose + tracking -> SkelFormer skeleton action model** for `normal`, `violence`,
`fall` (running and loitering are rules on the tracks). V1 (`../ActionDetection`, FuseMamba-Pose) stays
untouched as the baseline; the better model is used at the end.

| Step | What | Status |
|---|---|---|
| 1 | Folder, environment, YOLO26-pose check (`SETUP.bat`) | done |
| 2 | Download + check datasets (Tier 1 + Tier 2) (`scripts/download.py`, `scripts/inspect_datasets.py`) | done |
| 3 | Pose extraction (YOLO26s-pose + BoT-SORT, 15 fps): 7,376 videos (`python -m actv2.data.pose`) | done |
| 4 | SkelFormer: space-time transformer over the 4 main persons, 1.1 M params (`scripts/check_model.py`) | done |
| 5 | Training (`python -m actv2.train --config configs/model_w32.yaml`): 2 s windows, test segment acc 0.836 | done |
| 6 | Streaming evaluation vs V1 (`python -m actv2.evaluate`, report `runs/step6/step6_report.md`) | done |
| 7 | Real-time app: `ANALYZE_VIDEO.bat` / `analyze_video.command`, `CAMERA.bat` / `camera.command` | done |

Data: V1 videos are read from `../ActionDetection/data/raw` (not copied). New datasets go to `data/raw`.


## Use

* **Video**: double-click `ANALYZE_VIDEO.bat` (Windows) or `analyze_video.command` (Mac), choose a video.
  Result window + annotated video in `runs/analyzed/`.
* **Laptop camera**: `CAMERA.bat` / `camera.command` (q stops). Recording + alerts in `runs/camera/`.
* Command line: `python -m actv2.realtime --source 0|video.mp4|folder|rtsp://... [--show]`
  (settings: `configs/realtime.yaml`; thresholds from `runs/step6/thresholds.json`).

Alert = SkelFormer probability above the calibrated threshold + pose check + no same alert in 10 s.
Falls also need a **fast hip drop** (>= 0.25 body heights within 1 s), so lying down on a bed is not a fall.

Step 6 (same test videos, streaming, alarms as on a live camera):

| | V1 FuseMamba-Pose | V2 SkelFormer |
|---|---|---|
| Violence caught / delay | 68 % / 2.7 s | 61 % / **2.1 s** |
| Falls caught / delay | 46 % / 1.6 s | **67 % / 1.4 s** |
| False falls | 6 | **2** |
| False violence on 87 look-alike videos | 7 | **0** |
| Model size | 10.3 M params | **1.1 M params** |
