# ActionDetection V2

New model for room CCTV: **YOLO26-pose + tracking -> skeleton / RGB action model** for `normal`, `violence`,
`fall` (running and loitering are rules on the tracks). V1 (`../ActionDetection`, FuseMamba-Pose) stays
untouched as the baseline; the better model is used at the end.

| Step | What | Status |
|---|---|---|
| 1 | Folder, environment, YOLO26-pose check (`SETUP.bat`) | done |
| 2 | Download + check datasets (Tier 1 + Tier 2) (`scripts/download.py`, `scripts/inspect_datasets.py`) | done |
| 3 | Pose extraction (YOLO26-pose + BoT-SORT) | |
| 4 | New model: build + test | |
| 5 | Training on the server | |
| 6 | Evaluation vs V1 (false alarms per hour, detection delay) | |
| 7 | Real-time app + demo | |

Data: V1 videos are read from `../ActionDetection/data/raw` (not copied). New datasets go to `data/raw`.
