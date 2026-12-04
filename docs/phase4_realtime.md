# Phase 4: evaluation and real-time detection

Goal for the semester demo: clear, well-lit room footage with **no false alarms**. The detector is therefore
built for precision: an alert needs the model, a pose check and repeated confirmation to all agree.

## Run it (server)

| Command | What it does |
|---|---|
| `RUN_PHASE4.bat` | evaluation report + demo on held-out CCTV test videos |
| `RUN_PHASE4.bat --steps demo --source D:\my_room` | your own recordings (sub-folders `normal\ violence\ fall\`) |
| `RUN_PHASE4.bat --steps live --source 0` | webcam, live window (`q` quits); an `rtsp://` URL works too |

Outputs:
- `runs/phase4_report.md`: per-dataset results for the new and old model, calibrated thresholds, threshold sweep
- `runs/<run>/thresholds.json`: alert thresholds used by the detector
- `runs/realtime/`: `*_annotated.mp4` (skeletons, track ids, probabilities, alerts), `*_alerts.csv`, `summary.csv`

## How an alert is decided

```
frame (15 fps) -> YOLOv8-pose + ByteTrack -> 2.1 s window (16 frames, stride 2)
    every 5 frames: FuseMamba-Pose -> p(normal), p(violence), p(fall)
VIOLENCE = p(violence) >= threshold  AND  >= 2 people close together  AND  3 windows in a row
FALL     = p(fall)     >= threshold  AND  a person went upright -> lying within 3 s  AND  2 windows in a row
RUNNING  = a person moves faster than 1.8 body heights per second for 1 s
LOITERING= a person stays in view (or in a zone) longer than 30 s
```

**Thresholds:** `python -m actiondet.evaluate` sets each threshold to the lowest value that gives zero false
alarms on all non-violent validation clips plus VioPeru's 87 look-alike clips (hugging, playing, crowds). The
test clips are never used for this, so the test numbers in the report are honest.

All settings are in `configs/realtime.yaml`: thresholds, number of confirmations, rule limits and the
loitering zone.

## Recording your own test videos (recommended for the demo)

1. Fix the camera position and lighting. Record 10 to 20 clips of 10 to 30 s each.
2. Put them in `normal\` (walking, sitting, talking, hugging, high-fives), `violence\` (staged pushing or
   punching motions) and `fall\` (staged falls onto a mattress).
3. Run `RUN_PHASE4.bat --steps demo --source <that folder>`. The summary prints how many normal videos
   raised an alert (target 0) and how many violence and fall videos were detected.
4. If a normal clip raises an alert, raise that threshold in `configs/realtime.yaml` or increase `confirm`.
