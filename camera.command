#!/bin/bash
# Double-click (Mac): live laptop camera with the V2 detector (press q in the video window to stop).
cd "$(dirname "$0")"
PY=.venv/bin/python; [ -x "$PY" ] || PY=../ActionDetection/.venv/bin/python
"$PY" analyze_video.py --camera "$@"
