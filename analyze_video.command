#!/bin/bash
# Double-click (Mac): choose a video, the V2 model (SkelFormer) analyzes it and shows the result.
cd "$(dirname "$0")"
PY=.venv/bin/python; [ -x "$PY" ] || PY=../ActionDetection/.venv/bin/python
"$PY" analyze_video.py "$@"
