#!/bin/bash
# Double-click (Mac): choose a video, the trained model analyzes it and shows the result.
cd "$(dirname "$0")"
.venv/bin/python analyze_video.py "$@"
