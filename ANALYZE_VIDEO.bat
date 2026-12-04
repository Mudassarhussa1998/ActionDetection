@echo off
REM Double-click: choose a video, the trained model analyzes it and shows the result.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo No .venv found - run RUN_ALL.bat first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" analyze_video.py %*
pause
