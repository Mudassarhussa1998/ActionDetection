@echo off
REM Double-click: live camera with the V2 detector (press q in the video window to stop).
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo No .venv found - run SETUP.bat first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" analyze_video.py --camera %*
pause
