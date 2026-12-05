@echo off
REM Double-click: choose a video, the V2 model (SkelFormer) analyzes it and shows the result.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo No .venv found - run SETUP.bat first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" analyze_video.py %*
pause
